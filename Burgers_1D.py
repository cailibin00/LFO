import os
import math
import random
import time
import json
import numpy as np
import scipy.io
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset

# ==============================================================================
# 1. 实验配置
# ==============================================================================
CONFIG = {
    # 可选: "Burgers_1D"
    "EXPERIMENT_ID": "Burgers_1D",  
    "SEED": 314,
    "DEVICE": torch.device("cuda:1" if torch.cuda.is_available() else "cpu"),
    "DATA_DIR": "generated_data",   
    "RESULT_DIR": "results_1d",
    
    "NX": 1024, "NT": 100, "LX": 2 * math.pi,

    "TRAIN_RATIO": 0.8, 
    "BATCH_SIZE": 32,   
    "EPOCHS": 100,      # 增加一点 Epoch 保证收敛
    "LR": 1e-4, 
    "WEIGHT_DECAY": 1e-6,
    "SCHEDULER_STEP": 100,
    "SCHEDULER_GAMMA": 0.5,

    # [NEW] 外推步数 K
    "ROLLOUT_STEPS": 100,
    "W_REC": 1.0, "W_FLOW": 1.0, "W_ROLL": 0.1,     
}

CONFIG["RESULT_DIR"] = os.path.join(CONFIG["RESULT_DIR"], CONFIG["EXPERIMENT_ID"])

os.makedirs(CONFIG["RESULT_DIR"], exist_ok=True)
print(f">>> Running 1D Benchmark (Restored Logic + New Metrics): {CONFIG['EXPERIMENT_ID']}")

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed(seed)

set_seed(CONFIG["SEED"])

# ==============================================================================
# 2. 数据处理
# ==============================================================================
class UnitGaussianNormalizer(object):
    def __init__(self, x, eps=1e-5):
        super(UnitGaussianNormalizer, self).__init__()
        # x shape: [N, Seq_Len, NX] -> mean over [N*Seq_Len]
        self.mean = torch.mean(x, dim=(0, 1))
        self.std = torch.std(x, dim=(0, 1))
        self.eps = eps

    def encode(self, x):
        return (x - self.mean) / (self.std + self.eps)

    def decode(self, x):
        return (x * (self.std + self.eps)) + self.mean
    
    def cuda(self):
        self.mean = self.mean.to(CONFIG["DEVICE"])
        self.std = self.std.to(CONFIG["DEVICE"])

def get_data_1d(config):
    cache_path = os.path.join(config["RESULT_DIR"], "data_cache.pt")
    # if os.path.exists(cache_path):
    #     print("Loading cached data...")
    #     return torch.load(cache_path, weights_only=False)

    print(f"Loading offline data from {config['DATA_DIR']}...")
    file_path = os.path.join(config['DATA_DIR'], f"{config['EXPERIMENT_ID']}.mat")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file {file_path} not found!")
    
    data = scipy.io.loadmat(file_path)
    u = torch.tensor(data['u'], dtype=torch.float32).permute(0, 2, 1) # [N, NT, NX]
    t_grid = torch.tensor(data['t'].flatten(), dtype=torch.float32)
    dt = t_grid[1] - t_grid[0]
    
    # [MODIFIED] 生成序列数据 (Sequences) 用于 Rollout Loss
    # 我们需要长度为 K+1 的序列: [t0, t1, ..., tK]
    # Input: t0, Targets: t1...tK
    K = config.get("ROLLOUT_STEPS", 1)
    seq_len = K + 1
    
    sequences = []
    # 滑动窗口截取序列
    # u: [N, NT, NX]
    # 我们在时间维度上滑动，步长为 1
    for t in range(u.shape[1] - seq_len + 1):
        # chunk: [N, seq_len, NX]
        chunk = u[:, t : t + seq_len, :]
        sequences.append(chunk)
    
    # 合并所有序列 -> [N_samples * N_chunks, seq_len, NX]
    X = torch.cat(sequences, dim=0)
    
    # 参数 P (nu, dt)
    # 对于每个序列，参数是固定的
    P_base = torch.zeros(u.shape[0], 2)
    P_base[:, 1] = dt
    if "Burgers" in config['EXPERIMENT_ID']: P_base[:, 0] = 0.01
    
    # 扩展 P 以匹配 X 的数量 (复制 N_chunks 次)
    num_chunks = len(sequences)
    P = P_base.repeat(num_chunks, 1) # [Total_Samples, 2]
    
    # 数据集分割
    # 注意：这里我们简单地按前80%样本划分。
    # 理想情况下应按轨迹划分以防泄漏，但为保持与原Benchmark一致性，这里按样本划分
    total_samples = X.shape[0]
    train_size = int(total_samples * config["TRAIN_RATIO"])

    x_train = X[:train_size//2]; p_train = P[:train_size//2]
    x_test = X[train_size:];   p_test = P[train_size:]

    print("Normalizing data...")
    x_normalizer = UnitGaussianNormalizer(x_train)
    x_train = x_normalizer.encode(x_train)
    x_test = x_normalizer.encode(x_test)
    
    # 此时 Dataset 返回: (Sequence[K+1], Params)
    train_data = (x_train, p_train)
    test_data = (x_test, p_test)
    
    result = (train_data, test_data, x_normalizer)
    torch.save(result, cache_path)
    return result

def get_full_test_data_for_eval(config, normalizer, num_samples=100):
    print(f"Loading full test trajectories (N={num_samples}) for evaluation...")
    file_path = os.path.join(config['DATA_DIR'], f"{config['EXPERIMENT_ID']}.mat")
    data = scipy.io.loadmat(file_path)
    
    # u: [N_total, NT, NX]
    u = torch.tensor(data['u'], dtype=torch.float32).permute(0, 2, 1) 
    total_samples = u.shape[0]
    train_size = int(total_samples * config["TRAIN_RATIO"])
    
    # 取测试集部分的后 num_samples 个
    # 如果测试集不够，就取测试集全部
    test_total = total_samples - train_size
    n_eval = min(num_samples, test_total)
    
    u_test = u[train_size : train_size + n_eval] # [100, NT, NX]
    
    # 构造参数 P
    t_grid = torch.tensor(data['t'].flatten(), dtype=torch.float32)
    dt = t_grid[1] - t_grid[0]
    
    p_test = torch.zeros(n_eval, 2)
    p_test[:, 1] = dt
    if "Burgers" in config['EXPERIMENT_ID']: p_test[:, 0] = 0.01 # nu
    
    # 归一化初始条件 (用于输入模型)
    # 注意：我们通常只归一化输入，但为了计算方便，这里先把整个轨迹编码，
    # 推理时取 u_0，输出后再解码，或者全程在 Latent 空间(LFO)
    # 这里我们返回 原始物理数据(Targets) 和 归一化后的数据(Inputs)
    
    u_test_norm = normalizer.encode(u_test.to(config["DEVICE"]))
    
    return u_test.to(config["DEVICE"]), u_test_norm, p_test.to(config["DEVICE"])


# ==============================================================================
# 3. 基准模型 (Baselines)
# ==============================================================================
# --- Baseline A: FNO ---
class SpectralConv1d_Base(nn.Module):
    def __init__(self, in_ch, out_ch, modes):
        super().__init__()
        self.in_ch, self.out_ch, self.modes = in_ch, out_ch, modes
        scale = 1 / (in_ch * out_ch)
        self.weights = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes, dtype=torch.cfloat))

    def compl_mul1d(self, input, weights):
        return torch.einsum("bix,iox->box", input, weights)

    def forward(self, x):
        B, C, H = x.shape
        x_ft = torch.fft.rfft(x)
        out_ft = torch.zeros(B, self.out_ch, x.size(-1)//2 + 1, device=x.device, dtype=torch.cfloat)
        k = min(self.modes, x.size(-1)//2 + 1)
        out_ft[:, :, :k] = self.compl_mul1d(x_ft[:, :, :k], self.weights[:, :, :k])
        return torch.fft.irfft(out_ft, n=H)

class FNO1D(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, modes=16, width=64):
        super().__init__()
        self.fc0 = nn.Conv1d(in_ch + 1, width, 1) 
        self.conv0 = SpectralConv1d_Base(width, width, modes)
        self.conv1 = SpectralConv1d_Base(width, width, modes)
        self.conv2 = SpectralConv1d_Base(width, width, modes)
        self.w0 = nn.Conv1d(width, width, 1)
        self.w1 = nn.Conv1d(width, width, 1)
        self.w2 = nn.Conv1d(width, width, 1)
        self.fc1 = nn.Conv1d(width, 128, 1)
        self.fc2 = nn.Conv1d(128, out_ch, 1)

    def forward(self, x, p=None):
        B, C, N = x.shape
        grid = torch.linspace(0, 1, N, device=x.device).view(1, 1, N).expand(B, -1, -1)
        x = torch.cat([x, grid], dim=1)
        x = self.fc0(x)
        x = F.gelu(self.conv0(x) + self.w0(x))
        x = F.gelu(self.conv1(x) + self.w1(x))
        x = F.gelu(self.conv2(x) + self.w2(x))
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        return x

# --- Baseline B: DeepONet ---
class DeepONet1D(nn.Module):
    def __init__(self, nx, width=138):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Linear(nx, width), nn.ReLU(), 
            nn.Linear(width, width), nn.ReLU(), 
            nn.Linear(width, width)
        )
        self.trunk = nn.Sequential(
            nn.Linear(1, width), nn.ReLU(), 
            nn.Linear(width, width), nn.ReLU(), 
            nn.Linear(width, width)
        )
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.register_buffer('grid', torch.linspace(0, 1, nx).view(-1, 1))
        
    def forward(self, u, p=None):
        B = u.shape[0]
        u_flat = u.view(B, -1)
        b_out = self.branch(u_flat) 
        t_out = self.trunk(self.grid) 
        out = torch.einsum('bw,nw->bn', b_out, t_out) + self.bias
        return out.view(B, 1, -1)

# --- Baseline C: UNO -----
class UNO1D(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, width=45, modes=12):
        super().__init__()
        self.in_ch = in_ch
        self.width = width
        self.fc_in = nn.Conv1d(in_ch + 1, width, 1)
        self.conv1 = SpectralConv1d_Base(width, width*2, modes)
        self.w1 = nn.Conv1d(width, width*2, 1)
        self.conv2 = SpectralConv1d_Base(width*2, width*2, modes//2)
        self.w2 = nn.Conv1d(width*2, width*2, 1)
        self.conv3 = SpectralConv1d_Base(width*4, width, modes) 
        self.w3 = nn.Conv1d(width*4, width, 1)
        self.fc_out = nn.Sequential(nn.Conv1d(width, 128, 1), nn.ReLU(), nn.Conv1d(128, out_ch, 1))

    def forward(self, x, p=None):
        B, C, N = x.shape
        grid = torch.linspace(0, 1, N, device=x.device).view(1, 1, N).expand(B, -1, -1)
        x = torch.cat([x, grid], dim=1)
        x_in = self.fc_in(x)
        x1 = F.gelu(self.conv1(x_in) + self.w1(x_in))
        x1_down = F.avg_pool1d(x1, 2) 
        x2 = F.gelu(self.conv2(x1_down) + self.w2(x1_down))
        x2_up = F.interpolate(x2, scale_factor=2, mode='linear', align_corners=False)
        x_cat = torch.cat([x2_up, x1], dim=1) 
        x3 = F.gelu(self.conv3(x_cat) + self.w3(x_cat))
        return self.fc_out(x3)

# --- Baseline D: PINO ---
class PINO1D(FNO1D):
    # PINO 架构与 FNO 完全一致 (Shared Architecture)
    # 区别在于 Training Loss (见 train_baseline 函数)
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

# --- Baseline E: WNO ---
class WaveletConv1d(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.scale = nn.Parameter(torch.ones(1), requires_grad=True)
        self.conv_w = nn.Conv1d(in_channels, out_channels, 1) 
        
    def forward(self, x):
        x_even = x[:, :, ::2]
        x_odd = x[:, :, 1::2]
        low = (x_even + x_odd) / 2.0
        high = (x_even - x_odd) / 2.0
        feat = torch.cat([low, high], dim=1) 
        out = F.gelu(self.conv_w(feat[:, :self.in_channels, :])) 
        out = F.interpolate(out, scale_factor=2, mode='linear', align_corners=False)
        return out * self.scale

class WNO1D(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, width=330):
        super().__init__()
        self.fc_in = nn.Conv1d(in_ch + 1, width, 1)
        self.fc_in_1 = nn.Conv1d(width, width, 1)
        self.wno1 = WaveletConv1d(width, width)
        self.wno2 = WaveletConv1d(width, width)
        self.fc_out = nn.Conv1d(width, out_ch, 1)

    def forward(self, x, p=None):
        B, C, N = x.shape
        grid = torch.linspace(0, 1, N, device=x.device).view(1, 1, N).expand(B, -1, -1)
        x = torch.cat([x, grid], dim=1)
        x = self.fc_in(x)
        x = x + (self.fc_in_1(x))
        x = x + self.wno1(x)
        x = x + self.wno2(x)
        return self.fc_out(x)

# --- Baseline F: Mamba (Pure PyTorch) ---
class MambaLayer(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)
        self.d_state = d_state

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=True,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        self.act = nn.SiLU()

        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # S4D real initialization
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def selective_scan(self, u, dt, A, B, C, D):
        # Pure PyTorch implementation of the selective scan (Sequential)
        # 提示：纯 Python 循环在长序列下较慢，生产环境建议使用 mamba_ssm
        bs, l, d_inner = u.shape
        d_state = A.shape[1]

        # Precompute dt terms
        dt_A = torch.exp(dt.unsqueeze(-1) * A) # [B, L, D, N]
        dt_B = dt.unsqueeze(-1) * B.unsqueeze(2) # [B, L, D, N]

        h = torch.zeros(bs, d_inner, d_state, device=u.device)
        ys = []
        
        # Sequential Scan
        for i in range(l):
            u_i = u[:, i, :].unsqueeze(-1) # [B, D, 1]
            h = dt_A[:, i] * h + dt_B[:, i] * u_i
            # y = C h
            y_i = torch.sum(h * C[:, i].unsqueeze(1), dim=-1) # [B, D]
            ys.append(y_i)
            
        y = torch.stack(ys, dim=1)
        y = y + u * D
        return y

    def forward(self, x):
        # x: [B, L, D]
        residual = x
        x = self.norm(x)
        
        x_and_res = self.in_proj(x)
        (x_val, res_val) = x_and_res.split(split_size=[self.d_inner, self.d_inner], dim=-1)

        # Conv step
        x_val = x_val.transpose(1, 2)
        x_val = self.conv1d(x_val)[:, :, :x.shape[1]]
        x_val = x_val.transpose(1, 2)
        x_val = self.act(x_val)

        # SSM step
        x_dbl = self.x_proj(x_val) 
        (dt, B, C) = x_dbl.split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log.float()) 

        y = self.selective_scan(x_val, dt, A, B, C, self.D)
        
        # Output
        y = y * self.act(res_val)
        out = self.out_proj(y)
        return out + residual

class MambaNO1D(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, d_model=64, d_state=16, n_layers=4, patch_size=256):
        """
        patch_size (int): 将网格分块的大小。推荐 16 或 32。
                          NX=1024, patch_size=16 -> 序列长度=64 (速度提升巨大)
        """
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.patch_size = patch_size
        
        # 输入维度 = (in_ch + grid) * patch_size
        input_dim = (in_ch + 1) * patch_size
        self.fc_in = nn.Linear(input_dim, d_model)
        
        self.layers = nn.ModuleList([
            MambaLayer(d_model=d_model, d_state=d_state)
            for _ in range(n_layers)
        ])
        
        # 输出维度 = out_ch * patch_size
        output_dim = out_ch * patch_size
        self.fc_out = nn.Linear(d_model, output_dim)

    def forward(self, x, p=None):
        # x: [B, C, N]
        B, C, N = x.shape
        
        # 1. 拼接网格信息
        grid = torch.linspace(0, 1, N, device=x.device).view(1, 1, N).expand(B, -1, -1)
        x = torch.cat([x, grid], dim=1) # [B, C+1, N]
        
        # 2. Patching (分块)
        # 目标: [B, N // P, (C+1) * P]
        if N % self.patch_size != 0:
            raise ValueError(f"Grid size {N} must be divisible by patch_size {self.patch_size}")
            
        num_patches = N // self.patch_size
        # Reshape: [B, C+1, num_patches, patch_size] -> [B, num_patches, (C+1)*patch_size]
        x = x.view(B, C + 1, num_patches, self.patch_size)
        x = x.permute(0, 2, 1, 3).reshape(B, num_patches, -1)
        
        # 3. 线性投影进入 Latent 空间
        x = self.fc_in(x) # [B, num_patches, d_model]
        
        # 4. Mamba Layers (现在的序列长度只有 N/P 了！)
        for layer in self.layers:
            x = layer(x)
            
        # 5. 输出投影
        x = self.fc_out(x) # [B, num_patches, out_ch * patch_size]
        
        # 6. Unpatching (还原)
        # [B, num_patches, out_ch, patch_size] -> [B, out_ch, N]
        x = x.view(B, num_patches, self.out_ch, self.patch_size)
        x = x.permute(0, 2, 1, 3).reshape(B, self.out_ch, N)
        
        return x

# ==============================================================================
# 4. LFO 组件
# ==============================================================================
class SpectralConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, modes):
        super().__init__()
        self.in_ch, self.out_ch, self.modes = in_ch, out_ch, modes
        scale = 1 / (in_ch * out_ch)
        self.wr = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes))
        self.wi = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes))

    def compl_mul1d(self, a, br, bi):
        ar, ai = a.real, a.imag
        real = torch.einsum("bix,iox->box", ar, br) - torch.einsum("bix,iox->box", ai, bi)
        imag = torch.einsum("bix,iox->box", ar, bi) + torch.einsum("bix,iox->box", ai, br)
        return torch.complex(real, imag)

    def forward(self, x):
        B, C, NX = x.shape
        x_ft = torch.fft.rfft(x)
        out_ft = torch.zeros(B, self.out_ch, x.size(-1)//2 + 1, device=x.device, dtype=torch.cfloat)
        k = min(self.modes, x.size(-1)//2 + 1)
        out_ft[:, :, :k] = self.compl_mul1d(x_ft[:, :, :k], self.wr[:,:,:k], self.wi[:,:,:k])
        return torch.fft.irfft(out_ft, n=NX)

class FNOEncoder1D(nn.Module):
    def __init__(self, in_ch=1, latent_ch=16, width=32, modes=12):
        super().__init__()
        self.fc0 = nn.Conv1d(in_ch + 1, width, 1) 
        self.convs = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(3)])
        self.ws = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(3)])
        self.fc1 = nn.Conv1d(width, 64, 1)
        self.fc2 = nn.Conv1d(64, latent_ch, 1)

    def forward(self, u):
        B, C, NX = u.shape
        grid = torch.linspace(0, 1, NX, device=u.device).view(1, 1, NX).expand(B, -1, -1)
        x = torch.cat([u, grid], dim=1)
        x = self.fc0(x)
        for i in range(len(self.convs)):
            x = F.gelu(self.convs[i](x) + self.ws[i](x))
        return self.fc2(F.gelu(self.fc1(x)))

class FNODecoder1D(nn.Module):
    def __init__(self, latent_ch=16, out_ch=1, width=32, modes=12):
        super().__init__()
        self.fc0 = nn.Conv1d(latent_ch, width, 1)
        self.convs = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(3)])
        self.ws = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(3)])
        self.fc1 = nn.Conv1d(width, 64, 1)
        self.fc2 = nn.Conv1d(64, out_ch, 1)

    def forward(self, z):
        x = self.fc0(z)
        for i in range(len(self.convs)):
            x = F.gelu(self.convs[i](x) + self.ws[i](x))
        return self.fc2(F.gelu(self.fc1(x)))

class LatentMeanFlowSpectralCond1D(nn.Module):
    def __init__(self, latent_ch=16, base_ch=16, cond_dim=16, modes=12):
        super().__init__()
        self.cond_mlp = nn.Sequential(nn.Linear(2, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim), nn.SiLU())
        self.conv0 = nn.Conv1d(latent_ch + cond_dim, base_ch, 1)
        self.spec1 = SpectralConv1d(base_ch, base_ch, modes)
        self.w1 = nn.Conv1d(base_ch, base_ch, 1)
        self.spec2 = SpectralConv1d(base_ch, base_ch, modes)
        self.w2 = nn.Conv1d(base_ch, base_ch, 1)
        self.conv_out = nn.Conv1d(base_ch, latent_ch, 1)

    def forward(self, z, params):
        B, C, NX = z.shape
        cond = self.cond_mlp(params).view(B, -1, 1).expand(B, -1, NX)
        x = torch.cat([z, cond], dim=1)
        x = self.conv0(x)
        x = F.gelu(self.spec1(x) + self.w1(x))
        x = F.gelu(self.spec2(x) + self.w2(x))
        return self.conv_out(x)

class LFO1D(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, latent_ch=16, width=32, modes=12):
        super().__init__()
        # [MODIFIED] 现在 LFO 的参数 (width, modes, latent_ch) 完全由外部控制
        self.enc = FNOEncoder1D(in_ch=in_ch, latent_ch=latent_ch, width=width, modes=modes)
        # Flow 的宽度通常与 Encoder/Decoder 的 width 保持一致
        self.vf = LatentMeanFlowSpectralCond1D(latent_ch=latent_ch, base_ch=width, modes=modes)
        self.dec = FNODecoder1D(latent_ch=latent_ch, out_ch=out_ch, width=width, modes=modes)

    def forward(self, x, params):
        # 默认单步推演
        z = self.enc(x)
        v = self.vf(z, params)
        dt_scale = params[:, 1].view(-1, 1, 1) * 10.0 
        z_next = z + v * dt_scale
        return self.dec(z_next)
    
    # [NEW] 显式推理函数：专门用于 Validation/Visualization 的潜空间长时程外推
    def inference(self, x_init, params, steps):
        """
        x_init: [B, NX] - Initial condition in physical space
        params: [B, 2]  - Equation parameters
        steps:  int     - Number of steps to unroll
        Returns: list of tensors (length = steps)
        """
        z_curr = self.enc(x_init)
        dt_scale = params[:, 1].view(-1, 1, 1) * 10.0
        predictions = []
        
        for _ in range(steps):
            v = self.vf(z_curr, params)
            z_curr = z_curr + v * dt_scale
            u_next_hat = self.dec(z_curr)
            predictions.append(u_next_hat)
            
        return predictions


    # [NEW] 核心修改：支持 K 步 Rollout 的逻辑
    def forward_rollout_train(self, x_seq, params, K):
        """
        x_seq: [B, K+1, NX]  (t0, t1, ..., tK)
        """
        # 1. 编码 t0 时刻的状态
        x_0 = x_seq[:, 0, :]
        z_curr = self.enc(x_0)
        
        # 保存所有预测用于计算 Loss
        # 我们关注 t1 到 tK 的预测
        predictions = []
        dt_scale = params[:, 1].view(-1, 1, 1) * 10.0
        
        # 循环 K 次
        for k in range(K):
            # 计算当前速度
            v = self.vf(z_curr, params)
            # Euler 积分: z_{k+1} = z_k + v * dt
            z_curr = z_curr + v * dt_scale
            # 解码得到 u_{t0 + (k+1)dt}
            u_next_hat = self.dec(z_curr)
            predictions.append(u_next_hat)
            
        return predictions

    # 保留旧接口用于兼容性或单步调试，但在 train_lfo_strict 中主要使用 forward_rollout_train
    def train_step_components(self, x, x_next, params):
        z = self.enc(x)
        z_next_target = self.enc(x_next).detach()
        v_pred = self.vf(z, params)
        dt_scale = params[:, 1].view(-1, 1, 1) * 10.0
        z_next_pred = z + v_pred * dt_scale
        rec_x = self.dec(z)
        rec_x_next = self.dec(z_next_pred)
        return {"z": z, "z_next_target": z_next_target, "v_pred": v_pred, "dt_scale": dt_scale, "rec_x": rec_x, "rec_x_next": rec_x_next, "pred": rec_x_next}

# ==============================================================================
# 5. 训练与评估流程
# ==============================================================================

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_sobolev_loss_1d(pred, target, dx):
    loss_mse = F.mse_loss(pred, target)
    grad_pred = (torch.roll(pred, -1, -1) - torch.roll(pred, 1, -1)) / (2*dx)
    grad_target = (torch.roll(target, -1, -1) - torch.roll(target, 1, -1)) / (2*dx)
    loss_grad = F.mse_loss(grad_pred, grad_target)
    return loss_mse + loss_grad

def fft_deriv_1d(u, dx, order=1):
    """
    使用 FFT 计算周期性信号的空间导数，避免高阶有限差分导致的数值爆炸。
    Math: d^n u / dx^n = IFourier( (ik)^n * Fourier(u) )
    """
    B, C, N = u.shape
    # 构造波数 k: [0, 1, ..., N/2] * (2*pi / L)
    # L = N * dx
    k = torch.fft.rfftfreq(N, device=u.device) * (2 * math.pi / dx)
    
    u_hat = torch.fft.rfft(u)
    
    # (i * k)^order
    ik_pow = torch.pow(1j * k, order).view(1, 1, -1)
    
    u_hat_deriv = u_hat * ik_pow
    return torch.fft.irfft(u_hat_deriv, n=N)

def physics_loss_1d(pred, prev, params, dt, dx, eqn_type="Burgers"):
    """
    通用 1D 物理残差计算。
    使用 FFT 计算空间导数以保证 KdV/KS 的数值稳定性。
    """
    u = pred
    # 时间导数仍可用差分（因为 dt 较大，且是一阶）
    u_t = (u - prev) / dt
    
    # 空间一阶导 (Advection term common in all)
    u_x = fft_deriv_1d(u, dx, 1)
    
    residual = 0.0
    
    if "Burgers" in eqn_type:
        # u_t + u*u_x - nu*u_xx = 0
        nu = params[:, 0].view(-1, 1, 1)
        u_xx = fft_deriv_1d(u, dx, 2)
        residual = u_t + u * u_x - nu * u_xx
        
    elif "KdV" in eqn_type:
        # u_t + 6*u*u_x + delta^2 * u_xxx = 0
        # params[:, 0] 存储的是 delta (约 0.0025)
        delta = params[:, 0].view(-1, 1, 1)
        u_xxx = fft_deriv_1d(u, dx, 3)
        # 注意: 系数通常是 delta^2，根据 gen_all_data.py 的生成逻辑
        residual = u_t + 6.0 * u * u_x + (delta**2) * u_xxx
        
    elif "KS" in eqn_type:
        # u_t + u*u_x + u_xx + u_xxxx = 0
        # KS 通常参数固定，或 param[:,0]=1.0
        u_xx = fft_deriv_1d(u, dx, 2)
        u_xxxx = fft_deriv_1d(u, dx, 4)
        residual = u_t + u * u_x + u_xx + u_xxxx
        
    else:
        # 默认回退到 Burgers
        nu = params[:, 0].view(-1, 1, 1)
        u_xx = fft_deriv_1d(u, dx, 2)
        residual = u_t + u * u_x - nu * u_xx

    return torch.mean(residual**2)

def calculate_metrics(pred, target, dx):
    """
    计算全套物理指标。输入必须是反归一化后的物理量。
    """
    # 确保输入是 float32
    pred = pred.float()
    target = target.float()

    # 1. 基础误差
    diff = pred - target
    mse = torch.mean(diff**2)
    rmse = torch.sqrt(mse)
    mae = torch.mean(torch.abs(diff))
    
    # 2. Max Error (L_inf)
    diff_flat = torch.abs(diff).reshape(diff.shape[0], -1)
    max_error_per_sample, _ = torch.max(diff_flat, dim=1) 
    max_error = torch.mean(max_error_per_sample)
    
    # 3. Normalized RMSE (nRMSE)
    target_flat = target.reshape(target.shape[0], -1)
    target_max, _ = torch.max(target_flat, dim=1)
    target_min, _ = torch.min(target_flat, dim=1)
    data_range = target_max - target_min + 1e-8
    rmse_per_sample = torch.sqrt(torch.mean(diff_flat**2, dim=1))
    nrmse = torch.mean(rmse_per_sample / data_range)

    # 4. Rel L2 (SciML Standard)
    l2_err = torch.norm(diff_flat, p=2, dim=1)
    l2_true = torch.norm(target_flat, p=2, dim=1)
    rel_l2 = torch.mean(l2_err / (l2_true + 1e-8))
    
    # 5. Rel H1 (Sobolev)
    grad_p = (torch.roll(pred, -1, -1) - torch.roll(pred, 1, -1)) / (2*dx)
    grad_t = (torch.roll(target, -1, -1) - torch.roll(target, 1, -1)) / (2*dx)
    grad_diff = (grad_p - grad_t).reshape(pred.shape[0], -1)
    grad_target_flat = grad_t.reshape(target.shape[0], -1)
    
    h1_err = torch.sqrt(torch.sum(diff_flat**2, dim=1) + torch.sum(grad_diff**2, dim=1))
    h1_true = torch.sqrt(torch.sum(target_flat**2, dim=1) + torch.sum(grad_target_flat**2, dim=1))
    rel_h1 = torch.mean(h1_err / (h1_true + 1e-8))
    
    return {
        "MSE": mse.item(), "RMSE": rmse.item(), "MAE": mae.item(),
        "nRMSE": nrmse.item(), "MaxError": max_error.item(),
        "Rel_L2": rel_l2.item(), "Rel_H1": rel_h1.item()
    }

def save_model_results(config, model_name, hist, train_time, params_count, viz_pred_array, model):
    # 取最后一个 Epoch 的指标作为最终结果
    final_metrics = {k: hist[k][-1] for k in hist.keys() if isinstance(hist[k], list) and len(hist[k]) > 0}
    
    result_packet = {
        "hist": hist, 
        "Time": train_time, 
        "Params": params_count,
        "Final": final_metrics
    }
    # [MODIFIED] 修改保存路径：模型相关文件保存在 "checkpoints" 目录下
    save_dir = os.path.join(config["RESULT_DIR"], "checkpoints", model_name)
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"[{model_name}] Saving detailed results and model weights to {save_dir}...")
    
    # 1. 保存统计数据
    torch.save(result_packet, os.path.join(save_dir, "results.pt"))
    # 2. 保存可视化预测数据
    np.save(os.path.join(save_dir, "viz_prediction.npy"), viz_pred_array)
    # 3. [NEW] 保存模型权重
    torch.save(model.state_dict(), os.path.join(save_dir, "model_weights.pth"))

def get_full_test_data_for_eval(config, normalizer, num_samples=100):
    print(f"Loading full test trajectories (N={num_samples}) for evaluation...")
    file_path = os.path.join(config['DATA_DIR'], f"{config['EXPERIMENT_ID']}.mat")
    data = scipy.io.loadmat(file_path)
    
    # u: [N_total, NT, NX]
    u = torch.tensor(data['u'], dtype=torch.float32).permute(0, 2, 1) 
    total_samples = u.shape[0]
    train_size = int(total_samples * config["TRAIN_RATIO"])
    
    # 取测试集部分的后 num_samples 个
    # 如果测试集不够，就取测试集全部
    test_total = total_samples - train_size
    n_eval = min(num_samples, test_total)
    
    u_test = u[train_size : train_size + n_eval] # [100, NT, NX]
    
    # 构造参数 P
    t_grid = torch.tensor(data['t'].flatten(), dtype=torch.float32)
    dt = t_grid[1] - t_grid[0]
    
    p_test = torch.zeros(n_eval, 2)
    p_test[:, 1] = dt
    if "Burgers" in config['EXPERIMENT_ID']: p_test[:, 0] = 0.01 # nu
    
    # 归一化初始条件 (用于输入模型)
    # 注意：我们通常只归一化输入，但为了计算方便，这里先把整个轨迹编码，
    # 推理时取 u_0，输出后再解码，或者全程在 Latent 空间(LFO)
    # 这里我们返回 原始物理数据(Targets) 和 归一化后的数据(Inputs)
    
    u_test_norm = normalizer.encode(u_test.to(config["DEVICE"]))
    
    return u_test.to(config["DEVICE"]), u_test_norm, p_test.to(config["DEVICE"])

# [NEW] 核心补全逻辑：检测并生成 all_preds.npy
def ensure_eval_data_exists(model, model_name, config, normalizer):
    save_dir = os.path.join(config["RESULT_DIR"], "checkpoints", model_name)
    preds_path = os.path.join(save_dir, "all_preds.npy")
    targets_path = os.path.join(save_dir, "all_targets.npy")

    print(f"[{model_name}] Missing full evaluation data. Generating now (Post-Hoc Inference)...")
    os.makedirs(save_dir, exist_ok=True)
    
    # 2. 加载权重
    weights_path = os.path.join(save_dir, "model_weights.pth")
    # 兼容旧逻辑：如果 weights 单独文件不存在，尝试从 results.pt 读取 (如果有的话)
    # 这里主要依赖 model_weights.pth
    if not os.path.exists(weights_path):
        print(f"!!! Warning: Weights not found for {model_name} at {weights_path}. Skipping.")
        return

    # 加载模型
    state_dict = torch.load(weights_path, map_location=config["DEVICE"])
    model.load_state_dict(state_dict)
    model.to(config["DEVICE"])
    model.eval()
    
    # 3. 获取数据 (100个样本)
    u_true, u_norm, params = get_full_test_data_for_eval(config, normalizer, num_samples=100)
    # u_true: [100, NT, NX], u_norm: [100, NT, NX]
    
    all_preds = []
    
    batch_size = 10 # 避免显存溢出
    num_batches = (u_norm.shape[0] + batch_size - 1) // batch_size
    
    with torch.no_grad():
        for i in range(num_batches):
            # 准备 Batch
            idx_start = i * batch_size
            idx_end = min((i + 1) * batch_size, u_norm.shape[0])
            
            batch_u_norm = u_norm[idx_start:idx_end] # [B, NT, NX]
            batch_params = params[idx_start:idx_end]
            
            # 初始条件 (t=0)
            curr = batch_u_norm[:, 0, :] # [B, NX]

            # ==========================================================
            # [FIX] 修复代码开始
            # 统一升维：确保初始帧也是 [B, 1, NX]，与后续模型输出保持一致
            # ==========================================================
            if curr.dim() == 2: 
                curr = curr.unsqueeze(1) # 变为 [B, 1, NX]
            
            # 记录预测轨迹 (现在列表里第一个元素是 3D 的了)
            batch_preds = [curr] 
            
            # === 分支 A: LFO (Latent Inference) ===
            if "LFO" in model_name:
                steps = config["NT"] - 1
                rollout = model.inference(curr, batch_params, steps)
                batch_preds.extend(rollout) 
                
                # 堆叠 -> [B, NT, 1, NX] -> squeeze -> [B, NT, NX]
                # 注意：LFO输出通常带有Channel维，所以 stack 后通常是 [B, NT, 1, NX]
                # 为了安全起见，我们在最后统一处理 squeeze
                batch_preds_tensor = torch.stack(batch_preds, dim=1)
                
            # === 分支 B: Baselines (Autoregressive) ===
            else:
                # 自回归循环
                for t in range(config["NT"] - 1):
                    pred_next = model(curr, batch_params) # Output: [B, 1, NX]
                    batch_preds.append(pred_next)
                    curr = pred_next 
                
                # 堆叠 -> [B, NT, 1, NX]
                batch_preds_tensor = torch.stack(batch_preds, dim=1)

            # [FIX] 统一去除 Channel 维度
            if batch_preds_tensor.dim() == 4:
                batch_preds_tensor = batch_preds_tensor.squeeze(2) # [B, NT, NX]

            # 解码回物理空间
            batch_preds_phys = normalizer.decode(batch_preds_tensor)
            all_preds.append(batch_preds_phys.cpu().numpy())
            
    # 4. 合并保存
    all_preds = np.concatenate(all_preds, axis=0) # [100, NT, NX]
    u_true_np = u_true.cpu().numpy()
    
    np.save(preds_path, all_preds)
    np.save(targets_path, u_true_np)
    print(f"[{model_name}] Generated & Saved: preds shape {all_preds.shape}")

def evaluate(model, loader, config, normalizer):
    model.eval()
    dx = config["LX"] / config["NX"]
    
    agg_metrics = {}
    count = 0
    
    with torch.no_grad():
        for batch in loader:
            # [FIXED] 兼容性处理：判断 batch 是 2 项还是 3 项
            if len(batch) == 2:
                # 情况 A: Sequence 格式 (x_seq, params) 
                # x_seq 维度通常是 [B, Seq_Len, NX]
                x_seq, bp = batch
                # 取 t0 作为输入，t1 作为目标进行单步验证
                bx = x_seq[:, 0, :] 
                by = x_seq[:, 1, :]
            else:
                # 情况 B: Legacy 格式 (input, target, params)
                bx, by, bp = batch
            
            # [安全检查] 确保输入维度是 [B, C, NX] (即 [Batch, Channel, Spatial])
            # 如果是 [B, NX]，则增加 Channel 维度 -> [B, 1, NX]
            if bx.dim() == 2: bx = bx.unsqueeze(1)
            if by.dim() == 2: by = by.unsqueeze(1)

            # 移动到设备
            bx, by, bp = bx.to(config["DEVICE"]), by.to(config["DEVICE"]), bp.to(config["DEVICE"])
            
            # 模型推理
            pred = model(bx, bp)
            
            # 反归一化 (恢复到物理空间)
            pred_phys = normalizer.decode(pred)
            by_phys = normalizer.decode(by)
            
            # 计算 Batch 指标
            batch_metrics = calculate_metrics(pred_phys, by_phys, dx)
            
            # 累加指标 (加权平均)
            for k, v in batch_metrics.items():
                agg_metrics[k] = agg_metrics.get(k, 0.0) + v * bx.shape[0]
            
            count += bx.shape[0]
            
    # 计算平均值
    return {k: v/count for k, v in agg_metrics.items()}

# --- 训练函数 1: LFO (RESTORED Pretrain Logic) ---
def train_lfo_strict(model, model_name, train_loader, test_loader, config, normalizer, dx):
    model = model.to(config["DEVICE"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["LR"], weight_decay=config["WEIGHT_DECAY"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config["SCHEDULER_STEP"], gamma=config["SCHEDULER_GAMMA"])
    
    metrics_names = ["loss", "MSE", "RMSE", "MAE", "nRMSE", "MaxError", "Rel_L2", "Rel_H1"]
    history = {k: [] for k in metrics_names}
    
    # 获取外推步数 K
    K = config.get("ROLLOUT_STEPS", 1)
    epochs = config["EPOCHS"]
    
    start_time = time.time()
    print(f"\n>>> Training {model_name} with Rollout Steps K={K}...")
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0

        is_pretrain = epoch < 0.3*epochs
        w_rec = config["W_REC"] if is_pretrain else 0.4
        w_flow = 0.0 if is_pretrain else config["W_FLOW"]
        w_roll = 0.0 if is_pretrain else config["W_ROLL"]
        stage = "Pretrain" if is_pretrain else "Joint"
        for batch in train_loader:
            # 适配 DataLoader 返回 (Sequence, Params) 或 (u_t, u_t+1, Params)
            if len(batch) == 2:
                x_seq, params = batch # x_seq: [B, K+1, C, NX]
            else:
                bx, by, bp = batch
                x_seq = torch.stack([bx, by], dim=1) # [B, 2, C, NX]
                params = bp
                
            x_seq = x_seq.to(config["DEVICE"])
            params = params.to(config["DEVICE"])
            dt_scale = params[:, 1].view(-1, 1, 1) * 10.0
            
            optimizer.zero_grad()
            
            # --- 1. Initial Encoding (t0) ---
            u_0 = x_seq[:, 0] # [B, C, NX]
            z_curr = model.enc(u_0)
            
            # Reconstruction Loss for t0 (Autoencoder constraint)
            u_0_hat = model.dec(z_curr)
            loss_rec = F.mse_loss(u_0_hat, u_0)
            
            loss_roll = 0.0
            loss_flow = 0.0
            
            # 确定实际可用的步数
            steps_available = x_seq.shape[1] - 1
            
            # --- 2. Rollout Loop (t0 to tK) ---
            for k in range(steps_available):
                u_next_true = x_seq[:, k+1]
                
                # Flow Matching Loss Target (Teacher Forcing)
                with torch.no_grad():
                    z_next_true = model.enc(u_next_true)
                
                # 预测速度 v(z^{(k)})
                v_pred = model.vf(z_curr, params)
                
                # Flow Target
                v_target = (z_next_true - z_curr) / (dt_scale + 1e-6)
                loss_flow += F.mse_loss(v_pred, v_target)
                
                # Euler Integration: z^{(k+1)} = z^{(k)} + v * dt
                z_next_pred = z_curr + v_pred * dt_scale
                
                # Decode: \hat{u}_{t0 + (k+1)dt}
                u_next_hat = model.dec(z_next_pred)
                
                # --- Rollout Loss Accumulation ---
                # \sum || u_{true} - \hat{u} ||^2
                loss_roll += F.mse_loss(u_next_hat, u_next_true)
                
                # Update for next step (Autoregressive)
                z_curr = z_next_pred

            # Average Flow Loss
            if steps_available > 0:
                loss_flow = loss_flow / steps_available
            
            # Total Loss
            loss = w_rec * loss_rec + w_flow * loss_flow + w_roll * loss_roll
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
        
        scheduler.step()
        if (epoch + 1) % 3 == 0:
            loss_val = total_loss/len(train_loader)
            val_res = evaluate(model, test_loader, config, normalizer)
            history["loss"].append(loss_val)
            for k, v in val_res.items(): history[k].append(v)
            print(f"Ep {epoch+1:04d} [{stage}] | Loss: {loss_val:.4e} | L2: {val_res['Rel_L2']:.4e} | MaxErr: {val_res['MaxError']:.4e}")

    print(f"[{model_name}] Generating visualization data...")
    # 可视化部分取第一个 batch 做演示
    batch = next(iter(test_loader)) 
    if len(batch) == 2:
         x_seq, params = batch
         x_init = x_seq[0:1, 0] # [1, C, NX]
         params_vis = params[0:1]
    else: # (bx, by, bp) legacy
         bx, by, bp = batch
         x_init = bx[0:1]
         params_vis = bp[0:1] 
    
    x_init = x_init.to(config["DEVICE"])
    params_vis = params_vis.to(config["DEVICE"])
    
    model.eval()
    # 1. 记录初始状态
    preds = [normalizer.decode(x_init).cpu().numpy().squeeze()]
    
    # 2. 调用 inference 进行 NT 步潜空间外推 (统一逻辑)
    with torch.no_grad():
        # inference 返回的是 list of tensors [u_t1, u_t2, ...]
        rollout_preds = model.inference(x_init, params_vis, config["NT"])
        
        # 3. 解码收集
        for p in rollout_preds:
            preds.append(normalizer.decode(p).cpu().numpy().squeeze())
            
    pred_vis_array = np.array(preds)

    train_time = time.time() - start_time
    save_model_results(config, model_name, history, train_time, count_parameters(model), pred_vis_array, model)
    return history

# --- 训练函数 2: Baseline (Restored PINO) ---
def train_baseline(model, model_name, train_loader, test_loader, config, normalizer, dx):
    model = model.to(config["DEVICE"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["LR"], weight_decay=config["WEIGHT_DECAY"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config["SCHEDULER_STEP"], gamma=config["SCHEDULER_GAMMA"])
    
    metrics_names = ["loss", "MSE", "RMSE", "MAE", "nRMSE", "MaxError", "Rel_L2", "Rel_H1"]
    history = {k: [] for k in metrics_names}
    
    start_time = time.time()
    print(f"\n>>> Training {model_name}...")
    eqn_type = config["EXPERIMENT_ID"] 
    
    for epoch in range(config["EPOCHS"]):
        model.train()
        total_loss = 0
        from tqdm import tqdm
        pbar = tqdm(train_loader, desc=f"Ep {epoch+1}/{config["EPOCHS"]}", leave=False)
        for batch in pbar:
            # [MODIFIED] 适配不同的 DataLoader 返回格式
            if len(batch) == 2:
                # Sequence format: (x_seq, params)
                x_seq, bp = batch # x_seq: [B, K+1, NX]
                # Baseline 仅训练单步 t -> t+1
                bx = x_seq[:, 0, :] # [B, NX]
                by = x_seq[:, 1, :] # [B, NX]
                
                # [FIX] 增加 Channel 维度: [B, NX] -> [B, 1, NX]
                if bx.dim() == 2: bx = bx.unsqueeze(1)
                if by.dim() == 2: by = by.unsqueeze(1)
            else:
                # Legacy format: (bx, by, bp)
                bx, by, bp = batch
                # 同样确保有 Channel 维度
                if bx.dim() == 2: bx = bx.unsqueeze(1)
                if by.dim() == 2: by = by.unsqueeze(1)

            bx, by, bp = bx.to(config["DEVICE"]), by.to(config["DEVICE"]), bp.to(config["DEVICE"])
            
            optimizer.zero_grad()
            pred = model(bx, bp)
            loss = F.mse_loss(pred, by)
            
            # [Restored] PINO Physics Loss
            if "PINO" in model_name:
                # 反归一化到物理空间计算残差
                pred_phys = normalizer.decode(pred)
                bx_phys = normalizer.decode(bx)
                
                # bp contains [nu, dt]
                nu = bp[:, 0].view(-1, 1, 1)
                dt = bp[:, 1].view(-1, 1, 1)
                
                p_loss = physics_loss_1d(pred_phys, bx_phys, bp, dt, dx, eqn_type=eqn_type)
                loss += 0.5 * p_loss 
            
            loss.backward()
            # [关键修改] 梯度裁剪：防止 NaN 的绝对核心
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
        
        scheduler.step()

        if (epoch + 1) % 3 == 0:
            loss_val = total_loss/len(train_loader)
            val_res = evaluate(model, test_loader, config, normalizer)
            history["loss"].append(loss_val)
            for k, v in val_res.items(): history[k].append(v)
            print(f"Ep {epoch+1:04d} [{config['EPOCHS']}] | Loss: {loss_val:.4e} | L2: {val_res['Rel_L2']:.4e} | MaxErr: {val_res['MaxError']:.4e}")
            
    # Viz
    print(f"[{model_name}] Generating visualization data...")
    # [MODIFIED] 适配测试集解包
    batch = next(iter(test_loader))
    if len(batch) == 2:
        x_seq, bp = batch
        bx = x_seq[:, 0, :] # [B, NX]
    else:
        bx, by, bp = batch
        
    bx, bp = bx[0:1].to(config["DEVICE"]), bp[0:1].to(config["DEVICE"])
    
    # =========================================================
    # [关键修复] 必须确保输入是 3 维 [Batch, Channel, Spatial]
    # Mamba/FNO 等模型都需要 Channel 维度
    # =========================================================
    if bx.ndim == 2:
        bx = bx.unsqueeze(1)  # [1, 1024] -> [1, 1, 1024]
        
    model.eval()
    preds = [normalizer.decode(bx).cpu().numpy().squeeze()]
    curr = bx
    
    with torch.no_grad():
        for _ in range(config["NT"]):
            curr = model(curr, bp) # 现在 curr 是 3 维的，不会报错了
            preds.append(normalizer.decode(curr).cpu().numpy().squeeze())
            
    pred_vis_array = np.array(preds)

    train_time = time.time() - start_time
    save_model_results(config, model_name, history, train_time, count_parameters(model), pred_vis_array ,  model)
    return history


# ==============================================================================
# 6. 分析与可视化功能
# ==============================================================================
def plot_spacetime_heatmap(u_field, title, output_dir, filename, vmin=None, vmax=None):
    """绘制时空热力图 (x-t)，支持统一颜色标尺"""
    output_dir = os.path.join(CONFIG["RESULT_DIR"], "figures", output_dir)
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.join(output_dir, filename)
    plt.figure(figsize=(6, 4))
    # [修改点] 传入 vmin 和 vmax 固定颜色范围
    sns.heatmap(u_field, cmap="jet", cbar=True, vmin=vmin, vmax=vmax)
    plt.title(title); plt.xlabel("Space (x)"); plt.ylabel("Time (t)")
    plt.tight_layout(); plt.savefig(filename, dpi=300); plt.close()

def plot_snapshots_1d(u_true, u_pred, model_name, times_to_plot, dt, output_dir):
    """
    [NEW] 绘制 1D 多个时刻的波形对比快照
    
    修改说明：
    1. 计算 u_true 的全局最小值和最大值。
    2. 为所有子图设置统一的 set_ylim。
    这样可以确保不同模型生成的图片纵坐标刻度完全一致，便于审稿人观察。
    """
    output_dir = os.path.join(CONFIG["RESULT_DIR"], "figures", output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    num_snaps = len(times_to_plot)
    fig, axes = plt.subplots(1, num_snaps, figsize=(4*num_snaps, 3.5), sharey=True)
    
    # [新增] 计算统一的纵坐标范围 (基于 Ground Truth)
    # 增加 10% 的余量 (margin) 让波峰波谷不至于顶格
    y_min_gt = u_true.min()
    y_max_gt = u_true.max()
    margin = (y_max_gt - y_min_gt) * 0.1
    # 设定固定的 ylim，不随模型预测值变化而变化
    ylim_fixed = (y_min_gt - margin, y_max_gt + margin)

    if num_snaps == 1: axes = [axes]
    
    for i, t_idx in enumerate(times_to_plot):
        if t_idx >= len(u_true): continue
        
        ax = axes[i]
        # True
        ax.plot(u_true[t_idx], 'k-', linewidth=2, label='Ground Truth' if i==0 else "")
        # Pred
        ax.plot(u_pred[t_idx], 'r--', linewidth=2, label=f'{model_name}' if i==0 else "")
        
        real_time = t_idx * dt
        ax.set_title(f"t = {real_time:.2f}")
        ax.set_xlabel("x")
        
        # [新增] 强制应用统一的 Y 轴范围
        ax.set_ylim(ylim_fixed)

        if i == 0: ax.set_ylabel("u(x,t)")
        ax.grid(True, linestyle=':', alpha=0.6)
        
    fig.legend(loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"snapshots_{model_name}.png"), dpi=300, bbox_inches='tight')
    plt.close()

def plot_error_evolution(u_true_vis, loaded_preds, dt, output_dir):
    """
    [NEW] 绘制误差随时间变化的曲线 (Error vs Time step)
    计算每个时间步的相对 L2 误差并绘图。
    """
    output_dir = os.path.join(CONFIG["RESULT_DIR"], "figures", output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    
    for name, u_pred in loaded_preds.items():
        # Ensure length match
        L = min(len(u_true_vis), len(u_pred))
        
        # Calculate Relative L2 Error at each time step
        err_t = []
        for t in range(L):
            # L2 Error for step t
            diff = np.linalg.norm(u_pred[t] - u_true_vis[t])
            norm = np.linalg.norm(u_true_vis[t]) + 1e-8 # Add epsilon
            err_t.append(diff / norm)
            
        # Plot
        time_axis = np.arange(L) * dt
        plt.plot(time_axis, err_t, label=name, linewidth=2)

    plt.title("Error Accumulation over Time (Rollout Stability)")
    plt.xlabel("Time (t)")
    plt.ylabel("Relative L2 Error")
    plt.yscale('log') # 使用对数坐标更能看清误差增长趋势
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "error_evolution_log.png"), dpi=300)
    plt.close()

def load_experiments(config):
    loaded_results = {}
    loaded_preds_vis = {} # 仅用于画图的单样本
    loaded_preds_full = {} # [NEW] 用于统计的 100 样本
    loaded_targets_full = {} # [NEW]

    checkpoints_dir = os.path.join(config["RESULT_DIR"], "checkpoints")
    print(f"\n>>> Scanning for Saved Results in {checkpoints_dir}...")
    
    if not os.path.exists(checkpoints_dir): return {}, {}, {}, {}

    for entry in os.scandir(checkpoints_dir):
        if entry.is_dir():
            model_name = entry.name
            res_path = os.path.join(entry.path, "results.pt")
            
            # 尝试加载结果字典
            if os.path.exists(res_path):
                try:
                    loaded_results[model_name] = torch.load(res_path, map_location="cpu")
                except:
                    print(f"Error loading {res_path}")

            # 加载单样本可视化 (旧逻辑兼容)
            vis_path = os.path.join(entry.path, "viz_prediction.npy")
            if os.path.exists(vis_path):
                loaded_preds_vis[model_name] = np.load(vis_path)
            
            # [NEW] 加载全量评估数据
            full_pred_path = os.path.join(entry.path, "all_preds.npy")
            full_tgt_path = os.path.join(entry.path, "all_targets.npy")
            
            if os.path.exists(full_pred_path):
                loaded_preds_full[model_name] = np.load(full_pred_path)
                if os.path.exists(full_tgt_path):
                    loaded_targets_full[model_name] = np.load(full_tgt_path)

            if model_name in loaded_results:
                print(f"Found: {model_name} | Full Eval Data: {'YES' if model_name in loaded_preds_full else 'NO'}")

    return loaded_results, loaded_preds_vis, loaded_preds_full, loaded_targets_full

def calculate_rollout_metrics_over_time(u_true, u_pred, dx):
    """
    [NEW] 计算整个 Rollout 过程每一帧的 MSE, Rel L2, Rel H1
    """
    T = min(len(u_true), len(u_pred))
    mse_list = []
    l2_list = []
    h1_list = []
    
    for t in range(T):
        p = u_pred[t]
        gt = u_true[t]
        diff = p - gt
        
        # 1. MSE
        mse = np.mean(diff**2)
        mse_list.append(mse)
        
        # 2. Rel L2
        l2_err = np.linalg.norm(diff)
        l2_gt = np.linalg.norm(gt) + 1e-8
        l2_list.append(l2_err / l2_gt)
        
        # 3. Rel H1 (基于中心差分计算梯度)
        # np.roll(u, -1) -> u[i+1], np.roll(u, 1) -> u[i-1]
        grad_p = (np.roll(p, -1) - np.roll(p, 1)) / (2*dx)
        grad_gt = (np.roll(gt, -1) - np.roll(gt, 1)) / (2*dx)
        grad_diff = grad_p - grad_gt
        
        err_h1 = np.sqrt(np.sum(diff**2) + np.sum(grad_diff**2))
        gt_h1 = np.sqrt(np.sum(gt**2) + np.sum(grad_gt**2)) + 1e-8
        h1_list.append(err_h1 / gt_h1)
        
    return np.array(mse_list), np.array(l2_list), np.array(h1_list)

def plot_rollout_metrics_curves(metrics_dict, dt, output_dir):
    """
    [NEW] 绘制 MSE, Rel L2, Rel H1 随时间变化的曲线
    metrics_dict结构: {model_name: {'MSE': array, 'Rel_L2': array, 'Rel_H1': array}}
    """
    os.makedirs(output_dir, exist_ok=True)
    metric_names = ['MSE', 'Rel_L2', 'Rel_H1']
    
    for metric in metric_names:
        plt.figure(figsize=(10, 6))
        for name, data in metrics_dict.items():
            vals = data[metric]
            # 建立时间轴
            time_axis = np.arange(len(vals)) * dt
            plt.plot(time_axis, vals, label=name, linewidth=2)
        
        plt.title(f"{metric} Evolution over Time (Rollout)")
        plt.xlabel("Time (t)")
        plt.ylabel(metric)
        plt.yscale('log') # 使用对数坐标，因为误差随时间通常呈指数增长，线性坐标会导致早期误差看不清
        plt.grid(True, which="both", ls="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"rollout_curve_{metric}.png"), dpi=300)
        plt.close()

def run_analysis(loaded_results, loaded_preds_vis, loaded_preds_full, loaded_targets_full, u_true_vis, config):

    dmin = -2e-5
    dmax = 2e-5
    emax = 0.5e-5

    if not loaded_results: return
    print(">>> Generating Analysis Reports (Reviewer Enhanced)...")
    
    dx = config["LX"] / config["NX"]
    
    # 1. Spacetime Heatmaps
    # 确保 u_true_vis 不为 None
    if u_true_vis is not None:
        plot_spacetime_heatmap(u_true_vis, "Ground Truth", "heatmaps_gt", "ground_truth.png", vmin=dmin, vmax=dmax)
    
    # 2. Snapshots & Heatmaps for Predictions
    T_total = len(u_true_vis) if u_true_vis is not None else 0
    times_to_plot = [0, T_total//5, 2*T_total//5, 3*T_total//5, 4*T_total//5, T_total-1]
    
    dt_vis = 1.0 
    if hasattr(config, "DT_SAVE"): dt_vis = config.get("DT_SAVE", 1.0)
    
    # [FIX] 修正变量名: loaded_preds -> loaded_preds_vis
    for name, u_pred in loaded_preds_vis.items():
        L = min(len(u_true_vis), len(u_pred))
        
        # 绘制预测热力图
        plot_spacetime_heatmap(u_pred[:L], f"{name} Prediction", "heatmap_pred", f"pred_{name}.png", vmin=dmin, vmax=dmax)
        
        # 绘制误差热力图
        if u_true_vis is not None:
            error = np.abs(u_true_vis[:L] - u_pred[:L])
            plot_spacetime_heatmap(error, f"{name} Abs Error", "heatmap_error", f"error_{name}.png", vmin=0, vmax=emax)
            
            # 绘制快照对比图
            plot_snapshots_1d(u_true_vis, u_pred, name, times_to_plot, dt_vis, "snapshots")

    # 4. Training Metrics Plots (Loss, etc.)
    keys_to_plot = ["Rel_L2", "Rel_H1", "nRMSE", "MaxError", "loss"]
    curve_path = os.path.join(config["RESULT_DIR"], "figures", "curve_line_train")
    os.makedirs(curve_path, exist_ok=True)
    
    for key in keys_to_plot:
        plt.figure(figsize=(10, 6))
        has_data = False
        for name, res in loaded_results.items():
            hist = res.get("hist", {})
            if key in hist and len(hist[key]) > 0: 
                plt.plot(hist[key], label=name, linewidth=2)
                has_data = True
        
        if has_data:
            plt.yscale('log'); plt.title(f"{key} vs Epochs"); plt.xlabel("per 3 epochs"); plt.ylabel(key)
            plt.grid(True, which="both", ls="--", alpha=0.5); plt.legend()
            plt.savefig(os.path.join(curve_path, f"curve_{key}.png"), dpi=300)
        plt.close()

    # ==========================================================================
    # 5. 计算全时间步指标 -> 绘图 -> 提取表格数据 (使用 Full Data)
    # ==========================================================================
    print(">>> Calculating Metrics on 100 samples...")
    
    all_models_rollout_metrics = {}
    table_rows = []
    
    # 获取任意一个 GT 作为时间参考
    if len(loaded_targets_full) > 0:
        first_key = list(loaded_targets_full.keys())[0]
        u_true_stats = loaded_targets_full[first_key]
        T_total = u_true_stats.shape[1]
    else:
        T_total = len(u_true_vis) if u_true_vis is not None else 0

    steps = T_total - 1
    checkpoint_indices = [int(steps * r) for r in [0.2, 0.4, 0.6, 0.8, 1.0]]
    checkpoint_indices = [i for i in checkpoint_indices if i < T_total]

    final_agg_metrics = {}

    for name, res in loaded_results.items():
        # 如果有全量数据，使用全量数据计算；否则降级使用单样本
        if name in loaded_preds_full and name in loaded_targets_full:
            preds = loaded_preds_full[name]   # [100, NT, NX]
            targets = loaded_targets_full[name] # [100, NT, NX]
        elif name in loaded_preds_vis and u_true_vis is not None:
            preds = loaded_preds_vis[name][np.newaxis, ...] # [1, NT, NX]
            targets = u_true_vis[np.newaxis, ...]
            print(f"[{name}] Warning: Using single sample for stats.")
        else:
            continue
            
        # --- 计算指标 (Vectorized over Batch) ---min_len = min(preds.shape[1], targets.shape[1])
        min_len = min(preds.shape[1], targets.shape[1])
        preds = preds[:, :min_len, :]
        targets = targets[:, :min_len, :]
        diff = preds - targets
        
        # 1. MSE per step: mean over (B, NX) -> [NT]
        mse_seq = np.mean(diff**2, axis=(0, 2))
        
        # 2. Rel L2 per step
        l2_err = np.linalg.norm(diff, axis=2)
        l2_true = np.linalg.norm(targets, axis=2) + 1e-8
        rel_l2_seq = np.mean(l2_err / l2_true, axis=0)
        
        # 3. Rel H1 per step
        grad_p = (np.roll(preds, -1, axis=2) - np.roll(preds, 1, axis=2)) / (2*dx)
        grad_t = (np.roll(targets, -1, axis=2) - np.roll(targets, 1, axis=2)) / (2*dx)
        grad_diff = grad_p - grad_t
        
        h1_err = np.sqrt(np.sum(diff**2, axis=2) + np.sum(grad_diff**2, axis=2))
        h1_true = np.sqrt(np.sum(targets**2, axis=2) + np.sum(grad_t**2, axis=2)) + 1e-8
        rel_h1_seq = np.mean(h1_err / h1_true, axis=0)

        all_models_rollout_metrics[name] = {
            "MSE": mse_seq, "Rel_L2": rel_l2_seq, "Rel_H1": rel_h1_seq
        }
        
        # 提取 Checkpoints 存表
        for idx in checkpoint_indices:
            if idx >= len(mse_seq): continue
            table_rows.append({
                "Model": name,
                "Checkpoint": f"{idx/steps:.1f}T", 
                "MSE": mse_seq[idx],
                "Rel_L2": rel_l2_seq[idx],
                "Rel_H1": rel_h1_seq[idx]
            })
            
        # 聚合整条轨迹的平均指标
        final_agg_metrics[name] = {
            "MSE_Avg": np.mean(mse_seq),
            "Rel_L2_Avg": np.mean(rel_l2_seq),
            "Rel_H1_Avg": np.mean(rel_h1_seq),
            "Time (s)": res.get("Time", 0),
            "Params": res.get("Params", 0)
        }

    # C. 绘制曲线
    curve_output_dir = os.path.join(config["RESULT_DIR"], "figures", "rollout_curves")
    plot_rollout_metrics_curves(all_models_rollout_metrics, dt_vis, curve_output_dir)
    
    # D. 保存表格
    if table_rows:
        df_rollout = pd.DataFrame(table_rows)
        df_rollout.to_csv(os.path.join(config["RESULT_DIR"], "rollout_checkpoint_table.csv"), index=False)
        print("\n>>> Checkpoint Table (Sample):\n", df_rollout.head(5))

    # E. Final Summary CSV
    df_final = pd.DataFrame(final_agg_metrics).T
    df_final.to_csv(os.path.join(config["RESULT_DIR"], "final_detailed_results.csv"))
    print("\n>>> Final Aggregated Results:\n", df_final)
    
    # F. Bar Charts
    bar_path = os.path.join(config["RESULT_DIR"], "figures", "bar_charts")
    os.makedirs(bar_path, exist_ok=True)
    
    for metric_name in df_final.columns:
        plt.figure(figsize=(10, 6))
        names = df_final.index.tolist()
        values = df_final[metric_name].values
        
        palette = sns.color_palette("viridis", len(names))
        if metric_name in ["MSE_Avg", "Rel_L2_Avg", "Rel_H1_Avg"]:
            palette = sns.color_palette("magma", len(names))
            
        bars = plt.bar(names, values, color=palette)
        plt.title(f"Comparison: {metric_name}")
        plt.xticks(rotation=45)
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, yval, f"{yval:.2e}", 
                     va='bottom', ha='center', fontsize=9)
            
        plt.tight_layout()
        safe_name = metric_name.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
        plt.savefig(os.path.join(bar_path, f"bar_{safe_name}.png"), dpi=300)
        plt.close()

# ==============================================================================
# 7. 主流程
# ==============================================================================
def train(trained = True):
    result = get_data_1d(CONFIG)
    # [FIX] 更加稳健的解包逻辑
    if len(result) == 3: 
        train_data, test_data, normalizer = result
    else: 
        train_data, test_data = result; normalizer = None

    print("Moving data to GPU memory...")
    dev = CONFIG["DEVICE"]
    # [FIXED] 使用循环动态移动数据到 GPU，解决 tuple index out of range 错误
    # 原代码试图访问 [2]，但现在只有 [0]和[1]
    train_data = tuple(t.to(dev) for t in train_data)
    test_data = tuple(t.to(dev) for t in test_data)
    if normalizer: normalizer.cuda()
    
    train_dl = DataLoader(TensorDataset(*train_data), batch_size=CONFIG["BATCH_SIZE"], shuffle=True)
    test_dl = DataLoader(TensorDataset(*test_data), batch_size=CONFIG["BATCH_SIZE"], shuffle=False)
    dx = CONFIG["LX"] / CONFIG["NX"]

    # GT Vis Setup
    gt_path = os.path.join(CONFIG["RESULT_DIR"], "ground_truth_vis.npy")
    print("Creating GT for viz...")
    if len(test_data) == 2:
        # 数据格式: [N, Seq_Len, NX], [N, 2]
        # 我们取第一个样本的完整序列作为 GT
        # test_data[0] 是序列 x_seq
        sample_seq = test_data[0][0] # [Seq_Len, NX]
        u_true_vis = normalizer.decode(sample_seq).cpu().numpy()
    else:
        # Legacy 格式 (bx, by, bp)
        preds = [normalizer.decode(test_data[0][0:1]).cpu().numpy().squeeze()] 
        for i in range(min(CONFIG["NT"], len(test_data[1]))):
            preds.append(normalizer.decode(test_data[1][i:i+1]).cpu().numpy().squeeze())
        u_true_vis = np.array(preds)
    np.save(gt_path, u_true_vis)

    models = {
                "Mamba": MambaNO1D(in_ch=1, out_ch=1, d_model=64, d_state=32, n_layers=8),
                "FNO": FNO1D(modes=8, width=108),            
                "DeepONet": DeepONet1D(CONFIG["NX"] , width=178), 
                "UNO": UNO1D( width=64, modes=8),           
                "PINO": PINO1D(modes=8, width=108),        
                "WNO": WNO1D(width=324),    
                "LFO": LFO1D(latent_ch=16, width=64,  modes=4) 
            }

    if trained:
        for name , model in models.items():
            print(f"name:{name} : {count_parameters(model)} params")
        
        for name, model in models.items():
            if "LFO" in name: train_lfo_strict(model, name, train_dl, test_dl, CONFIG, normalizer, dx)
            else: train_baseline(model, name, train_dl, test_dl, CONFIG, normalizer, dx)
    else:
        # [MODIFIED] 评估模式：自动补全缺失的测试数据
        print("\n>>> Evaluation Mode: Checking for missing test data...")
        for name, model in models.items():
            # 这里调用补全函数
            # 仅当 models 里的模型在 checkpoints 文件夹里有对应记录时才尝试补全
            ckpt_path = os.path.join(CONFIG["RESULT_DIR"], "checkpoints", name)
            if os.path.exists(ckpt_path):
                ensure_eval_data_exists(model, name, CONFIG, normalizer)
            else:
                print(f"Skipping {name} (No checkpoint found)")

   # GT Vis Generation (Reuse existing logic or create if missing)
    gt_path = os.path.join(CONFIG["RESULT_DIR"], "ground_truth_vis.npy")
    if not os.path.exists(gt_path):
        # 借用 ensure_eval_data_exists 里产生的 targets，或者简单取一个
        # 这里简单取一个用于画图
        u_test, _, _ = get_full_test_data_for_eval(CONFIG, normalizer, num_samples=1)
        np.save(gt_path, u_test[0].cpu().numpy())
    
    u_true_vis = np.load(gt_path) # [NT, NX]

    # 分析流程
    # [MODIFIED] 这里的 loaded_results 现在会包含 loaded_preds_full
    loaded_results, loaded_preds_vis, loaded_preds_full, loaded_targets_full = load_experiments(CONFIG)
    
    run_analysis(loaded_results, loaded_preds_vis, loaded_preds_full, loaded_targets_full, u_true_vis, CONFIG)
    print(f"\nAll results saved to {CONFIG['RESULT_DIR']}")

# ==============================================================================
# 8. 消融实验：Rollout Training for Baselines
# ==============================================================================
def train_baseline_roll(model, model_name, train_loader, test_loader, config, normalizer, dx):
    """
    针对 Baseline 模型 (FNO, Mamba, DeepONet 等) 的改进版自回归训练函数。
    逻辑：
    1. Pretrain 阶段 (前30%): 仅训练单步预测 t->t+1。
    2. Rollout 阶段 (后70%): 开启 K 步自回归，Loss = Loss_1step + W_ROLL * Loss_Rollout。
    """
    model = model.to(config["DEVICE"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["LR"], weight_decay=config["WEIGHT_DECAY"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config["SCHEDULER_STEP"], gamma=config["SCHEDULER_GAMMA"])
    
    # 定义记录指标
    metrics_names = ["loss", "MSE", "RMSE", "MAE", "nRMSE", "MaxError", "Rel_L2", "Rel_H1"]
    history = {k: [] for k in metrics_names}
    
    # 配置参数
    epochs = config["EPOCHS"]
    pretrain_epochs = int(epochs * 0.3)
    K_steps = config.get("ROLLOUT_STEPS", 1)
    w_roll_cfg = config.get("W_ROLL", 1.0)
    
    start_time = time.time()
    print(f"\n>>> [Ablation] Training {model_name} | Steps={K_steps} | W_Roll={w_roll_cfg} | Pretrain={pretrain_epochs} eps")
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        # 判断阶段
        is_pretrain = epoch < pretrain_epochs
        curr_w_roll = 0.0 if is_pretrain else w_roll_cfg
        stage_desc = "Pretrain" if is_pretrain else "Rollout"

        for batch in train_loader:
            # 1. 解析数据
            if len(batch) == 2:
                x_seq, bp = batch 
            else:
                bx, by, bp = batch
                x_seq = torch.stack([bx, by], dim=1)
            
            x_seq = x_seq.to(config["DEVICE"])
            bp = bp.to(config["DEVICE"])
            
            # x_seq: [B, Seq_Len, NX]
            # Baseline 模型通常需要 Channel 维度 [B, 1, NX]
            if x_seq.dim() == 3:
                x_seq = x_seq.unsqueeze(2) # [B, Seq_Len, 1, NX]

            B, Seq_Len, C, NX = x_seq.shape
            
            # 2. 确定时间窗口
            # 确保有足够的步数进行 Rollout
            needed_steps = K_steps if not is_pretrain else 1
            max_start = Seq_Len - 1 - needed_steps
            
            if max_start < 0:
                t_start = 0
                actual_k = Seq_Len - 1
            else:
                # 随机采样起始点 (Data Augmentation)
                t_start = torch.randint(0, max_start + 1, (1,)).item()
                actual_k = needed_steps
            
            # 3. 初始化输入
            curr_x = x_seq[:, t_start, :, :] # [B, 1, NX]
            
            optimizer.zero_grad()
            
            # ==========================================
            # Step A: 基础单步 Loss (Always On)
            # ==========================================
            target_1 = x_seq[:, t_start + 1, :, :]
            pred_1 = model(curr_x, bp)
            loss_1step = F.mse_loss(pred_1, target_1)
            
            loss_final = loss_1step
            
            # ==========================================
            # Step B: 多步 Rollout Loss (仅第二阶段开启)
            # ==========================================
            if not is_pretrain and actual_k > 1:
                loss_roll_acc = 0.0
                curr_roll = pred_1 # 从预测值继续推演
                rollout_count = 0
                
                for k in range(1, actual_k):
                    # 目标是 t_start + 1 + k
                    target_next = x_seq[:, t_start + 1 + k, :, :]
                    
                    # 自回归预测
                    pred_next = model(curr_roll, bp)
                    
                    # 累加 Loss
                    loss_roll_acc += F.mse_loss(pred_next, target_next)
                    
                    # 更新状态 (BPTT)
                    curr_roll = pred_next
                    rollout_count += 1
                
                if rollout_count > 0:
                    loss_roll_acc = loss_roll_acc / rollout_count
                    loss_final = loss_1step + curr_w_roll * loss_roll_acc

            # 4. 反向传播
            loss_final.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # 关键
            optimizer.step()
            total_loss += loss_final.item()
        
        scheduler.step()

        # 验证步
        if (epoch + 1) % 3 == 0:
            loss_val = total_loss / len(train_loader)
            val_res = evaluate(model, test_loader, config, normalizer)
            history["loss"].append(loss_val)
            for k, v in val_res.items(): history[k].append(v)
            print(f"Ep {epoch+1:04d} [{stage_desc}] | Loss: {loss_val:.4e} | L2: {val_res['Rel_L2']:.4e} | MaxErr: {val_res['MaxError']:.4e}")

    # ==========================================================
    # 结果生成与保存
    # ==========================================================
    print(f"[{model_name}] Generating validation trajectories...")
    
    # 准备测试数据
    batch = next(iter(test_loader))
    if len(batch) == 2:
        x_seq_test, bp_test = batch
        x_init = x_seq_test[:, 0, :]
    else:
        bx, by, bp_test = batch
        x_init = bx
        
    x_init = x_init[0:1].to(config["DEVICE"])
    # 维度修正
    if x_init.dim() == 2: x_init = x_init.unsqueeze(1)
    
    bp_test = bp_test[0:1].to(config["DEVICE"])
    
    model.eval()
    
    preds = [normalizer.decode(x_init).cpu().numpy().squeeze()]
    curr = x_init
    
    with torch.no_grad():
        for _ in range(config["NT"]):
            curr = model(curr, bp_test)
            preds.append(normalizer.decode(curr).cpu().numpy().squeeze())
            
    pred_vis_array = np.array(preds)

    train_time = time.time() - start_time
    save_model_results(config, model_name, history, train_time, count_parameters(model), pred_vis_array, model)
    return history

def train_roll(trained=True):
    """
    消融实验主入口：
    使用 train_baseline_roll 对所有 Baseline 模型进行训练，
    验证 Rollout Training 对传统 Operator Learning 模型的通用有效性。
    """
    # 1. 加载数据
    result = get_data_1d(CONFIG)
    if len(result) == 3: 
        train_data, test_data, normalizer = result
    else: 
        train_data, test_data = result; normalizer = None

    print("Moving data to GPU memory...")
    dev = CONFIG["DEVICE"]
    train_data = tuple(t.to(dev) for t in train_data)
    test_data = tuple(t.to(dev) for t in test_data)
    if normalizer: normalizer.cuda()
    
    train_dl = DataLoader(TensorDataset(*train_data), batch_size=CONFIG["BATCH_SIZE"], shuffle=True)
    test_dl = DataLoader(TensorDataset(*test_data), batch_size=CONFIG["BATCH_SIZE"], shuffle=False)
    dx = CONFIG["LX"] / CONFIG["NX"]
    
    # 2. 定义待训练模型 (保持与主实验一致的配置)
    models = {
            "Mamba": MambaNO1D(in_ch=1, out_ch=1, d_model=64, d_state=32, n_layers=8),
            "FNO": FNO1D(modes=8, width=108),            
            "DeepONet": DeepONet1D(CONFIG["NX"] , width=178), 
            "UNO": UNO1D( width=64, modes=8),           
            "PINO": PINO1D(modes=8, width=108),        
            "WNO": WNO1D(width=324),    
        }
    if trained:
        print(f"\n====== Starting Ablation Study: Rollout Training (K={CONFIG['ROLLOUT_STEPS']}) ======")
        for name, model in models.items():
            print(f"Initializing {name} ({count_parameters(model)} params)...")
            # 调用新的训练函数
            train_baseline_roll(model, name, train_dl, test_dl, CONFIG, normalizer, dx)
    else:
        # [MODIFIED] 评估补全逻辑
        print("\n>>> Ablation Eval: Checking for missing test data...")
        for name, model in models.items():
            ckpt_path = os.path.join(CONFIG["RESULT_DIR"], "checkpoints", name)
            if os.path.exists(ckpt_path):
                ensure_eval_data_exists(model, name, CONFIG, normalizer)

    print("\nAll Ablation models trained. Check 'checkpoints' folder for results.")

    print("\n" + "="*60)
    print(">>> STARTING POST-TRAINING ANALYSIS")
    print("="*60)

    # [FIXED] 确保 Ground Truth 存在，如果不存在则生成
    gt_path = os.path.join(CONFIG["RESULT_DIR"], "ground_truth_vis.npy")
    if not os.path.exists(gt_path):
        print(">>> Creating GT for viz (from Test Data)...")
        # 使用 get_full_test_data_for_eval 获取第一个样本作为 GT
        u_test, _, _ = get_full_test_data_for_eval(CONFIG, normalizer, num_samples=1)
        np.save(gt_path, u_test[0].cpu().numpy()) # 保存第一个样本 [NT, NX]
    
    # 重新加载 GT
    u_true_vis = np.load(gt_path)

    loaded_results, loaded_preds_vis, loaded_preds_full, loaded_targets_full = load_experiments(CONFIG)
    run_analysis(loaded_results, loaded_preds_vis, loaded_preds_full, loaded_targets_full, u_true_vis, CONFIG)

if __name__ == "__main__":
    train(trained = False)
    # train_roll(trained = False)
