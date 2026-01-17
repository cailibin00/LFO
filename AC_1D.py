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
    "EXPERIMENT_ID": "AllenCahn_1D",  
    "SEED": 314,
    "DEVICE": torch.device("cuda:3" if torch.cuda.is_available() else "cpu"),
    "DATA_DIR": "generated_data",   
    "RESULT_DIR": "results_1d",
    
    "NX": 1024, 
    "NT": 100, 
    "LX": 2 * math.pi, 

    "TRAIN_RATIO": 0.8, 
    "BATCH_SIZE": 8,   
    "EPOCHS": 100,      
    
    "LR": 1e-3,     
    "WEIGHT_DECAY": 1e-5,       
    "SCHEDULER_STEP": 30,
    "SCHEDULER_GAMMA": 0.5,
    
    "ROLLOUT_STEPS": 100,
    
    "GAMMA": 0.95, 
    "W_REC": 1.0, "W_FLOW": 0.5, "W_ROLL": 0.1,     
}

CONFIG["RESULT_DIR"] = os.path.join("results_1d", CONFIG["EXPERIMENT_ID"])
os.makedirs(CONFIG["RESULT_DIR"], exist_ok=True)

print(f">>> Running 1D Benchmark: {CONFIG['EXPERIMENT_ID']}")
print(f">>> Physical Domain L={CONFIG['LX']:.2f}, Grid Points Nx={CONFIG['NX']}")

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
        # [CRITICAL FIX] 使用全局均值和方差，而不是逐点归一化
        # x shape: [N, Seq_Len, NX]
        # 计算整个张量的标量均值和标准差
        self.mean = torch.mean(x)
        self.std = torch.std(x)
        self.eps = eps

    def encode(self, x):
        return (x - self.mean) / (self.std + self.eps)

    def decode(self, x):
        return (x * (self.std + self.eps)) + self.mean
    
    def cuda(self):
        # 标量也可以 .to(device)
        self.mean = self.mean.to(CONFIG["DEVICE"])
        self.std = self.std.to(CONFIG["DEVICE"])

def get_data_1d(config):
    cache_path = os.path.join(config["RESULT_DIR"], "data_cache.pt")
    
    # 如果需要保留读取缓存逻辑，可以在这里检查 cache_path 是否存在并直接返回
    # 但根据你的代码结构，核心逻辑在下面

    print(f"Loading offline data from {config['DATA_DIR']}...")
    file_path = os.path.join(config['DATA_DIR'], f"{config['EXPERIMENT_ID']}.mat")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file {file_path} not found!")
    
    data = scipy.io.loadmat(file_path)
    
    # --- [关键修复] 自动维度对齐 ---
    u = torch.tensor(data['u'], dtype=torch.float32)
    expected_nx = config["NX"]
    
    # 判定逻辑：如果最后一维不是 NX，但第二维是 NX，说明需要转置
    # [N, X, T] -> [N, T, X] (常见于 KS 数据)
    if u.shape[-1] != expected_nx and u.shape[1] == expected_nx:
        print(f">>> Auto-Fixing Dimensions: {u.shape} -> Permute(0,2,1)")
        u = u.permute(0, 2, 1) 
    
    # 确保是 [N, T, X]
    print(f">>> Loaded Data Shape (Normalized to [N, T, X]): {u.shape}")

    # --- [关键修复] 强制时间步截断 ---
    # 我们只需要 Config 中定义的 NT 步 (长轨迹)
    target_nt = config.get("NT", 100)
    # 为了保证 Rollout 测试时不越界，稍微多取一点点，或者严格取 target_nt
    # 这里我们严格取 config['NT']，如果数据本身比 NT 长，则截断
    if u.shape[1] > target_nt:
        u = u[:, :target_nt, :]
    
    print(f"Raw Data Shape after truncation: {u.shape}") # Should be [N, NT, NX]
    
    t_grid = torch.tensor(data['t'].flatten(), dtype=torch.float32)
    dt = t_grid[1] - t_grid[0]
    
    # 参数 P (nu, dt)
    # P: [N_samples, 2]
    # 【修改】：不再重复 (repeat)，直接保持 [N, 2]
    P = torch.zeros(u.shape[0], 2)
    P[:, 1] = dt
    if "AllenCahn" in config['EXPERIMENT_ID']: P[:, 0] = 0.001

    # 【修改】：删除 sequences 构建循环，直接使用完整轨迹 u
    # X = u (Shape: [N, NT, NX])
    
    # 数据集分割
    total_samples = u.shape[0]
    train_size = int(total_samples * config["TRAIN_RATIO"])

    x_train = u[:train_size//3]
    p_train = P[:train_size//3]
    
    x_test = u[train_size:] 
    p_test = P[train_size:]
    
    # === 严禁删除：归一化逻辑 ===
    print("Normalizing data (Global Statistics)...")
    x_normalizer = UnitGaussianNormalizer(x_train)
    x_train = x_normalizer.encode(x_train)
    x_test = x_normalizer.encode(x_test)
    
    # 返回完整轨迹数据
    train_data = (x_train, p_train)
    test_data = (x_test, p_test)
    
    print(f"Train Data: {x_train.shape}, Test Data: {x_test.shape}")
    
    result = (train_data, test_data, x_normalizer)
    
    # === 严禁删除：缓存保存 ===
    torch.save(result, cache_path)
    return result

def get_full_test_data_for_eval(config, normalizer, num_samples=100):
    """
    直接读取 .mat 文件，提取未被切片的完整轨迹用于 Rollout 测试。
    取数据集的最后 20% 作为测试域，并截取前 num_samples 个。
    """
    print(f">>> Loading full trajectories for evaluation (Max {num_samples} samples)...")
    file_path = os.path.join(config['DATA_DIR'], f"{config['EXPERIMENT_ID']}.mat")
    data = scipy.io.loadmat(file_path)
    
    # 1. 读取并对齐维度 -> [N, T, X]
    u = torch.tensor(data['u'], dtype=torch.float32)
    expected_nx = config["NX"]
    if u.shape[-1] != expected_nx and u.shape[1] == expected_nx:
        u = u.permute(0, 2, 1) # [N, X, T] -> [N, T, X]
    
    # 2. 截取时间步 (与训练一致)
    # 训练时通常使用了 NT 步，这里我们要测试完整的 roll out
    # 假设 config["NT"] 是我们关心的评估长度
    target_nt = config.get("NT", 100)
    if u.shape[1] > target_nt + 1:
        u = u[:, :target_nt+1, :]
        
    # 3. 提取参数 P
    t_grid = torch.tensor(data['t'].flatten(), dtype=torch.float32)
    dt = t_grid[1] - t_grid[0]
    P = torch.zeros(u.shape[0], 2)
    P[:, 1] = dt
    if "AllenCahn" in config['EXPERIMENT_ID']: P[:, 0] = 0.001

    # 4. 划分测试集 (取最后 20%)
    total_samples = u.shape[0]
    test_start_idx = int(total_samples * (1 - config["TRAIN_RATIO"]))
    if total_samples == 1: test_start_idx = 0 # 只有一个样本时取全部
        
    u_test = u[test_start_idx:]
    p_test = P[test_start_idx:]
    
    # 5. 截取指定数量
    n_eval = min(num_samples, u_test.shape[0])
    u_test = u_test[:n_eval]
    p_test = p_test[:n_eval]
    
    u_test = u_test.to(config["DEVICE"])
    p_test = p_test.to(config["DEVICE"])
    
    # 6. 归一化 (使用训练好的 normalizer)
    u_test = normalizer.encode(u_test)
    
    print(f"    Eval Data Shape: {u_test.shape}")
    return u_test.to(config["DEVICE"]), p_test.to(config["DEVICE"])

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
        self.wno1 = WaveletConv1d(width, width)
        self.wno2 = WaveletConv1d(width, width)
        self.fc_out = nn.Conv1d(width, out_ch, 1)

    def forward(self, x, p=None):
        B, C, N = x.shape
        grid = torch.linspace(0, 1, N, device=x.device).view(1, 1, N).expand(B, -1, -1)
        x = torch.cat([x, grid], dim=1)
        x = self.fc_in(x)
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
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.modes = modes
        
        scale = 1.0 / (in_ch * out_ch)
        self.weights = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes, dtype=torch.cfloat))

    def compl_mul1d(self, input, weights):
        # (batch, in_channel, x), (in_channel, out_channel, x) -> (batch, out_channel, x)
        return torch.einsum("bix,iox->box", input, weights)

    def forward(self, x):
        B, C, L = x.shape
        x_ft = torch.fft.rfft(x)
        out_ft = torch.zeros(B, self.out_ch, x.size(-1)//2 + 1, device=x.device, dtype=torch.cfloat)
        
        # Select modes (handle cases where modes > available frequencies)
        k = min(self.modes, x.size(-1)//2 + 1)
        
        out_ft[:, :, :k] = self.compl_mul1d(
            x_ft[:, :, :k], 
            self.weights[:, :, :k]
        )
        return torch.fft.irfft(out_ft, n=L)

class FNOEncoder1D(nn.Module):
    def __init__(self, in_ch=1, latent_ch=16, width=32, modes=12):
        super().__init__()
        # +1 for grid (x coordinate)
        self.fc0 = nn.Conv1d(in_ch + 1, width, 1) 
        self.convs = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(3)])
        self.ws = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(3)])
        self.fc1 = nn.Conv1d(width, 64, 1)
        self.fc2 = nn.Conv1d(64, latent_ch, 1)

    def forward(self, u):
        B, C, L = u.shape
        # Add coordinate grid
        grid = torch.linspace(0, 1, L, device=u.device).view(1, 1, L).expand(B, -1, -1)
        x = torch.cat([u, grid], dim=1)
        
        x = self.fc0(x)
        for i in range(len(self.convs)):
            x = F.gelu(self.convs[i](x) + self.ws[i](x))
            
        x = F.gelu(self.fc1(x))
        return self.fc2(x)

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
            
        x = F.gelu(self.fc1(x))
        return self.fc2(x)

class LatentMeanFlowSpectralCond1D_Shared(nn.Module):
    def __init__(self, latent_ch=16, base_ch=16, cond_dim=16, modes=12):
        super().__init__()
        self.cond_mlp = nn.Sequential(nn.Linear(2, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim), nn.SiLU())
        
        # [MODIFIED] Input channels = latent + 1 (lambda) + cond_dim
        in_ch = latent_ch + 1 + cond_dim
        
        self.conv0 = nn.Conv1d(in_ch, base_ch, 1)
        self.spec1 = SpectralConv1d(base_ch, base_ch, modes)
        self.w1 = nn.Conv1d(base_ch, base_ch, 1)
        self.spec2 = SpectralConv1d(base_ch, base_ch, modes)
        self.w2 = nn.Conv1d(base_ch, base_ch, 1)
        self.conv_out = nn.Conv1d(base_ch, latent_ch, 1)

    def forward(self, z_mix, lam, params):
        """
        z_mix: [B, Latent, L]
        lam:   [B] or [B, 1, L]
        params:[B, 2]
        """
        B, C, L = z_mix.shape
        
        # 1. Process Conditions
        cond = self.cond_mlp(params).view(B, -1, 1).expand(B, -1, L)
        
        # 2. Process Lambda
        if lam.dim() == 1:
            lam_map = lam.view(B, 1, 1).expand(B, 1, L)
        else:
            lam_map = lam
            
        # 3. Concatenate: [z_mix, lambda, cond]
        x = torch.cat([z_mix, lam_map, cond], dim=1)
        
        # 4. Spectral Net
        x = self.conv0(x)
        x = F.gelu(self.spec1(x) + self.w1(x))
        x = F.gelu(self.spec2(x) + self.w2(x))
        return self.conv_out(x)

class LFO1D(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, latent_ch=16, width=32, modes=12):
        super().__init__()
        self.enc = FNOEncoder1D(in_ch=in_ch, latent_ch=latent_ch, width=width, modes=modes)
        # Use Shared Flow Model
        self.vf = LatentMeanFlowSpectralCond1D_Shared(latent_ch=latent_ch, base_ch=width, modes=modes, cond_dim=16)
        self.dec = FNODecoder1D(latent_ch=latent_ch, out_ch=out_ch, width=width, modes=modes)

    def forward(self, x, params):
        # Default single step forward (inference mode)
        # lam = 0 means we are at the start of the step
        z = self.enc(x)
        B, _, L = z.shape
        
        lam_zero = torch.zeros(B, device=x.device)
        v = self.vf(z, lam_zero, params)
        
        dt_scale = params[:, 1].view(-1, 1, 1) * 10.0 
        z_next = z + v * dt_scale
        return self.dec(z_next)
    
    # ------------------------------------------------------------------
    # [NEW] Inference: Latent Rollout
    # ------------------------------------------------------------------
    def inference(self, x_init, params, steps, refresh_interval=5):
        """
        refresh_interval: 每隔多少步进行一次 Re-encoding (回到物理空间再下去)
        """
        predictions = []
        
        # 1. 初始编码
        z_curr = self.enc(x_init)
        
        # 保存 t=0 的状态
        u_curr = self.dec(z_curr)
        predictions.append(u_curr)
        
        dt_scale = params[:, 1].view(-1, 1, 1) * 10.0
        B = z_curr.shape[0]
        lam_zeros = torch.zeros(B, device=x_init.device)
        
        # 潜空间步数计数器
        latent_step_count = 0
        
        for i in range(steps):
            # A. 潜空间演化一步
            v = self.vf(z_curr, lam_zeros, params)
            z_curr = z_curr + v * dt_scale
            
            # [可选] 数值稳定性钳制 (防止 NLS 极值爆炸)
            # z_curr = torch.clamp(z_curr, -50.0, 50.0) 
            
            # B. 解码得到当前物理预测
            u_pred = self.dec(z_curr)
            predictions.append(u_pred)
            
            latent_step_count += 1
            
            # C. 周期性重编码 (Re-encoding Strategy)
            if latent_step_count >= refresh_interval:
                # "浮出水面"：利用最新的物理预测 u_pred 重新生成 z_curr
                # 这会将潜在状态 z 修正回编码器所熟悉的流形上
                z_curr = self.enc(u_pred)
                latent_step_count = 0  # 重置计数器

        return torch.stack(predictions, dim=1) # [B, Steps+1, NX]
    # ------------------------------------------------------------------
    # [NEW] Train Step: Internal Mixup Logic
    # ------------------------------------------------------------------
    def train_step_components(self, x, x_next, params):
        # 1. Encode
        z = self.enc(x)
        z_next_target = self.enc(x_next).detach() # Detach target z
        
        # 2. Mixup Strategy
        B = x.shape[0]
        lam = torch.rand(B, device=x.device) # Uniform [0, 1]
        
        # z_mix = (1-λ)z + λz_next
        z_mix = (1.0 - lam.view(-1, 1, 1)) * z + lam.view(-1, 1, 1) * z_next_target
        
        # 3. Predict Flow at Mixed State
        # Network must learn correct velocity vector anywhere on the path
        v_pred_mix = self.vf(z_mix, lam, params)
        
        # 4. Standard Flow Prediction (lam=0) for Reconstruction Loss
        # We need z_next_pred starting from z to compute reconstruction error
        lam_zero = torch.zeros(B, device=x.device)
        v_pred_std = self.vf(z, lam_zero, params)
        
        dt_scale = params[:, 1].view(-1, 1, 1) * 10.0
        z_next_pred = z + v_pred_std * dt_scale
        
        return {
            "z": z, 
            "z_next_target": z_next_target, 
            "v_pred": v_pred_mix,    # Use Mixed Flow for Velocity Loss
            "dt_scale": dt_scale,
            "rec_x": self.dec(z), 
            "rec_x_next": self.dec(z_next_pred), # Reconstruct from standard path
            "pred": self.dec(z_next_pred)
        }

    # ------------------------------------------------------------------
    # [NEW] Training Rollout (K-Step)
    # ------------------------------------------------------------------
    def forward_rollout_train(self, x_seq, params, K):
        """
        x_seq: [B, K+1, NX] (t0, ... tK)
        """
        x_0 = x_seq[:, 0, :]
        z_curr = self.enc(x_0)
        
        predictions = []
        dt_scale = params[:, 1].view(-1, 1, 1) * 10.0
        B = z_curr.shape[0]
        lam_zeros = torch.zeros(B, device=x_seq.device)
        
        for k in range(K):
            # For rollout training, we use standard path (lam=0)
            v = self.vf(z_curr, lam_zeros, params)
            z_curr = z_curr + v * dt_scale
            predictions.append(self.dec(z_curr))
            
        return torch.stack(predictions, dim=1) # [B, K, NX]

# ==============================================================================
# 5. [核心恢复] 训练与评估流程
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
    B, C, N = u.shape
    k = torch.fft.rfftfreq(N, device=u.device) * (2 * math.pi / dx)
    u_hat = torch.fft.rfft(u)
    ik_pow = torch.pow(1j * k, order).view(1, 1, -1)
    u_hat_deriv = u_hat * ik_pow
    return torch.fft.irfft(u_hat_deriv, n=N)

def physics_loss_1d(pred, prev, params, dt, dx, eqn_type="KS"):
    """
    计算 1D PDE 的物理残差。
    支持: KS, Burgers, Allen-Cahn
    """
    # 1. 时间导数 (Backward Euler / Central Difference in Time)
    u_t = (pred - prev) / dt
    
    # 2. 空间项 F(u) 定义
    def compute_spatial_term(u_curr, p_val):
        epsilon = p_val[:, 0].view(-1, 1, 1)  # 参数 mu / nu / epsilon
        
        if "AllenCahn" in eqn_type:
            # [NEW] Allen-Cahn Residual
            # u_t - epsilon * u_xx + u^3 - u = 0
            # F(u) = -epsilon * u_xx + u^3 - u
            u_xx = fft_deriv_1d(u_curr, dx, 2)
            reaction = u_curr**3 - u_curr
            return -epsilon * u_xx + reaction
            
        return 0.0

    # 3. 计算残差 (Crank-Nicolson Scheme: 0.5 implicit + 0.5 explicit)
    F_pred = compute_spatial_term(pred, params)
    F_prev = compute_spatial_term(prev, params)
    
    residual = u_t + 0.5 * (F_pred + F_prev)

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

def evaluate(model, loader, config, normalizer):
    model.eval()
    dx = config["LX"] / config["NX"]
    
    agg_metrics = {}
    count = 0
    
    with torch.no_grad():
        for batch in loader:
            # [FIX] 动态处理数据解包
            if len(batch) == 2:
                x_seq, params = batch # x_seq: [B, T, NX] or [B, T, C, NX]
                
                # 1. 确保维度: [B, T, C, NX]
                if x_seq.ndim == 3:
                    x_seq = x_seq.unsqueeze(2)
                
                B, T, C, L = x_seq.shape
                
                # 2. 展平序列进行单步评估 (One-step prediction accuracy)
                # Input: t=0..T-2, Target: t=1..T-1
                # Reshape -> [B*(T-1), C, NX]
                bx = x_seq[:, :-1].reshape(-1, C, L)
                by = x_seq[:, 1:].reshape(-1, C, L)
                
                # 3. 扩展参数以匹配
                # params: [B, 2] -> [B*(T-1), 2]
                bp = params.repeat_interleave(T-1, dim=0)
                
            else:
                # 兼容旧格式 (bx, by, bp)
                bx, by, bp = batch
            
            bx = bx.to(config["DEVICE"])
            by = by.to(config["DEVICE"])
            bp = bp.to(config["DEVICE"])
            
            # Forward
            pred = model(bx, bp)
            
            # 反归一化
            pred_phys = normalizer.decode(pred)
            by_phys = normalizer.decode(by)
            
            # 计算 Batch 指标
            batch_metrics = calculate_metrics(pred_phys, by_phys, dx)
            
            # 累加
            for k, v in batch_metrics.items():
                agg_metrics[k] = agg_metrics.get(k, 0.0) + v * bx.shape[0]
            
            count += bx.shape[0]
            
    # Average
    return {k: v/count for k, v in agg_metrics.items()}

# --- 训练函数 1: LFO (RESTORED Pretrain Logic) ---
def train_lfo_strict(model, model_name, train_loader, test_loader, config, normalizer, dx):
    """
    Refactored training loop for LFO model with Global Single-Step Loss + Local Random Rollout Loss.
    """
    model = model.to(config["DEVICE"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["LR"], weight_decay=config["WEIGHT_DECAY"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config["SCHEDULER_STEP"], gamma=config["SCHEDULER_GAMMA"])
    
    metrics_names = ["loss", "MSE", "RMSE", "MAE", "nRMSE", "MaxError", "Rel_L2", "Rel_H1"]
    history = {k: [] for k in metrics_names}
    
    epochs = config["EPOCHS"]
    pretrain_epochs = int(epochs * 0.3)
    
    print(f"\n>>> Training {model_name} with Global Step ...")
    start_time = time.time()
    
    for epoch in range(epochs):
        model.train()
        total_epoch_loss = 0

        # 策略配置
        is_pretrain = epoch < pretrain_epochs
        w_rec = config["W_REC"] if is_pretrain else 0.0
        w_flow = 0.0 if is_pretrain else config["W_FLOW"]
        w_roll = 0.0 if is_pretrain else config["W_ROLL"]
        stage = "Pretrain" if is_pretrain else "Joint"

        # from tqdm import tqdm
        # pbar = tqdm(train_loader, desc=f"Ep {epoch+1}/{epochs}", leave=False)

        # 使用 enumerate 以便调试，或者配合 tqdm
        for batch in train_loader:
            # 1. 解包数据 [B, NT, NX], [B, 2]
            if len(batch) == 2:
                x_seq, params = batch 
            else:
                # 兼容旧逻辑保底
                bx, by, bp = batch
                x_seq = torch.stack([bx, by], dim=1) 
                params = bp
            
            x_seq = x_seq.to(config["DEVICE"]) 
            params = params.to(config["DEVICE"])
            
            # === 全局安全网：维度检查 ===
            # [B, NT, NX] -> [B, NT, 1, NX]
            if x_seq.ndim == 3:
                x_seq = x_seq.unsqueeze(2)
                
            B, NT, C, L = x_seq.shape
            
            optimizer.zero_grad()
            
            # ==================================================================
            # PART A: Global Single-Step Loss (全量单步损失)
            # 利用所有 T-1 个转换对来训练
            # ==================================================================
            
            # 构造输入与目标对: 0->1, 1->2, ..., T-2->T-1
            # Input: [B, NT-1, C, L]
            x_all_curr = x_seq[:, :-1]
            x_all_next_true = x_seq[:, 1:]
            
            # Flatten Batch and Time dimensions -> [B*(NT-1), C, L]
            flat_x_curr = x_all_curr.reshape(-1, C, L)
            flat_x_next_true = x_all_next_true.reshape(-1, C, L)
            
            # 扩展 Params 以匹配 Flatten 后的维度
            # params: [B, P] -> repeat_interleave -> [B*(NT-1), P]
            flat_params = params.repeat_interleave(NT - 1, dim=0)
            
            # 计算全量单步输出
            out_global = model.train_step_components(flat_x_curr, flat_x_next_true, flat_params)
            
            # A.1 全量重构损失 (Sobolev)
            loss_rec = get_sobolev_loss_1d(out_global["rec_x"], flat_x_curr, dx) + \
                       get_sobolev_loss_1d(out_global["rec_x_next"], flat_x_next_true, dx)
            
            # A.2 全量流场匹配损失 (Flow Matching)
            loss_flow = torch.tensor(0.0, device=config["DEVICE"])
            if not is_pretrain:
                v_target = (out_global["z_next_target"] - out_global["z"]) / (out_global["dt_scale"] + 1e-6)
                loss_flow = F.mse_loss(out_global["v_pred"], v_target)

            # ==================================================================
            # PART B: Local Rollout Loss (随机起点 Rollout)
            # ==================================================================
            loss_roll_val = torch.tensor(0.0, device=config["DEVICE"])
            rollout_steps = config["ROLLOUT_STEPS"]
            
            # 计算最大可能的起始点
            max_start_idx = NT - 1 - rollout_steps
            if max_start_idx < 0: max_start_idx = 0
            
            # 实际可用的步数
            actual_rollout_steps = min(rollout_steps, NT - 1)
            
            if not is_pretrain and actual_rollout_steps > 0:
                # === 修改：随机选择起始点 ===
                t_start = 0 #torch.randint(0, max_start_idx + 1, (1,), device=config["DEVICE"]).item()
                
                # 提取 Rollout 起始帧 [B, C, L]
                x_curr_roll = x_seq[:, t_start]
                # 提取 Rollout 目标序列 [B, Steps, C, L]
                target_seq_roll = x_seq[:, t_start + 1 : t_start + 1 + actual_rollout_steps]
                
                # Rollout 专用 dt_scale (使用原始 batch params)
                dt_scale_roll = params[:, 1].view(-1, 1, 1) * 10.0
                
                # 初始 Latent
                z_curr = model.enc(x_curr_roll)
                lam_zeros = torch.zeros(B, device=config["DEVICE"])
                
                total_weight = 0.0
                
                for k in range(actual_rollout_steps):
                    # B.1 演化
                    v_pred = model.vf(z_curr, lam_zeros, params)
                    z_next_pred = z_curr + v_pred * dt_scale_roll
                    
                    # B.2 解码
                    x_next_pred = model.dec(z_next_pred)
                    
                    # B.3 计算 Loss
                    step_loss = get_sobolev_loss_1d(x_next_pred, target_seq_roll[:, k], dx)
                    
                    # B.4 权重衰减
                    weight = 1.0 / actual_rollout_steps
                    loss_roll_val += weight * step_loss
                    total_weight += weight
                    
                    # B.5 更新状态
                    z_curr = z_next_pred
                
                if total_weight > 0:
                    loss_roll_val = loss_roll_val / total_weight

            # ==================================================================
            # PART C: Combine & Update
            # ==================================================================
            loss = w_rec * loss_rec + w_flow * loss_flow + w_roll * loss_roll_val
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_epoch_loss += loss.item()
            # pbar.set_postfix({'loss': loss.item()})
            
        scheduler.step()
        
        # === 严禁删除：验证循环 ===
        if (epoch + 1) % 3 == 0:
            loss_val = total_epoch_loss / len(train_loader)
            val_res = evaluate(model, test_loader, config, normalizer)
            history["loss"].append(loss_val)
            for k, v in val_res.items(): history[k].append(v)
            # === 严禁删除：日志打印 ===
            print(f"Ep {epoch+1:04d} [{stage}] | Loss: {loss_val:.4e} | L2: {val_res['Rel_L2']:.4e} | MaxErr: {val_res['MaxError']:.4e}")

    # ==========================================================================
    # 全量推理与保存 (必须保留)
    # ==========================================================================
    print(f"[{model_name}] Running full validation rollout...")
    model.eval()
    
    eval_u, eval_p = get_full_test_data_for_eval(config, normalizer, num_samples=100)
    all_preds = []
    
    with torch.no_grad():
        for i in range(eval_u.shape[0]):
            u_init = eval_u[i:i+1, 0:1, :] # Start at t=0
            p_sample = eval_p[i:i+1]
            pred_seq = model.inference(u_init, p_sample, config["NT"])
            pred_phys = normalizer.decode(pred_seq)
            all_preds.append(pred_phys.cpu().numpy())
            
    all_preds_array = np.concatenate(all_preds, axis=0)
    all_targets_array = normalizer.decode(eval_u).cpu().numpy()
    viz_pred_array = all_preds_array[0] 

    train_time = time.time() - start_time
    
    save_dir = os.path.join(config["RESULT_DIR"], "checkpoints", model_name)
    os.makedirs(save_dir, exist_ok=True)
    
    np.save(os.path.join(save_dir, "all_preds.npy"), all_preds_array)
    np.save(os.path.join(save_dir, "all_targets.npy"), all_targets_array)
    
    save_model_results(config, model_name, history, train_time, count_parameters(model), viz_pred_array, model)
    return history

def train_baseline(model, model_name, train_loader, test_loader, config, normalizer, dx):
    model = model.to(config["DEVICE"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["LR"], weight_decay=config["WEIGHT_DECAY"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config["SCHEDULER_STEP"], gamma=config["SCHEDULER_GAMMA"])
    
    metrics_names = ["loss", "MSE", "RMSE", "MAE", "nRMSE", "MaxError", "Rel_L2", "Rel_H1"]
    history = {k: [] for k in metrics_names}
    
    start_time = time.time()
    print(f"\n>>> Training {model_name} (Using ALL time steps)...")
    eqn_type = config["EXPERIMENT_ID"] 
    
    for epoch in range(config["EPOCHS"]):
        model.train()
        total_loss = 0
        
        for batch in train_loader:
            # 1. 解包数据 [B, NT, NX]
            if len(batch) == 2:
                x_seq, bp = batch 
            else:
                bx, by, bp = batch
                x_seq = torch.stack([bx, by], dim=1) # 兼容逻辑

            x_seq = x_seq.to(config["DEVICE"])
            bp = bp.to(config["DEVICE"])
            
            # === 全局安全网：维度检查 ===
            # [B, NT, NX] -> [B, NT, 1, NX]
            if x_seq.ndim == 3:
                x_seq = x_seq.unsqueeze(2)
            
            B, T, C, L = x_seq.shape
            
            # 2. [关键修改] Flatten Batch 和 Time 维度
            # 构造全量训练对：(t -> t+1) for all t
            # input: [B, T-1, C, L], target: [B, T-1, C, L]
            input_all = x_seq[:, :-1]
            target_all = x_seq[:, 1:]
            
            # 合并 Batch 和 Time 维度 -> [B*(T-1), C, L]
            bx = input_all.reshape(-1, C, L)
            by = target_all.reshape(-1, C, L)
            
            # 参数扩展: [B, 2] -> [B, T-1, 2] -> [B*(T-1), 2]
            bp_flat = bp.unsqueeze(1).repeat(1, T - 1, 1).reshape(-1, 2)
            
            # 3. 训练
            optimizer.zero_grad()
            
            # Forward
            pred = model(bx, bp_flat) 
            
            # 维度对齐 check
            if pred.ndim == 3 and by.ndim == 2: pred = pred.squeeze(1)
            
            loss = F.mse_loss(pred, by)
            
            # PINO Loss (保留)
            if "PINO" in model_name:
                pred_phys = normalizer.decode(pred)
                bx_phys = normalizer.decode(bx)
                nu = bp_flat[:, 0].view(-1, 1, 1)
                dt = bp_flat[:, 1].view(-1, 1, 1)
                p_loss = physics_loss_1d(pred_phys, bx_phys, bp_flat, dt, dx, eqn_type=eqn_type)
                loss += 0 * p_loss # 保持你的代码里的权重

            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        scheduler.step()

        # === 严禁删除：验证打印 ===
        if (epoch + 1) % 3 == 0:
            loss_val = total_loss/len(train_loader)
            val_res = evaluate(model, test_loader, config, normalizer)
            history["loss"].append(loss_val)
            for k, v in val_res.items(): history[k].append(v)
            print(f"Ep {epoch+1:04d} | Loss: {total_loss:.4e} | L2: {val_res['Rel_L2']:.4e} | H1: {val_res['Rel_H1']:.4e}")

    # ==========================================================================
    # 全量推理与保存 (必须保留)
    # ==========================================================================
    print(f"[{model_name}] Running full validation rollout...")
    model.eval()
    
    eval_u, eval_p = get_full_test_data_for_eval(config, normalizer, num_samples=100)
    all_preds = []
    
    with torch.no_grad():
        for i in range(eval_u.shape[0]):
            curr = eval_u[i:i+1, 0, :] 
            p_sample = eval_p[i:i+1]
            if curr.ndim == 2: curr = curr.unsqueeze(1)
            
            start_phys = normalizer.decode(curr).cpu().numpy()
            if start_phys.ndim == 3: start_phys = start_phys.squeeze(1)
            sample_preds = [start_phys]
            
            for t in range(config["NT"]):
                curr = model(curr, p_sample)
                curr_phys = normalizer.decode(curr).cpu().numpy()
                if curr_phys.ndim == 3: curr_phys = curr_phys.squeeze(1)
                sample_preds.append(curr_phys)
            
            pred_stack = np.array(sample_preds).transpose(1, 0, 2)
            all_preds.append(pred_stack)
            
    all_preds_array = np.concatenate(all_preds, axis=0)
    all_targets_array = normalizer.decode(eval_u).cpu().numpy()
    viz_pred_array = all_preds_array[0]

    train_time = time.time() - start_time
    
    save_dir = os.path.join(config["RESULT_DIR"], "checkpoints", model_name)
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, "all_preds.npy"), all_preds_array)
    np.save(os.path.join(save_dir, "all_targets.npy"), all_targets_array)

    save_model_results(config, model_name, history, train_time, count_parameters(model), viz_pred_array ,  model)
    return history

# ==============================================================================
# 6. 分析与可视化功能 (Metrics Enhanced)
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
    loaded_preds = {} # Keep for backward compatibility (single viz)
    loaded_full_data = {} # [NEW] {model: (preds_array, targets_array)}

    checkpoints_dir = os.path.join(config["RESULT_DIR"], "checkpoints")
    print(f"\n>>> Scanning for Saved Results in {checkpoints_dir}...")
    
    if not os.path.exists(checkpoints_dir): return {}, {}, {}

    for entry in os.scandir(checkpoints_dir):
        if entry.is_dir():
            model_name = entry.name
            res_path = os.path.join(entry.path, "results.pt")
            pred_path = os.path.join(entry.path, "viz_prediction.npy")
            
            # New full data paths
            full_pred_path = os.path.join(entry.path, "all_preds.npy")
            full_target_path = os.path.join(entry.path, "all_targets.npy")
            
            if os.path.exists(res_path):
                loaded_results[model_name] = torch.load(res_path, weights_only=False)
                
                if os.path.exists(pred_path):
                    loaded_preds[model_name] = np.load(pred_path)
                    
                if os.path.exists(full_pred_path) and os.path.exists(full_target_path):
                    print(f"Found Full Data for: {model_name}")
                    p_arr = np.load(full_pred_path)
                    t_arr = np.load(full_target_path)
                    loaded_full_data[model_name] = (p_arr, t_arr)
                    
    return loaded_results, loaded_preds, loaded_full_data

def calculate_rollout_metrics_averaged(all_preds, all_targets, dx):
    """
    [FIXED] 计算基于多个测试样本平均的 Rollout 指标曲线。
    支持自动处理 3D [N, T, NX] 和 4D [N, T, 1, NX] 输入。
    """
    # 1. 维度安全检查与修正
    if all_preds.ndim == 4:
        # 假设格式是 [N, T, C, NX]，如果 C=1 则压缩
        if all_preds.shape[2] == 1:
            all_preds = all_preds.squeeze(2)
        elif all_preds.shape[1] == 1: # 极少数情况 [N, 1, T, NX]
            all_preds = all_preds.squeeze(1)

    if all_targets.ndim == 4:
        if all_targets.shape[2] == 1:
            all_targets = all_targets.squeeze(2)
        elif all_targets.shape[1] == 1:
            all_targets = all_targets.squeeze(1)

    # 2. 确保长度对齐
    T = min(all_preds.shape[1], all_targets.shape[1])
    preds = all_preds[:, :T, :]
    targets = all_targets[:, :T, :]
    
    # [关键修复] 现在解包肯定是安全的
    N, T, NX = preds.shape
    
    mse_list = []
    l2_list = []
    h1_list = []
    
    # 逐时间步计算统计平均值
    for t in range(T):
        p_t = preds[:, t, :]    # [N, NX]
        gt_t = targets[:, t, :] # [N, NX]
        
        diff = p_t - gt_t
        
        # 1. MSE: Mean over (Samples + Space)
        mse_val = np.mean(diff**2) 
        mse_list.append(mse_val)
        
        # 2. Rel L2: Mean over Samples of (Norm_err / Norm_true)
        l2_err = np.linalg.norm(diff, axis=1)          # [N]
        l2_true = np.linalg.norm(gt_t, axis=1) + 1e-8  # [N]
        rel_l2_val = np.mean(l2_err / l2_true)
        l2_list.append(rel_l2_val)
        
        # 3. Rel H1: Sobolev Norm
        grad_p = (np.roll(p_t, -1, axis=1) - np.roll(p_t, 1, axis=1)) / (2*dx)
        grad_gt = (np.roll(gt_t, -1, axis=1) - np.roll(gt_t, 1, axis=1)) / (2*dx)
        grad_diff = grad_p - grad_gt
        
        err_h1_sq = np.sum(diff**2, axis=1) + np.sum(grad_diff**2, axis=1)
        true_h1_sq = np.sum(gt_t**2, axis=1) + np.sum(grad_gt**2, axis=1)
        
        h1_err = np.sqrt(err_h1_sq)
        h1_true = np.sqrt(true_h1_sq) + 1e-8
        
        rel_h1_val = np.mean(h1_err / h1_true)
        h1_list.append(rel_h1_val)
        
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

def run_analysis(loaded_results, loaded_preds, loaded_full_data, u_true_vis, config):
    if not loaded_results: return
    print(">>> Generating Analysis Reports (Statistical Enhanced)...")
    
    dx = config["LX"] / config["NX"]
    dt_vis = 1.0 # 默认
    if hasattr(config, "DT_SAVE"): dt_vis = config.get("DT_SAVE", 1.0)
    
    # 1. 定性可视化 (Heatmaps & Snapshots) - 保持使用单样本
    plot_spacetime_heatmap(u_true_vis, "Ground Truth", "heatmaps_gt", "ground_truth.png", vmin=-1.5e-3, vmax=1.5e-3)
    
    T_total = len(u_true_vis)
    times_to_plot = [0, T_total//5, 2*T_total//5, 3*T_total//5, 4*T_total//5, T_total-1]
    
    for name, u_pred in loaded_preds.items():
        L = min(len(u_true_vis), len(u_pred))
        plot_spacetime_heatmap(u_pred[:L], f"{name} Prediction", "heatmap_pred", f"pred_{name}.png", vmin=-1.5e-3, vmax=1.5e-3)
        # 误差热力图通常不需要负值，vmin=0
        plot_spacetime_heatmap(np.abs(u_true_vis[:L] - u_pred[:L]), f"{name} Abs Error", "heatmap_error", f"error_{name}.png", vmin=0, vmax=3e-3)
        plot_snapshots_1d(u_true_vis, u_pred, name, times_to_plot, dt_vis, "snapshots")

    # ==========================================================================
    # 2. 定量统计分析 (Statistical Curves & Tables)
    # ==========================================================================
    print(">>> Calculating Full Rollout Metrics (Averaged over samples)...")
    
    all_models_rollout_metrics = {}
    table_rows = []
    
    for name in loaded_results.keys():
        if name not in loaded_full_data:
            print(f"Warning: Full data not found for {name}, skipping statistical analysis.")
            continue
            
        full_preds, full_targets = loaded_full_data[name]
        
        # [关键补全] 调用上面定义的辅助函数
        mse_seq, l2_seq, h1_seq = calculate_rollout_metrics_averaged(full_preds, full_targets, dx)
        
        all_models_rollout_metrics[name] = {
            "MSE": mse_seq,
            "Rel_L2": l2_seq,
            "Rel_H1": h1_seq
        }
        
        # 提取关键点 (Checkpoints)
        current_T = len(mse_seq)
        checkpoints = [int(current_T * r) for r in [0.2, 0.4, 0.6, 0.8, 1.0]]
        checkpoints = [min(c, current_T-1) for c in checkpoints if c < current_T]
        
        for idx in checkpoints:
            table_rows.append({
                "Model": name,
                "Time": f"{idx * dt_vis:.1f}", 
                "Step": idx,
                "MSE": mse_seq[idx],
                "Rel_L2": l2_seq[idx],
                "Rel_H1": h1_seq[idx]
            })

    # A. 绘制统计误差曲线
    curve_output_dir = os.path.join(config["RESULT_DIR"], "figures", "rollout_curves_stats")
    plot_rollout_metrics_curves(all_models_rollout_metrics, dt_vis, curve_output_dir)
    
    # B. 保存统计表格
    if table_rows:
        df_rollout = pd.DataFrame(table_rows).drop_duplicates()
        rollout_csv_path = os.path.join(config["RESULT_DIR"], "rollout_final_stats.csv")
        df_rollout.to_csv(rollout_csv_path, index=False)
        print(f"Statistical Rollout Table saved to {rollout_csv_path}")

    # 3. Training Curves (保持不变)
    keys_to_plot = ["Rel_L2", "Rel_H1", "loss"]
    path_train = os.path.join(config["RESULT_DIR"], "figures", "curve_line_train")
    os.makedirs(path_train, exist_ok=True)
    for key in keys_to_plot:
        plt.figure(figsize=(8, 5))
        for name, res in loaded_results.items():
            hist = res["hist"]
            if key in hist and len(hist[key]) > 0: 
                plt.plot(hist[key], label=name)
        plt.yscale('log'); plt.title(key + " vs Epochs"); plt.legend(); plt.grid(True, ls="--")
        plt.xlabel("per 3 epochs");plt.ylabel(key)
        plt.savefig(os.path.join(path_train, f"curve_{key}.png"), dpi=300); plt.close()

    # 4. Final Aggregated Stats
    trajectory_metrics = {}
    for name in all_models_rollout_metrics.keys():
        mse_seq = all_models_rollout_metrics[name]["MSE"]
        l2_seq = all_models_rollout_metrics[name]["Rel_L2"]
        
        # 预先计算 RMSE 序列
        rmse_seq = np.sqrt(mse_seq)
        
        trajectory_metrics[name] = {
            "fRMSE": rmse_seq[-1],          # Final RMSE (最后一帧)
            "cRMSE": np.sum(rmse_seq),      # Cumulative RMSE (累积误差)
            "bRMSE": np.min(rmse_seq),      # [新增] Best RMSE (全序列最小误差)
            "Rel_L2_Avg": np.mean(l2_seq),  # Average Rel L2
            "WLR": np.max(l2_seq)           # [重命名] Worst Loss Ratio (峰值相对误差)
        }
        
    df_data = {}
    for name, res in loaded_results.items():
        metrics = res.get("Final", {})
        info = {"Time (s)": res.get("Time", 0), "Params": res.get("Params", 0)}
        traj_res = trajectory_metrics.get(name, {})
        df_data[name] = {**metrics, **info, **traj_res}
        
    df = pd.DataFrame(df_data).T
    
    # [修改] 调整列顺序，确保 cRMSE 和 bRMSE 优先显示
    priority_cols = ["fRMSE", "cRMSE", "bRMSE", "WLR", "Rel_L2_Avg", "Time (s)", "Params"]
    
    # 动态调整列（保留其他可能存在的列）
    exist_cols = [c for c in priority_cols if c in df.columns]
    remain_cols = [c for c in df.columns if c not in exist_cols]
    df = df[exist_cols + remain_cols]
    
    csv_path = os.path.join(config["RESULT_DIR"], "final_detailed_results_stats.csv")
    df.to_csv(csv_path)
    print("\nFinal Detailed Results (Stats) Table:"); print(df)

    # 5. [补充恢复] Bar Charts (对比图)
    bar_path = os.path.join(config["RESULT_DIR"], "figures", "bar_charts")
    os.makedirs(bar_path, exist_ok=True)
    
    # 只为数值型列画图
    for metric_name in df.columns:
        try:
            plt.figure(figsize=(10, 6))
            names = df.index.tolist()
            # 强制转为 float，防止非数值列报错
            values = df[metric_name].astype(float).values
            
            palette = sns.color_palette("viridis", len(names))
            if metric_name in ["fRMSE", "cRMSE", "Rel_L2_Avg", "MSE"]:
                palette = sns.color_palette("magma", len(names)) # 误差类用火热色系
                
            bars = plt.bar(names, values, color=palette)
            plt.title(f"Comparison: {metric_name}")
            plt.xticks(rotation=45)
            plt.grid(axis='y', linestyle='--', alpha=0.5)
            
            # 标数值
            for bar in bars:
                yval = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2, yval, f"{yval:.2e}", va='bottom', ha='center', fontsize=9)
                
            plt.tight_layout()
            safe_name = str(metric_name).replace(" ", "_").replace("/", "_")
            plt.savefig(os.path.join(bar_path ,f"bar_{safe_name}.png"), dpi=300); plt.close()
        except Exception as e:
            pass # 跳过非数值列

# ==============================================================================
# 7. 主流程
# ==============================================================================
def train(trained = True):
    # 1. 获取数据
    result = get_data_1d(CONFIG)
    
    # 拆包逻辑
    if len(result) == 3: 
        train_data, test_data, normalizer = result
    else: 
        # 如果缓存里只有2个元素，说明缓存是旧的，必须报错或重新生成
        print("!!! Warning: Cached data format is old (len=2). Please DELETE data_cache.pt and restart.")
        train_data, test_data = result
        normalizer = None # <--- 这就是导致全是 0 的罪魁祸首

    print("Moving data to GPU memory...")
    dev = CONFIG["DEVICE"]

    # [关键修复 1]：防止 IndexError: tuple index out of range
    # 自动判断数据里有几个元素，有几个搬几个
    if len(train_data) == 2:
        # LFO 新格式: (x_seq, params)
        train_data = (train_data[0].to(dev), train_data[1].to(dev))
        test_data = (test_data[0].to(dev), test_data[1].to(dev))
    else:
        # 旧格式: (x, y, params)
        train_data = (train_data[0].to(dev), train_data[1].to(dev), train_data[2].to(dev))
        test_data = (test_data[0].to(dev), test_data[1].to(dev), test_data[2].to(dev))

    if normalizer: normalizer.cuda()
    
    # 2. 准备 DataLoader
    train_dl = DataLoader(TensorDataset(*train_data), batch_size=CONFIG["BATCH_SIZE"], shuffle=True)
    test_dl = DataLoader(TensorDataset(*test_data), batch_size=CONFIG["BATCH_SIZE"], shuffle=False)
    dx = CONFIG["LX"] / CONFIG["NX"]

    # [关键修复 2]：防止 RuntimeError (通道数错误)
    # 自动检测输入维度
    x_sample = train_data[0]
    if x_sample.ndim == 4:
        # 格式: [N, Seq, Channels, NX] -> 通道在 index 2
        in_channels = x_sample.shape[2]
    else:
        # 格式: [N, Channels, NX] -> 通道在 index 1
        in_channels = x_sample.shape[1]
        
    out_channels = in_channels 
    print(f">>> Auto-detected: In_Channels={in_channels}, Out_Channels={out_channels}")

    # ==========================================================================
    # 3. GT 可视化准备 (强制重新生成指定样本)
    # ==========================================================================
    gt_path = os.path.join(CONFIG["RESULT_DIR"], "ground_truth_vis.npy")
    VIZ_INDEX = 2
    # [关键修改] 去掉了 "if os.path.exists: load" 的判断，强制每次重新生成
    print(f">>> [DEBUG] Generating GT for Index {VIZ_INDEX}...")
    
    # 1. 动态设置需要的样本数量
    needed_samples = VIZ_INDEX + 5
    
    if normalizer is None:
        # 如果是旧缓存导致 normalizer 丢失，尝试重新加载或报错
        raise RuntimeError("Normalizer is None! Please delete 'data_cache.pt' and restart.")

    # 2. 读取数据
    viz_u_raw, viz_p = get_full_test_data_for_eval(CONFIG, normalizer, num_samples=100)
    
    # 3. 检查样本数
    if viz_u_raw.shape[0] <= VIZ_INDEX:
        raise IndexError(f"Data only has {viz_u_raw.shape[0]} samples, needed index {VIZ_INDEX}.")

    # 4. 解码并提取
    viz_u_phys = normalizer.decode(viz_u_raw)
    u_true_vis = viz_u_phys[VIZ_INDEX].cpu().numpy()
    
    # 5. 维度修正 [Time, Space]
    if u_true_vis.ndim == 3: 
        u_true_vis = u_true_vis.squeeze(1)
        
    print(f">>> [SUCCESS] GT Data Range: {u_true_vis.min():.4f} ~ {u_true_vis.max():.4f}")

    # 保存（覆盖旧文件）
    np.save(gt_path, u_true_vis)
    
    # ==========================================================================
    # 2. 训练阶段 (如果 trained=False 则完全跳过)
    # ==========================================================================
    if trained: 
        fno_modes = 12  
        fno_width = 300 # 128 * 1.7
        pino_modes = 24
        pino_width = 204
        
        # LFO: Encoder(3)+Decoder(3)+Flow(2) = 8 layers. 
        # FNO has 3 layers. So LFO width should be smaller to match params.
        # W=80, M=24 -> Approx 2.2M
        lfo_width = 108
        lfo_modes = 32
        # DeepONet: Branch(3xW^2) + Trunk(3xW^2). W=512 -> Approx 1.6M + InputLayer.
        don_width = 819 # 512 * 1.6 
        # UNO: W=72 (UNO structure is heavy)
        uno_width = 178  
        # WNO: W=600 (WNO needs width)
        wno_width = 1280 

        models = {
            "Mamba": MambaNO1D(in_ch=1, out_ch=1, d_model=448, d_state=64, n_layers=2),
            "LFO": LFO1D(width=lfo_width, modes=lfo_modes, latent_ch=lfo_modes),    
            "DeepONet": DeepONet1D(CONFIG["NX"], width=don_width),
            "FNO": FNO1D(modes=fno_modes, width=fno_width),             
            "UNO": UNO1D(width=uno_width),           
            "PINO": PINO1D(modes=pino_modes, width=pino_width),        
            "WNO": WNO1D(width=wno_width),           
        }
        
            
        for name , model in models.items():
            print(f"name:{name} : {count_parameters(model)} params")
        
        for name, model in models.items():
            if "LFO" in name: 
                # 注意：这里需要你把上一轮回答里的 train_lfo_strict 也更新进去
                # 如果没更新也没关系，下面的修复代码会兜底
                train_lfo_strict(model, name, train_dl, test_dl, CONFIG, normalizer, dx)
            else: 
                train_baseline(model, name, train_dl, test_dl, CONFIG, normalizer, dx)
    

    # ==========================================================================
    # 3. 分析阶段 (这里是必须要执行的)
    # ==========================================================================
    loaded_results, loaded_preds, loaded_full_data = load_experiments(CONFIG)
    print(f">>> Updating visualization target to Sample Index: {VIZ_INDEX}...")
    for model_name, (full_preds, _) in loaded_full_data.items():
        # full_preds shape: [N_samples, Time, Space]
        if full_preds.shape[0] > VIZ_INDEX:
            # 提取指定样本并覆盖 loaded_preds
            # 这样 run_analysis 就会画出这个样本的图，而不是默认的第 0 个
            sample_pred = full_preds[VIZ_INDEX] 
            
            # 维度保险：确保是 [Time, Space]
            if sample_pred.ndim == 3 and sample_pred.shape[1] == 1:
                sample_pred = sample_pred.squeeze(1)
                
            loaded_preds[model_name] = sample_pred
            print(f"    [{model_name}] Switched visualization to sample {VIZ_INDEX}")
        else:
            print(f"    [{model_name}] Warning: Not enough samples to switch to {VIZ_INDEX}")
    # ... (Sanity check code kept same) ...
    print("\n>>> Sanity Checking Loaded Predictions...")
    for k, v in loaded_preds.items():
        if v.ndim == 3 and v.shape[1] == 1: loaded_preds[k] = v.squeeze(1)
        elif v.ndim == 3 and v.shape[2] == 1: loaded_preds[k] = v.squeeze(2)

    if not loaded_preds:
        print("No results found! Please set trained=True to run properly first.")
        return

    # [MODIFIED] 传入 loaded_full_data
    run_analysis(loaded_results, loaded_preds, loaded_full_data, u_true_vis, CONFIG)
    print(f"\nAll results saved to {CONFIG['RESULT_DIR']}")

# ==============================================================================
# 8. 消融实验：Rollout Training for Baselines
# ==============================================================================
def train_baseline_roll(model, model_name, train_loader, test_loader, config, normalizer, dx):
    model = model.to(config["DEVICE"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["LR"], weight_decay=config["WEIGHT_DECAY"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config["SCHEDULER_STEP"], gamma=config["SCHEDULER_GAMMA"])
    
    metrics_names = ["loss", "MSE", "RMSE", "MAE", "nRMSE", "MaxError", "Rel_L2", "Rel_H1"]
    history = {k: [] for k in metrics_names}
    
    epochs = config["EPOCHS"]
    pretrain_epochs = int(epochs * 0.3)
    K_steps = config.get("ROLLOUT_STEPS", 1)
    w_roll_cfg = config.get("W_ROLL", 1.0)
    
    start_time = time.time()
    print(f"\n>>> [Ablation] Training {model_name} | Steps={K_steps} | W_Roll={w_roll_cfg} | Pretrain={pretrain_epochs} eps")
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        is_pretrain = epoch < pretrain_epochs
        curr_w_roll = 0.0 if is_pretrain else w_roll_cfg
        stage_desc = "Pretrain" if is_pretrain else "Rollout"
      
        for batch in train_loader:
            if len(batch) == 2:
                x_seq, bp = batch 
            else:
                # 兼容旧格式保底
                bx, by, bp = batch
                x_seq = torch.stack([bx, by], dim=1) # 简单堆叠保底，实际上应该不需要
                
            x_seq = x_seq.to(config["DEVICE"])
            bp = bp.to(config["DEVICE"])
            
            # === 全局安全网：维度检查 ===
            if x_seq.ndim == 3:
                x_seq = x_seq.unsqueeze(2)
            
            B, NT, C, NX = x_seq.shape
            
            # 2. 确定时间窗口
            needed_steps = K_steps if not is_pretrain else 1
            max_start = NT - 1 - needed_steps
            
            if max_start < 0:
                t_start = 0 
                actual_k = NT - 1
            else:
                # === 修改：随机 t_start ===
                t_start = torch.randint(0, max_start + 1, (1,)).item()
                actual_k = needed_steps

            # 3. 初始化输入
            curr_x = x_seq[:, t_start, :, :] # [B, C, NX]
            
            optimizer.zero_grad()
            
            # Step A: 基础单步 Loss (Always On)
            target_1 = x_seq[:, t_start + 1, :, :]
            pred_1 = model(curr_x, bp)
            loss_1step = F.mse_loss(pred_1, target_1)
            
            loss_final = loss_1step
            
            # Step B: 多步 Rollout Loss
            if not is_pretrain and actual_k > 1:
                loss_roll_acc = 0.0
                curr_roll = pred_1 
                
                rollout_count = 0
                for k in range(1, actual_k):
                    target_next = x_seq[:, t_start + 1 + k, :, :]
                    pred_next = model(curr_roll, bp)
                    
                    loss_roll_acc += F.mse_loss(pred_next, target_next)
                    
                    curr_roll = pred_next
                    rollout_count += 1
                
                if rollout_count > 0:
                    loss_roll_acc = loss_roll_acc / rollout_count
                    loss_final = loss_1step + curr_w_roll * loss_roll_acc

            loss_final.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss_final.item()
        
        scheduler.step()

        # === 严禁删除：验证打印 ===
        if (epoch + 1) % 3 == 0:
            loss_val = total_loss / len(train_loader)
            val_res = evaluate(model, test_loader, config, normalizer)
            history["loss"].append(loss_val)
            for k, v in val_res.items(): history[k].append(v)
            print(f"Ep {epoch+1:04d} [{stage_desc}] | Loss: {loss_val:.4e} | L2: {val_res['Rel_L2']:.4e} | H1: {val_res['Rel_H1']:.4e}")

    # ==========================================================
    # 全量推理与保存 (必须保留)
    # ==========================================================
    print(f"[{model_name}] Generating validation data...")
    model.eval()
    
    eval_u, eval_p = get_full_test_data_for_eval(config, normalizer, num_samples=100)
    all_preds = []
    
    with torch.no_grad():
        for i in range(eval_u.shape[0]):
            curr = eval_u[i:i+1, 0, :] 
            p_sample = eval_p[i:i+1]
            if curr.ndim == 2: curr = curr.unsqueeze(1)
            
            start_phys = normalizer.decode(curr).cpu().numpy()
            if start_phys.ndim == 3: start_phys = start_phys.squeeze(1)
            sample_preds = [start_phys]
            
            for t in range(config["NT"]):
                curr = model(curr, p_sample)
                curr_phys = normalizer.decode(curr).cpu().numpy()
                if curr_phys.ndim == 3: curr_phys = curr_phys.squeeze(1)
                sample_preds.append(curr_phys)
            
            pred_stack = np.array(sample_preds).transpose(1, 0, 2)
            all_preds.append(pred_stack)
            
    all_preds_array = np.concatenate(all_preds, axis=0)
    all_targets_array = normalizer.decode(eval_u).cpu().numpy()
    viz_pred_array = all_preds_array[0]

    train_time = time.time() - start_time
    save_dir = os.path.join(config["RESULT_DIR"], "checkpoints", model_name)
    os.makedirs(save_dir, exist_ok=True)
    
    np.save(os.path.join(save_dir, "all_preds.npy"), all_preds_array)
    np.save(os.path.join(save_dir, "all_targets.npy"), all_targets_array)
    save_model_results(config, model_name, history, train_time, count_parameters(model), viz_pred_array, model)
    return history

def train_roll(trained=True):
    """
    消融实验主入口：
    使用 train_baseline_roll 对所有 Baseline 模型进行两阶段训练。
    """
    # 1. 加载数据
    result = get_data_1d(CONFIG)
    if len(result) == 3: 
        train_data, test_data, normalizer = result
    else: 
        train_data, test_data = result; normalizer = None

    print("Moving data to GPU memory...")
    dev = CONFIG["DEVICE"]
    
    # 简单处理 tuple 数据移动
    if len(train_data) == 2:
        train_data = tuple(t.to(dev) for t in train_data)
        test_data = tuple(t.to(dev) for t in test_data)
    else:
        train_data = tuple(t.to(dev) for t in train_data)
        test_data = tuple(t.to(dev) for t in test_data)

    if normalizer: normalizer.cuda()
    
    train_dl = DataLoader(TensorDataset(*train_data), batch_size=CONFIG["BATCH_SIZE"], shuffle=True)
    test_dl = DataLoader(TensorDataset(*test_data), batch_size=CONFIG["BATCH_SIZE"], shuffle=False)
    dx = CONFIG["LX"] / CONFIG["NX"]
    
    if trained:
        fno_modes = 12  
        fno_width = 300 # 128 * 1.7
        pino_modes = 24
        pino_width = 204
        don_width = 819 
        uno_width = 216 
        wno_width = 1280 
        models = {
            "Mamba": MambaNO1D(in_ch=1, out_ch=1, d_model=448, d_state=64, n_layers=2),
            "DeepONet": DeepONet1D(CONFIG["NX"], width=don_width),
            "FNO": FNO1D(modes=fno_modes, width=fno_width),             
            "UNO": UNO1D(width=uno_width, modes=8),           
            "PINO": PINO1D(modes=pino_modes, width=pino_width),        
            "WNO": WNO1D(width=wno_width),           
        }

        print(f"\n====== Starting Ablation: Two-Stage Rollout (K={CONFIG['ROLLOUT_STEPS']}, W={CONFIG.get('W_ROLL', 1.0)}) ======")
        
        for name, model in models.items():
            print(f"Initializing {name} ({count_parameters(model)} params)...")
            # 调用新的两阶段训练函数
            train_baseline_roll(model, name, train_dl, test_dl, CONFIG, normalizer, dx)
        
    print("\nAll Ablation models trained. Results saved to 'checkpoints'.")
    # ==========================================================================
    # 3. 分析阶段 (无论 trained 是否为 True，只要有 Checkpoints 都执行)
    # ==========================================================================
    print("\n" + "="*60)
    print(">>> STARTING POST-TRAINING ANALYSIS")
    print("="*60)

    # A. 准备 Ground Truth (u_true_vis)
    gt_path = os.path.join(CONFIG["RESULT_DIR"], "ground_truth_vis.npy")
    VIZ_INDEX = 2 # 统一使用 Index 2 进行可视化
    
    print(f">>> [Analysis] Generating GT for Index {VIZ_INDEX}...")
    
    if normalizer is None:
        raise RuntimeError("Normalizer is None! Cannot generate GT.")

    # 读取足够多的样本以覆盖 VIZ_INDEX
    needed_samples = VIZ_INDEX + 5
    viz_u_raw, viz_p = get_full_test_data_for_eval(CONFIG, normalizer, num_samples=100)
    
    if viz_u_raw.shape[0] <= VIZ_INDEX:
        # 如果样本不够，回退到 0
        print(f"!!! Warning: Not enough samples ({viz_u_raw.shape[0]}) for Index {VIZ_INDEX}. Reverting to 0.")
        VIZ_INDEX = 0

    # 解码并提取指定样本
    viz_u_phys = normalizer.decode(viz_u_raw)
    u_true_vis = viz_u_phys[VIZ_INDEX].cpu().numpy()
    
    # 维度修正 [Time, Space]
    if u_true_vis.ndim == 3: 
        u_true_vis = u_true_vis.squeeze(1)
        
    print(f">>> [SUCCESS] GT Data Range: {u_true_vis.min():.4f} ~ {u_true_vis.max():.4f}")
    np.save(gt_path, u_true_vis)

    # B. 加载实验结果
    loaded_results, loaded_preds, loaded_full_data = load_experiments(CONFIG)
    
    if not loaded_results:
        print("!!! No results found in checkpoints. Please run with trained=True first.")
        return

    # C. 更新可视化目标 (确保画图用的是 VIZ_INDEX)
    print(f">>> Updating visualization target to Sample Index: {VIZ_INDEX}...")
    for model_name, (full_preds, _) in loaded_full_data.items():
        # full_preds shape: [N_samples, Time, Space]
        if full_preds.shape[0] > VIZ_INDEX:
            sample_pred = full_preds[VIZ_INDEX] 
            # 维度保险
            if sample_pred.ndim == 3 and sample_pred.shape[1] == 1:
                sample_pred = sample_pred.squeeze(1)
            loaded_preds[model_name] = sample_pred
            print(f"    [{model_name}] Switched visualization to sample {VIZ_INDEX}")

    # D. 维度修复 (Sanity Checks)
    print(">>> Sanity Checking Loaded Predictions...")
    for k, v in loaded_preds.items():
        if v.ndim == 3 and v.shape[1] == 1: loaded_preds[k] = v.squeeze(1)
        elif v.ndim == 3 and v.shape[2] == 1: loaded_preds[k] = v.squeeze(2)

    if not loaded_preds:
        print("No prediction data loaded!")
        return

    # E. 执行分析和绘图
    run_analysis(loaded_results, loaded_preds, loaded_full_data, u_true_vis, CONFIG)
    print(f"\n>>> Analysis Completed. Outputs saved to: {CONFIG['RESULT_DIR']}")

if __name__ == "__main__":
    # train(trained = True)
    train_roll(trained = True)

