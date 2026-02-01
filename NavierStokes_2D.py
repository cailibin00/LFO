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
    # 可选: "NavierStokes_2D"
    "EXPERIMENT_ID": "NavierStokes_2D",  
    "EPOCHS": 100, 

    "SEED": 42,
    "DEVICE": torch.device("cuda:1" if torch.cuda.is_available() else "cpu"),
    "DATA_DIR": "generated_data",
    "RESULT_DIR": "results_lossParmas",
    
    "NX": 64, "NY": 64, "NT": 20, 
    # [MODIFIED] 添加 LX 和 LY 以解决 KeyError，对应 NS-2D 的物理尺寸
    "LX": 1.0, "LY": 1.0,          
    
    "TRAIN_RATIO": 0.8,
    "BATCH_SIZE": 8,    
    "LR": 1e-4, 
    "WEIGHT_DECAY": 1e-6,
    "SCHEDULER_STEP": 30,
    "SCHEDULER_GAMMA": 0.5,

    "ROLLOUT_STEPS": 20, 
    "GAMMA":0.9,
    "W_REC": 1.0, "W_FLOW": 0.5, "W_ROLL": 0.1,
}

CONFIG["RESULT_DIR"] = os.path.join(CONFIG["RESULT_DIR"], CONFIG["EXPERIMENT_ID"])
os.makedirs(CONFIG["RESULT_DIR"], exist_ok=True)
print(f">>> Running 2D Benchmark (Restored Logic): {CONFIG['EXPERIMENT_ID']}")

# ==============================================================================
# 2. 数据处理
# ==============================================================================
class UnitGaussianNormalizer(object):
    def __init__(self, x, eps=1e-5):
        super(UnitGaussianNormalizer, self).__init__()
        # [修正] 改为计算全局均值/标准差
        # NS 方程是平移不变的，必须使用全局统计量，不能按像素点归一化
        self.mean = torch.mean(x)
        self.std = torch.std(x)
        self.eps = eps
        print(f"Global Normalization (NS): Mean={self.mean.item():.4f}, Std={self.std.item():.4f}")

    def encode(self, x):
        return (x - self.mean) / (self.std + self.eps)

    def decode(self, x):
        return (x * (self.std + self.eps)) + self.mean
    
    def cuda(self):
        self.mean = self.mean.to(CONFIG["DEVICE"])
        self.std = self.std.to(CONFIG["DEVICE"])

def get_data_2d_diverse(config):
    # 路径检查
    cache_path = os.path.join(config["RESULT_DIR"], "data.pt")
    
    print(f"Loading offline data from {config['DATA_DIR']}...")
    file_path = os.path.join(config["DATA_DIR"], f"{config['EXPERIMENT_ID']}.mat")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found at {file_path}")
    
    raw_data = scipy.io.loadmat(file_path)
    
    # --- [NavierStokes 专属逻辑] ---
    if 'w' not in raw_data:
        raise KeyError(f"Expected key 'w' in NS data, but found {raw_data.keys()}")
    
    # 1. 原始形状: [Samples, H, W, T] (来自 gen_all_data.py)
    # 例如: [1000, 64, 64, 21]
    w = torch.tensor(raw_data['w'], dtype=torch.float32)
    print(f"Original Raw Data Shape: {w.shape}")

    # 2. 维度变换 -> [Samples, T, H, W]
    w = w.permute(0, 3, 1, 2)
    
    # 3. 增加通道维度 -> [Samples, T, 1, H, W]
    X = w.unsqueeze(2)

    # 4. 时间步截断 (Config NT=20, 数据通常有 21 帧)
    # 我们需要取前 NT+1 帧 (0到20)
    wanted_nt = config["NT"]
    if X.shape[1] > wanted_nt:
        print(f"Slicing time dimension: {X.shape[1]} -> {wanted_nt + 1}")
        X = X[:, :wanted_nt + 1]
    
    # 5. 物理参数设置 (Re=1000 -> nu=1e-3, dt=1.0)
    # 你的生成代码中 t_step=1.0
    nu = 1e-3
    dt = 1.0
    print(f"Setting Physics Params: nu={nu}, dt={dt}")
    P = torch.tensor([nu, dt], dtype=torch.float32).repeat(X.shape[0], 1)

    print(f"Final Training Data Shape: {X.shape}")
    print(f"Total Samples: {X.shape[0]}")
    
    # 计算每个 Epoch 的步数，帮助你判断训练是否过快
    steps_per_epoch = int(np.ceil(X.shape[0] * config["TRAIN_RATIO"] / config["BATCH_SIZE"]))
    print(f"Steps per Epoch (Train): {steps_per_epoch}")

    # 6. 划分训练/测试集
    train_size = int(X.shape[0] * config["TRAIN_RATIO"])
    x_train = X[:train_size]; p_train = P[:train_size]
    x_test = X[train_size:]; p_test = P[train_size:]
    
    # 序列模式: y = x (模型内部处理错位)
    y_train = x_train
    y_test = x_test

    print("Normalizing data (Global Statistics)...")
    x_normalizer = UnitGaussianNormalizer(x_train)
    x_train = x_normalizer.encode(x_train)
    x_test = x_normalizer.encode(x_test)
    y_train = x_normalizer.encode(y_train)
    y_test = x_normalizer.encode(y_test)
    
    result = ((x_train, y_train, p_train), (x_test, y_test, p_test), x_normalizer)
    torch.save(result, cache_path)
    return result

def get_full_test_data_for_eval(config, normalizer, num_samples=100):
    print(f"Loading full test trajectories (N={num_samples}) for evaluation...")
    
    # 复用 get_data 的逻辑读取缓存
    cache_path = os.path.join(config["RESULT_DIR"], "data.pt")
    if os.path.exists(cache_path):
        result = torch.load(cache_path, weights_only=False)
        # result: ((x_train, ...), (x_test, ...), normalizer)
        # x_test shape: [N_test, T, C, H, W]
        test_data = result[1][0] 
        p_test = result[1][2]
    else:
        # 如果缓存不存在，说明可能没运行过训练，尝试重新生成
        print("Cache not found, reloading from raw data...")
        result = get_data_2d_diverse(config)
        test_data = result[1][0]
        p_test = result[1][2]

    total_test = test_data.shape[0]
    n_eval = min(num_samples, total_test)
    
    # 提取前 n_eval 个样本
    u_test = test_data[:n_eval] # [100, T, C, H, W] (Normalized in storage)
    p_test = p_test[:n_eval]    # [100, 2]
    
    # 1. Inputs (归一化空间): 用于喂给模型
    u_test_norm = u_test.to(config["DEVICE"])
    # 2. Targets (物理空间): 用于计算误差
    u_test_phys = normalizer.decode(u_test_norm) 
    p_test = p_test.to(config["DEVICE"])
    
    return u_test_phys, u_test_norm, p_test

# ==============================================================================
# 3. 基准模型 (Baselines)
# ==============================================================================

# --- Baseline A: FNO ---
class SpectralConv2d_Base(nn.Module):
    def __init__(self, in_ch, out_ch, modes1, modes2):
        super().__init__()
        self.in_ch, self.out_ch = in_ch, out_ch
        self.modes1, self.modes2 = modes1, modes2
        scale = 1 / (in_ch * out_ch)
        self.weights1 = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2, dtype=torch.cfloat))

    def compl_mul2d(self, input, weights):
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(batchsize, self.out_ch,  x.size(-2), x.size(-1)//2 + 1, dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.modes1, :self.modes2] = self.compl_mul2d(x_ft[:, :, :self.modes1, :self.modes2], self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2] = self.compl_mul2d(x_ft[:, :, -self.modes1:, :self.modes2], self.weights2)
        return torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))

class FNO2D(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, modes=12, width=128):
        super().__init__()
        self.fc0 = nn.Linear(in_ch + 2, width) 
        self.conv0 = SpectralConv2d_Base(width, width, modes, modes)
        self.conv1 = SpectralConv2d_Base(width, width, modes, modes)
        self.w0 = nn.Conv2d(width, width, 1)
        self.w1 = nn.Conv2d(width, width, 1)
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, out_ch)

    def forward(self, x, p=None):
        B, C, H, W = x.shape
        gridx = torch.linspace(0, 1, W, device=x.device).view(1, 1, 1, W).expand(B, 1, H, W)
        gridy = torch.linspace(0, 1, H, device=x.device).view(1, 1, H, 1).expand(B, 1, H, W)
        x = torch.cat([x, gridx, gridy], dim=1)
        x = x.permute(0, 2, 3, 1)
        x = self.fc0(x)
        x = x.permute(0, 3, 1, 2)
        
        x = F.gelu(self.conv0(x) + self.w0(x))
        x = F.gelu(self.conv1(x) + self.w1(x))
        
        x = x.permute(0, 2, 3, 1)
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)
        x = x.permute(0, 3, 1, 2)
        return x

# --- Baseline B: DeepONet ---
class DeepONet2D(nn.Module):
    def __init__(self, nx, ny, width=500 , in_ch=1, out_ch=1):
        super().__init__()
        self.nx, self.ny = nx, ny
        self.out_ch = out_ch
        self.branch = nn.Sequential(nn.Linear(nx * ny * in_ch, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
        self.trunk = nn.Sequential(nn.Linear(2, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.final_fc = nn.Linear(width, out_ch) 
        y_grid = torch.linspace(0, 1, ny)
        x_grid = torch.linspace(0, 1, nx)
        grid_y, grid_x = torch.meshgrid(y_grid, x_grid, indexing='ij')
        self.register_buffer('grid', torch.stack([grid_x, grid_y], dim=-1).reshape(-1, 2))

    def forward(self, u, p=None):
        B = u.shape[0]
        u_flat = u.reshape(B, -1) 
        b_out = self.branch(u_flat) 
        t_out = self.trunk(self.grid) 
        inter = b_out.unsqueeze(1) * t_out.unsqueeze(0) 
        out = self.final_fc(inter) 
        return out.permute(0, 2, 1).view(B, self.out_ch, self.ny, self.nx) + self.bias

# --- Baseline C: UNO ---
class UNO2D(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, width=48, modes=12):
        super().__init__()
        self.width = width
        self.fc_in = nn.Conv2d(in_ch + 2, width, 1)
        self.conv1 = SpectralConv2d_Base(width, width*2, modes, modes)
        self.w1 = nn.Conv2d(width, width*2, 1)
        self.conv2 = SpectralConv2d_Base(width*2, width*2, modes//2, modes//2)
        self.w2 = nn.Conv2d(width*2, width*2, 1)
        self.conv3 = SpectralConv2d_Base(width*4, width, modes, modes)
        self.w3 = nn.Conv2d(width*4, width, 1)
        self.fc_out = nn.Sequential(nn.Conv2d(width, 128, 1), nn.ReLU(), nn.Conv2d(128, out_ch, 1))

    def forward(self, x, p=None):
        B, C, H, W = x.shape
        gridx = torch.linspace(0, 1, W, device=x.device).view(1, 1, 1, W).expand(B, 1, H, W)
        gridy = torch.linspace(0, 1, H, device=x.device).view(1, 1, H, 1).expand(B, 1, H, W)
        x_in = torch.cat([x, gridx, gridy], dim=1)
        x_in = self.fc_in(x_in)
        x1 = F.gelu(self.conv1(x_in) + self.w1(x_in))
        x1_down = F.avg_pool2d(x1, 2)
        x2 = F.gelu(self.conv2(x1_down) + self.w2(x1_down))
        x2_up = F.interpolate(x2, scale_factor=2, mode='bilinear', align_corners=False)
        x_cat = torch.cat([x2_up, x1], dim=1)
        x3 = F.gelu(self.conv3(x_cat) + self.w3(x_cat))
        return self.fc_out(x3)

# --- Baseline D: PINO ---
class PINO2D(FNO2D):
    # 架构与 FNO 一致
    pass

# --- Baseline E: WNO ---
class WaveletConv2d(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.conv_w = nn.Conv2d(in_channels * 4, out_channels, 1) # 4 subbands
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, x):
        x_even_w = x[:, :, :, ::2]
        x_odd_w = x[:, :, :, 1::2]
        L = (x_even_w + x_odd_w) / 2.0
        H = (x_even_w - x_odd_w) / 2.0
        L_even_h = L[:, :, ::2, :]
        L_odd_h = L[:, :, 1::2, :]
        H_even_h = H[:, :, ::2, :]
        H_odd_h = H[:, :, 1::2, :]
        LL = (L_even_h + L_odd_h) / 2.0
        LH = (L_even_h - L_odd_h) / 2.0
        HL = (H_even_h + H_odd_h) / 2.0
        HH = (H_even_h - H_odd_h) / 2.0
        feat = torch.cat([LL, LH, HL, HH], dim=1)
        out = F.gelu(self.conv_w(feat))
        out = F.interpolate(out, scale_factor=2, mode='bilinear', align_corners=False)
        return out * self.scale

class WNO2D(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, width=1024):
        super().__init__()
        self.fc_in_1 = nn.Conv2d(in_ch + 2, width, 1)
        self.fc_in_2 = nn.Conv2d(width, width, 1)
        self.wno1 = WaveletConv2d(width, width)
        self.wno2 = WaveletConv2d(width, width)
        self.fc_out = nn.Conv2d(width, out_ch, 1)

    def forward(self, x, p=None):
        B, C, H, W = x.shape
        gridx = torch.linspace(0, 1, W, device=x.device).view(1, 1, 1, W).expand(B, 1, H, W)
        gridy = torch.linspace(0, 1, H, device=x.device).view(1, 1, H, 1).expand(B, 1, H, W)
        x = torch.cat([x, gridx, gridy], dim=1)
        x = self.fc_in_1(x)
        x = self.fc_in_2(x)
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

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def selective_scan(self, u, dt, A, B, C, D):
        bs, l, d_inner = u.shape
        d_state = A.shape[1]
        dt_A = torch.exp(dt.unsqueeze(-1) * A) 
        dt_B = dt.unsqueeze(-1) * B.unsqueeze(2) 
        h = torch.zeros(bs, d_inner, d_state, device=u.device)
        ys = []
        for i in range(l):
            u_i = u[:, i, :].unsqueeze(-1)
            h = dt_A[:, i] * h + dt_B[:, i] * u_i
            y_i = torch.sum(h * C[:, i].unsqueeze(1), dim=-1)
            ys.append(y_i)
        y = torch.stack(ys, dim=1)
        return y + u * D

    def forward(self, x):
        residual = x
        x = self.norm(x)
        x_and_res = self.in_proj(x)
        (x_val, res_val) = x_and_res.split(split_size=[self.d_inner, self.d_inner], dim=-1)
        x_val = x_val.transpose(1, 2)
        x_val = self.conv1d(x_val)[:, :, :x.shape[1]]
        x_val = x_val.transpose(1, 2)
        x_val = self.act(x_val)
        x_dbl = self.x_proj(x_val) 
        (dt, B, C) = x_dbl.split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log.float()) 
        y = self.selective_scan(x_val, dt, A, B, C, self.D)
        y = y * self.act(res_val)
        out = self.out_proj(y)
        return out + residual

class MambaNO2D(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, d_model=128, d_state=16, n_layers=4, H=64, W=64, patch_size=32):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.H = H
        self.W = W
        self.patch_size = patch_size
        
        # 检查能否整除
        assert H % patch_size == 0 and W % patch_size == 0, "H and W must be divisible by patch_size"
        
        self.h_token = H // patch_size
        self.w_token = W // patch_size
        self.seq_len = self.h_token * self.w_token
        
        # 输入维度 = (in_ch + 2) * patch_size * patch_size
        input_dim = (in_ch + 2) * (patch_size ** 2)
        self.fc_in = nn.Linear(input_dim, d_model)
        
        # 绝对位置编码 (针对 Patch 后的序列)
        self.pos_embedding = nn.Parameter(torch.randn(1, self.seq_len, d_model) * 0.02)
        
        self.layers = nn.ModuleList([
            MambaLayer(d_model=d_model, d_state=d_state)
            for _ in range(n_layers)
        ])
        
        # 输出维度 = out_ch * patch_size * patch_size
        output_dim = out_ch * (patch_size ** 2)
        self.fc_out = nn.Linear(d_model, output_dim)

    def forward(self, x, p=None):
        # x: [B, C, H, W]
        B, C, H, W = x.shape
        
        # 1. 添加网格信息
        gridx = torch.linspace(0, 1, W, device=x.device).view(1, 1, 1, W).expand(B, 1, H, W)
        gridy = torch.linspace(0, 1, H, device=x.device).view(1, 1, H, 1).expand(B, 1, H, W)
        x = torch.cat([x, gridx, gridy], dim=1) # [B, C+2, H, W]
        
        # 2. Patching (分块)
        # 目标: 将 (H, W) 变成 (H/P, W/P)，每个点包含 P*P 个像素的信息
        # [B, C', H, W] -> [B, C', h_token, P, w_token, P]
        x = x.view(B, C + 2, self.h_token, self.patch_size, self.w_token, self.patch_size)
        # Permute: [B, h_token, w_token, C', P, P]
        x = x.permute(0, 2, 4, 1, 3, 5)
        # Flatten: [B, h_token * w_token, (C+2)*P*P]
        x = x.reshape(B, self.seq_len, -1)
        
        # 3. 投影与位置编码
        x = self.fc_in(x) # [B, L, d_model]
        x = x + self.pos_embedding
        
        # 4. Mamba Layers (序列长度现在很短，速度很快)
        for layer in self.layers:
            x = layer(x)
            
        # 5. 输出投影
        x = self.fc_out(x) # [B, L, out_ch * P * P]
        
        # 6. Unpatching (还原)
        # [B, h_token * w_token, out_ch * P * P] -> [B, out_ch, H, W]
        x = x.view(B, self.h_token, self.w_token, self.out_ch, self.patch_size, self.patch_size)
        # Permute back: [B, out_ch, h_token, P, w_token, P]
        x = x.permute(0, 3, 1, 4, 2, 5)
        # Reshape: [B, out_ch, H, W]
        x = x.reshape(B, self.out_ch, H, W)
        
        return x

# ==============================================================================
# 4. LFO 组件
# ==============================================================================
class SpectralConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, modes_x, modes_y):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.modes_x = modes_x
        self.modes_y = modes_y

        scale = 1.0 / (in_ch * out_ch)
        # Weights for the top-left corner (positive frequencies in X and Y)
        self.wr1 = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes_y, modes_x))
        self.wi1 = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes_y, modes_x))
        # Weights for the bottom-left corner (negative frequencies in Y)
        self.wr2 = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes_y, modes_x))
        self.wi2 = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes_y, modes_x))

    def compl_mul2d(self, a, br, bi):
        ar, ai = a.real, a.imag
        real = torch.einsum("bcxy,coxy->boxy", ar, br) - torch.einsum("bcxy,coxy->boxy", ai, bi)
        imag = torch.einsum("bcxy,coxy->boxy", ar, bi) + torch.einsum("bcxy,coxy->boxy", ai, br)
        return torch.complex(real, imag)

    def forward(self, x):
        B, C, Ny, Nx = x.shape
        x_ft = torch.fft.rfft2(x, dim=(-2, -1))
        out_ft = torch.zeros(B, self.out_ch, Ny, Nx // 2 + 1, device=x.device, dtype=torch.complex64)

        Ky = min(self.modes_y, Ny // 2)
        Kx = min(self.modes_x, Nx // 2 + 1)

        # 1. Top-left corner (Positive Y modes)
        out_ft[:, :, :Ky, :Kx] = self.compl_mul2d(
            x_ft[:, :, :Ky, :Kx],
            self.wr1[:, :, :Ky, :Kx],
            self.wi1[:, :, :Ky, :Kx]
        )

        # 2. Bottom-left corner (Negative Y modes)
        out_ft[:, :, -Ky:, :Kx] = self.compl_mul2d(
            x_ft[:, :, -Ky:, :Kx],
            self.wr2[:, :, :Ky, :Kx],
            self.wi2[:, :, :Ky, :Kx]
        )

        return torch.fft.irfft2(out_ft, s=(Ny, Nx), dim=(-2, -1))

class FNOEncoder2D(nn.Module):
    def __init__(self, in_ch=2, latent_ch=16, width=32, modes=12):
        super().__init__()
        self.fc0 = nn.Conv2d(in_ch + 2, width, 1) # +2 for grid
        # Use simple separate modes for X and Y in FNO layers for simplicity, or same
        self.convs = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(3)])
        self.ws = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(3)])
        self.fc1 = nn.Conv2d(width, 64, 1)
        self.fc2 = nn.Conv2d(64, latent_ch, 1)

    def forward(self, u):
        B, C, H, W = u.shape
        gridx = torch.linspace(0, 1, W, device=u.device).view(1, 1, 1, W).expand(B, 1, H, W)
        gridy = torch.linspace(0, 1, H, device=u.device).view(1, 1, H, 1).expand(B, 1, H, W)
        x = torch.cat([u, gridx, gridy], dim=1)
        x = self.fc0(x)
        for i in range(len(self.convs)):
            x = F.gelu(self.convs[i](x) + self.ws[i](x))
        return self.fc2(F.gelu(self.fc1(x)))

class FNODecoder2D(nn.Module):
    def __init__(self, latent_ch=16, out_ch=1, width=32, modes=12):
        super().__init__()
        self.fc0 = nn.Conv2d(latent_ch, width, 1)
        self.convs = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(3)])
        self.ws = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(3)])
        self.fc1 = nn.Conv2d(width, 64, 1)
        self.fc2 = nn.Conv2d(64, out_ch, 1)

    def forward(self, z):
        x = self.fc0(z)
        for i in range(len(self.convs)):
            x = F.gelu(self.convs[i](x) + self.ws[i](x))
        return self.fc2(F.gelu(self.fc1(x)))

class LatentMeanFlowSpectralCond2D_Shared(nn.Module):
    def __init__(self, latent_ch=16, base_ch=32, cond_dim=16, modes=12):
        super().__init__()
        self.cond_mlp = nn.Sequential(nn.Linear(2, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim), nn.SiLU())
        
        # [MODIFIED] Input channels = latent + 1 (lambda) + cond_dim
        in_ch = latent_ch + 1 + cond_dim
        
        self.conv0 = nn.Conv2d(in_ch, base_ch, 1)
        self.spec1 = SpectralConv2d(base_ch, base_ch, modes, modes)
        self.w1 = nn.Conv2d(base_ch, base_ch, 1)
        self.spec2 = SpectralConv2d(base_ch, base_ch, modes, modes)
        self.w2 = nn.Conv2d(base_ch, base_ch, 1)
        self.conv_out = nn.Conv2d(base_ch, latent_ch, 1)

    def forward(self, z_mix, lam, params):
        """
        z_mix: [B, Latent, H, W] - Mixed latent state
        lam:   [B] or [B, 1, H, W] - Mixup coefficient
        params: [B, 2] - Physics params (nu, dt)
        """
        B, C, H, W = z_mix.shape
        
        # 1. Process Conditions (Physics Params)
        cond = self.cond_mlp(params).view(B, -1, 1, 1).expand(B, -1, H, W)
        
        # 2. Process Lambda (Mixup Coeff)
        if lam.dim() == 1:
            lam_map = lam.view(B, 1, 1, 1).expand(B, 1, H, W)
        else:
            lam_map = lam
            
        # 3. Concatenate: [z_mix, lambda, cond]
        x = torch.cat([z_mix, lam_map, cond], dim=1)
        
        # 4. Spectral Network
        x = self.conv0(x)
        x = F.gelu(self.spec1(x) + self.w1(x))
        x = F.gelu(self.spec2(x) + self.w2(x))
        return self.conv_out(x)

class LFO2D(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, width=32, modes=16, latent_ch=16):
        super().__init__()
        self.latent_ch = latent_ch
        
        # Components
        self.enc = FNOEncoder2D(in_ch=in_ch, latent_ch=latent_ch, width=width, modes=modes)
        # Use the NEW Shared Flow Model
        self.vf = LatentMeanFlowSpectralCond2D_Shared(latent_ch=latent_ch, base_ch=width, modes=modes, cond_dim=16)
        self.dec = FNODecoder2D(latent_ch=latent_ch, out_ch=out_ch, width=width, modes=modes)

    def forward(self, x, params):
        # Default forward (Single step prediction)
        # Equivalent to lambda=0 (starting from x)
        z = self.enc(x)
        B, _, H, W = z.shape
        
        # Dummy lambda = 0 for pure inference
        lam = torch.zeros(B, device=x.device)
        
        v = self.vf(z, lam, params)
        dt = params[:, 1].view(-1, 1, 1, 1) * 10.0
        z_next = z + v * dt
        return self.dec(z_next)
    
    # ------------------------------------------------------------------
    # [NEW] Inference: Latent Rollout (Parameter Sharing Compatible)
    # ------------------------------------------------------------------
    def inference(self, x_start, params, steps):
        predictions = []
        z = self.enc(x_start)
        predictions.append(self.dec(z)) 
        
        dt = params[:, 1].view(-1, 1, 1, 1)* 10.0
        B = z.shape[0]
        
        # During inference, we are always at "start" of the step relative to the flow, so lam=0
        lam_zeros = torch.zeros(B, device=x_start.device)
        
        for _ in range(steps):
            # Pass lam=0 to use the learned vector field at the exact state z
            v = self.vf(z, lam_zeros, params)
            z = z + v * dt 
            predictions.append(self.dec(z))
            
        return torch.stack(predictions, dim=1)
    
    # ------------------------------------------------------------------
    # [NEW] Train Step: Internal Mixup Logic
    # ------------------------------------------------------------------
    def train_step_components(self, x, x_next, params):
        """
        Internal logic now includes Mixup (Parameter Sharing) training.
        This allows the external training loop to remain simple.
        """
        # 1. Encode
        z = self.enc(x)
        z_next_target = self.enc(x_next).detach() # Target for encoder training
        
        # 2. Mixup Strategy (Parameter Sharing)
        # Sample lambda uniform [0, 1]
        B = x.shape[0]
        lam = torch.rand(B, device=x.device)
        
        # Create Mixed Latent State: z_mix = (1-λ)z + λz_next
        # Note: We use detached z_next for mixing to stabilize flow target
        z_mix = (1.0 - lam.view(-1, 1, 1, 1)) * z + lam.view(-1, 1, 1, 1) * z_next_target
        
        # 3. Predict Flow at Mixed State
        # The network must predict the flow even at this interpolated point
        v_pred_mix = self.vf(z_mix, lam, params)
        
        # 4. Standard Flow Prediction (at lam=0) for reconstruction
        # We also need the flow at z (lam=0) to compute z_next_pred for the reconstruction loss
        lam_zero = torch.zeros(B, device=x.device)
        v_pred_std = self.vf(z, lam_zero, params)
        
        dt = params[:, 1].view(-1, 1, 1, 1) * 10.0
        z_next_pred = z + v_pred_std * dt
        
        return {
            "z": z, 
            "z_next_target": z_next_target, 
            "v_pred": v_pred_mix,    # Use Mixed Flow for Velocity Loss (Robustness)
            "dt_scale": dt,
            "rec_x": self.dec(z), 
            "rec_x_next": self.dec(z_next_pred),
            "pred": self.dec(z_next_pred),
            "lam": lam # Optional: return for debug
        }

    def forward_rollout_train(self, x_start, params, k_steps):
        preds = []
        z = self.enc(x_start)
        dt = params[:, 1].view(-1, 1, 1, 1) * 10.0
        B = z.shape[0]
        lam_zeros = torch.zeros(B, device=x_start.device)
        
        for _ in range(k_steps):
            # For rollout, we use standard inference path (lam=0)
            v = self.vf(z, lam_zeros, params)
            z = z + v * dt
            preds.append(self.dec(z))
            
        return torch.stack(preds, dim=1)

# ==============================================================================
# 5. 训练与评估流程 (RESTORED & UPGRADED)
# ==============================================================================
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_sobolev_loss_2d(pred, target, dx, dy):
    loss_mse = F.mse_loss(pred, target)
    
    # 周期性边界填充，计算中心差分
    # x direction
    pred_pad_x = torch.cat([pred[:,:,:,-1:], pred, pred[:,:,:,:1]], dim=3)
    target_pad_x = torch.cat([target[:,:,:,-1:], target, target[:,:,:,:1]], dim=3)
    grad_pred_x = (pred_pad_x[:,:,:,2:] - pred_pad_x[:,:,:,:-2]) / (2*dx)
    grad_target_x = (target_pad_x[:,:,:,2:] - target_pad_x[:,:,:,:-2]) / (2*dx)
    
    # y direction
    pred_pad_y = torch.cat([pred[:,:,-1:,:], pred, pred[:,:,:1,:]], dim=2)
    target_pad_y = torch.cat([target[:,:,-1:,:], target, target[:,:,:1,:]], dim=2)
    grad_pred_y = (pred_pad_y[:,:,2:,:] - pred_pad_y[:,:,:-2,:]) / (2*dy)
    grad_target_y = (target_pad_y[:,:,2:,:] - target_pad_y[:,:,:-2,:]) / (2*dy)
    
    loss_grad = F.mse_loss(grad_pred_x, grad_target_x) + F.mse_loss(grad_pred_y, grad_target_y)
    return loss_mse + loss_grad

def physics_loss_2d(pred, prev, nu, dt, dx, dy):
    # 输入: [Batch, C, H, W]. 假设 C=1 (Vorticity) 或 C=2 (Velocity)
    # 针对 Vorticity Eq: w_t + (u.grad)w = nu * lap(w)
    # 这里为了通用性，恢复您原代码中看似针对 velocity-like vector 的实现，或者适配 Vorticity
    # 您的原代码实现：
    # u = pred[:, 0:1]; v = pred[:, 1:2]...
    # 如果是 NavierStokes_2D (Vorticity), Channels=1. 我们需要 stream function 算 u, v.
    # 但为了不破坏原逻辑，如果 C=1, 我们假设它是 w，并且仅对 w 做简单扩散守恒检查?
    # 或者如果原代码是 vector burgers，则保留原样。
    # 为了稳健，我们加一个判断。
    
    if pred.shape[1] == 1: # Scalar field (e.g. Vorticity)
        w = pred
        w_prev = prev
        w_t = (w - w_prev) / dt
        
        # Simple diffusion check: w_t ~ nu * lap(w) (忽略对流项，因缺少速度场难以计算)
        # 或者我们只惩罚时间平滑度
        pad_x = torch.cat([w[:,:,:,-1:], w, w[:,:,:,:1]], dim=3)
        w_xx = (pad_x[:,:,:,2:] - 2*pad_x[:,:,:,1:-1] + pad_x[:,:,:,:-2]) / (dx**2)
        
        pad_y = torch.cat([w[:,:,-1:,:], w, w[:,:,:1,:]], dim=2)
        w_yy = (pad_y[:,:,2:,:] - 2*pad_y[:,:,1:-1] + pad_y[:,:,:-2,:]) / (dy**2)
        
        # Residual approx (Viscous dominance)
        res = w_t - nu * (w_xx + w_yy)
        return torch.mean(res**2)
        
    elif pred.shape[1] >= 2: # Vector field (Original logic)
        u = pred[:, 0:1]; v = pred[:, 1:2]
        u_prev = prev[:, 0:1]; v_prev = prev[:, 1:2]
        
        u_t = (u - u_prev) / dt
        v_t = (v - v_prev) / dt
        
        # Grads
        pad_x_u = torch.cat([u[:,:,:,-1:], u, u[:,:,:,:1]], dim=3)
        u_x = (pad_x_u[:,:,:,2:] - pad_x_u[:,:,:,:-2]) / (2*dx)
        pad_y_u = torch.cat([u[:,:,-1:,:], u, u[:,:,:1,:]], dim=2)
        u_y = (pad_y_u[:,:,2:,:] - pad_y_u[:,:,:-2,:]) / (2*dy)
        
        pad_x_v = torch.cat([v[:,:,:,-1:], v, v[:,:,:,:1]], dim=3)
        v_x = (pad_x_v[:,:,:,2:] - pad_x_v[:,:,:,:-2]) / (2*dx)
        pad_y_v = torch.cat([v[:,:,-1:,:], v, v[:,:,:1,:]], dim=2)
        v_y = (pad_y_v[:,:,2:,:] - pad_y_v[:,:,:-2,:]) / (2*dy)
        
        # Laplacian
        def lap(f):
            px = torch.cat([f[:,:,:,-1:], f, f[:,:,:,:1]], dim=3)
            fxx = (px[:,:,:,2:] - 2*px[:,:,:,1:-1] + px[:,:,:,:-2])/(dx**2)
            py = torch.cat([f[:,:,-1:,:], f, f[:,:,:1,:]], dim=2)
            fyy = (py[:,:,2:,:] - 2*py[:,:,1:-1] + py[:,:,:-2,:])/(dy**2)
            return fxx + fyy
            
        res_u = u_t + u*u_x + v*u_y - nu*lap(u)
        res_v = v_t + u*v_x + v*v_y - nu*lap(v)
        return torch.mean(res_u**2 + res_v**2)
    return torch.tensor(0.0).to(pred.device)

def calculate_metrics_2d(pred, target, dx, dy):
    """
    计算全套物理指标，已补全 Rel_H1 (Sobolev) 计算逻辑。
    使用中心差分计算梯度，假设周期性边界 (与 Fourier 方法一致)。
    """
    # 确保输入是 float32
    pred = pred.float()
    target = target.float()

    # 1. 基础误差 (L2 / Max)
    diff = pred - target
    mse = torch.mean(diff**2)
    rmse = torch.sqrt(mse)
    mae = torch.mean(torch.abs(diff))
    
    # Max Error (L_inf)
    diff_flat = torch.abs(diff).reshape(diff.shape[0], -1)
    max_error_per_sample, _ = torch.max(diff_flat, dim=1)
    max_error = torch.mean(max_error_per_sample)
    
    # nRMSE
    target_flat = target.reshape(target.shape[0], -1)
    target_max, _ = torch.max(target_flat, dim=1)
    target_min, _ = torch.min(target_flat, dim=1)
    data_range = target_max - target_min + 1e-8
    
    rmse_per_sample = torch.sqrt(torch.mean(diff_flat**2, dim=1))
    nrmse = torch.mean(rmse_per_sample / data_range)

    # Rel L2
    l2_err = torch.norm(diff_flat, p=2, dim=1)
    l2_true = torch.norm(target_flat, p=2, dim=1)
    rel_l2 = torch.mean(l2_err / (l2_true + 1e-8))
    
    # 2. [新增] Rel H1 (Sobolev Norm)
    # H1 norm^2 = ||u||_2^2 + ||du/dx||_2^2 + ||du/dy||_2^2
    # 使用 torch.roll 实现周期性边界条件的中心差分
    
    # X方向导数
    grad_p_x = (torch.roll(pred, -1, -1) - torch.roll(pred, 1, -1)) / (2*dx)
    grad_t_x = (torch.roll(target, -1, -1) - torch.roll(target, 1, -1)) / (2*dx)
    grad_diff_x = (grad_p_x - grad_t_x).reshape(pred.shape[0], -1)
    grad_t_x_flat = grad_t_x.reshape(target.shape[0], -1)

    # Y方向导数
    grad_p_y = (torch.roll(pred, -1, -2) - torch.roll(pred, 1, -2)) / (2*dy)
    grad_t_y = (torch.roll(target, -1, -2) - torch.roll(target, 1, -2)) / (2*dy)
    grad_diff_y = (grad_p_y - grad_t_y).reshape(pred.shape[0], -1)
    grad_t_y_flat = grad_t_y.reshape(target.shape[0], -1)

    # H1 Error (Diff)
    h1_err_sq = torch.sum(diff_flat**2, dim=1) + \
                torch.sum(grad_diff_x**2, dim=1) + \
                torch.sum(grad_diff_y**2, dim=1)
    h1_err = torch.sqrt(h1_err_sq)

    # H1 True
    h1_true_sq = torch.sum(target_flat**2, dim=1) + \
                 torch.sum(grad_t_x_flat**2, dim=1) + \
                 torch.sum(grad_t_y_flat**2, dim=1)
    h1_true_val = torch.sqrt(h1_true_sq)

    rel_h1 = torch.mean(h1_err / (h1_true_val + 1e-8))
    
    return {
        "MSE": mse.item(), "RMSE": rmse.item(), "MAE": mae.item(),
        "nRMSE": nrmse.item(), "MaxError": max_error.item(),
        "Rel_L2": rel_l2.item(), "Rel_H1": rel_h1.item()
    }

def save_model_results_2d(config, model_name, hist, train_time, params_count, viz_pred_array, model):
    final_metrics = {k: hist[k][-1] for k in hist.keys() if isinstance(hist[k], list) and len(hist[k]) > 0}
    result_packet = {"hist": hist, "Time": train_time, "Params": params_count, "Final": final_metrics}
    
    # [MODIFIED] 修改保存路径：模型相关文件保存在 "checkpoints" 目录下
    save_dir = os.path.join(config["RESULT_DIR"], "checkpoints", model_name)
    os.makedirs(save_dir, exist_ok=True)
    print(f"[{model_name}] Saving results and weights to {save_dir}...")
    
    torch.save(result_packet, os.path.join(save_dir, "results.pt"))
    np.save(os.path.join(save_dir, "viz_prediction.npy"), viz_pred_array)
    torch.save(model.state_dict(), os.path.join(save_dir, "model_weights.pth"))

def evaluate(model, loader, config, normalizer):
    model.eval()
    dx = config["LX"] / config["NX"]
    
    agg_metrics = {}
    count = 0
    
    with torch.no_grad():
        for batch in loader:
            # [FIXED] 统一解包逻辑，处理 5D 序列数据 [B, T, C, H, W]
            if len(batch) == 2:
                # 格式: (x_seq, params)
                x_seq, bp = batch
            else:
                # 格式: (x_seq, y_seq, params)
                # 数据加载器中 y_seq 通常只是 x_seq 的副本或位移，这里我们直接从 x_seq 取值
                x_seq, _, bp = batch

            # 检查是否为序列数据 (5D)
            if x_seq.ndim == 5:
                # 验证策略：取 t=0 作为输入，t=1 作为目标 (One-step prediction)
                bx = x_seq[:, 0]  # [B, C, H, W]
                by = x_seq[:, 1]  # [B, C, H, W]
            else:
                # 如果数据本身不是序列（较少见），直接使用
                bx = x_seq
                by = batch[1] # 尝试从 batch 中获取 target

            # 确保物理参数维度匹配
            bx = bx.to(config["DEVICE"])
            by = by.to(config["DEVICE"])
            bp = bp.to(config["DEVICE"])
            
            # 模型前向传播
            pred = model(bx, bp)
            
            # 反归一化
            pred_phys = normalizer.decode(pred)
            by_phys = normalizer.decode(by)
            
            # 计算 Batch 指标
            batch_metrics = calculate_metrics_2d(pred_phys, by_phys, dx, config["LY"]/config["NY"])
            
            # 累加
            for k, v in batch_metrics.items():
                agg_metrics[k] = agg_metrics.get(k, 0.0) + v * bx.shape[0]
            
            count += bx.shape[0]
            
    # Average
    return {k: v/count for k, v in agg_metrics.items()}

# --- 训练函数 1: LFO (MODIFIED for Rollout Training) ---
def train_lfo_strict(model, model_name, train_loader, test_loader, config, normalizer):
    model = model.to(config["DEVICE"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["LR"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config["SCHEDULER_STEP"], gamma=config["SCHEDULER_GAMMA"])
    
    metrics_names = ["loss", "MSE", "RMSE", "MAE", "nRMSE", "MaxError", "Rel_L2", "Rel_H1"]
    history = {k: [] for k in metrics_names}
    
    dx, dy = config["LX"]/config["NX"], config["LY"]/config["NY"]
    
    pretrain_epochs = int(config["EPOCHS"] * 0.3)
    epochs = config["EPOCHS"]
    print(f"\n>>> Training {model_name} (t=0).")
    
    start_time = time.time()
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        is_pretrain = epoch < pretrain_epochs
        # 预训练阶段主要关注重构，后期开启外推训练
        w_rec = config["W_REC"] if is_pretrain else 0.4
        w_flow = 0.0 if is_pretrain else config["W_FLOW"]
        w_roll = 0.0 if is_pretrain else config["W_ROLL"] 

        from tqdm import tqdm
        pbar = tqdm(train_loader, desc=f"Ep {epoch+1}/{epochs}", leave=False)
        for bx, _, bp in pbar:
            # bx shape: [B, T, C, H, W], bp: [B, 2]
            if bx.ndim != 5:
                raise ValueError(f"Expected 5D input (B, T, C, H, W), got {bx.shape}")

            bx = bx.to(config["DEVICE"])
            bp = bp.to(config["DEVICE"])
            
            optimizer.zero_grad()
            
            # [MODIFIED] 充分利用数据的全序列策略
            # 新逻辑：
            # 1. 单步 Loss (Rec/Flow): Flatten 所有时间步 (B*(T-1)) 并行计算，不浪费任何一帧转换。
            # 2. Rollout Loss: 固定从 t=0 开始 rollout 到结尾，覆盖整个轨迹。
            
            B, T_seq, C, H, W = bx.shape
            
            # --- 1. 单步组件 Loss (并行化处理所有 Step) ---
            # Input: 所有时刻 t (除了最后一个) -> [B, T-1, C, H, W]
            # Target: 所有时刻 t+1 (除了第一个) -> [B, T-1, C, H, W]
            
            # Flatten 为 [B*(T-1), C, H, W] 以进行批量并行计算
            x_all_in = bx[:, :-1].reshape(-1, C, H, W)   # Inputs
            x_all_out = bx[:, 1:].reshape(-1, C, H, W)   # Targets
            
            # 物理参数 bp [B, 2] 也需要扩展匹配 Flatten 后的维度
            # [B, 2] -> [B, T-1, 2] -> [B*(T-1), 2]
            bp_expanded = bp.unsqueeze(1).repeat(1, T_seq-1, 1).reshape(-1, 2)
            
            # 并行计算所有单步的重构和流场 Loss
            out_single = model.train_step_components(x_all_in, x_all_out, bp_expanded)
            
            loss_rec = get_sobolev_loss_2d(out_single["rec_x"], x_all_in, dx, dy) + \
                       get_sobolev_loss_2d(out_single["rec_x_next"], x_all_out, dx, dy)
            
            v_targ = (out_single["z_next_target"] - out_single["z"]) / (out_single["dt_scale"] + 1e-6)
            loss_flow = F.mse_loss(out_single["v_pred"], v_targ)
            
            # --- 2. 全序列外推 Loss (Sequence Rollout) ---
            loss_roll_val = torch.tensor(0.0, device=bx.device)
            
            if not is_pretrain:
                # 从 t=0 开始，Rollout 到最后
                # 这样整个序列 bx[:, 1:] 都会作为 Target 参与计算
                x_start_rollout = bx[:, 0] # [B, C, H, W]
                target_seq = bx[:, 1:]     # [B, T-1, C, H, W]
                rollout_steps = T_seq - 1
                
                # 执行外推 (B 个样本同时，推演 T-1 步)
                pred_seq = model.forward_rollout_train(x_start_rollout, bp, rollout_steps)
                
                # 加权累加 Loss
                for k in range(rollout_steps):
                    # weight = gamma^(k+1)，距离越远权重衰减（或根据需求调整）
                    step_loss = get_sobolev_loss_2d(pred_seq[:, k], target_seq[:, k], dx, dy)
                    loss_roll_val += step_loss / rollout_steps

            # 总损失
            # 注意：loss_rec/flow 现在是基于 B*(T-1) 个样本的平均值，非常稳定。
            loss = w_rec*loss_rec + w_flow*loss_flow + w_roll*loss_roll_val
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
        
        scheduler.step()
        
        if (epoch + 1) % 3 == 0:
            val_res = evaluate(model, test_loader, config, normalizer)
            history["loss"].append(total_loss/len(train_loader))
            for k, v in val_res.items(): history[k].append(v)
            stage = "Pretrain" if is_pretrain else "Joint"
            print(f"Ep {epoch+1:04d} [{stage}] | Loss: {total_loss:.4e} | L2: {val_res['Rel_L2']:.4e} | H1: {val_res['Rel_H1']:.4e}")
            
    # Inference Viz & Save
    print(f"[{model_name}] Generating visualization data using Latent Inference...")
    bx, _, bp = next(iter(test_loader))
    x_start = bx[0:1, 0].to(config["DEVICE"]) 
    bp_sample = bp[0:1].to(config["DEVICE"])
    
    model.eval()
    with torch.no_grad():
        pred_tensor = model.inference(x_start, bp_sample, config["NT"]) 
        
    preds = []
    for t in range(pred_tensor.shape[1]):
        preds.append(normalizer.decode(pred_tensor[:, t]).cpu().numpy())
    
    pred_vis_array = np.concatenate(preds, axis=0) 

    train_time = time.time() - start_time
    save_model_results_2d(config, model_name, history, train_time, sum(p.numel() for p in model.parameters()), pred_vis_array, model)
    return history

# --- 训练函数 2: Baseline (省略未修改部分) ---
def train_baseline(model, model_name, train_loader, test_loader, config, normalizer):
    model = model.to(config["DEVICE"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["LR"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config["SCHEDULER_STEP"], gamma=config["SCHEDULER_GAMMA"])
    
    metrics_names = ["loss", "MSE", "RMSE", "MAE", "nRMSE", "MaxError", "Rel_L2", "Rel_H1"]
    history = {k: [] for k in metrics_names}
    dx, dy = config["LX"]/config["NX"], config["LY"]/config["NY"]
    
    start_time = time.time()
    print(f"\n>>> Training {model_name}...")
    
    for epoch in range(config["EPOCHS"]):
        model.train()
        total_loss = 0
        from tqdm import tqdm
        pbar = tqdm(train_loader, desc=f"Ep {epoch+1}/{config['EPOCHS']}", leave=False)
        for bx, _, bp in train_loader:
            bx = bx.to(config["DEVICE"])
            bp = bp.to(config["DEVICE"])
            
            # Baseline 通常是 Autoregressive (Iterative) 或者 One-step mapping
            # 这里我们训练 One-step mapping: u_t -> u_{t+1}
            # 将序列数据 Flatten: [B, T, ...] -> [B*(T-1), ...]
            B, T, C, H, W = bx.shape
            inp = bx[:, :-1].reshape(-1, C, H, W)
            tar = bx[:, 1:].reshape(-1, C, H, W)
            p_flat = bp.unsqueeze(1).repeat(1, T-1, 1).reshape(-1, 2)
            
            optimizer.zero_grad()
            pred = model(inp, p_flat)
            loss = F.mse_loss(pred, tar)
            
            if "PINO" in model_name:
                pred_phys = normalizer.decode(pred)
                inp_phys = normalizer.decode(inp)
                nu = p_flat[:, 0].view(-1, 1, 1, 1)
                dt = p_flat[:, 1].view(-1, 1, 1, 1)
                p_loss = physics_loss_2d(pred_phys, inp_phys, nu, dt, dx, dy) # 需要定义 physics_loss_2d
                loss += 0.5 * p_loss 
                
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
        scheduler.step()

        if (epoch + 1) % 3 == 0:
            val_res = evaluate(model, test_loader, config, normalizer)
            history["loss"].append(total_loss/len(train_loader))
            for k, v in val_res.items(): history[k].append(v)
            print(f"Ep {epoch+1:04d} | Loss: {total_loss:.4e} | L2: {val_res['Rel_L2']:.4e} | H1: {val_res['Rel_H1']:.4e}")
            
   # Inference Viz & Save
    print(f"[{model_name}] Generating visualization data...")
    bx, _, bp = next(iter(test_loader))
    # 取第一个样本，第一个时刻
    curr = bx[0:1, 0].to(config["DEVICE"]) # [1, C, H, W]
    bp_sample = bp[0:1].to(config["DEVICE"])
    
    model.eval()
    preds = [normalizer.decode(curr).cpu().numpy()]
    
    with torch.no_grad():
        for _ in range(config["NT"]): 
            curr = model(curr, bp_sample)
            preds.append(normalizer.decode(curr).cpu().numpy())
    pred_vis_array = np.concatenate(preds, axis=0)

    train_time = time.time() - start_time
    save_model_results_2d(config, model_name, history, train_time, sum(p.numel() for p in model.parameters()), pred_vis_array, model)
    return history

# ==============================================================================
# 6. 分析与可视化功能
# ==============================================================================
def plot_error_evolution_2d(u_true_vis, loaded_preds, config):
    """
    绘制误差随时间变化的曲线 (Rel L2 over time)。
    """
    output_dir = os.path.join(config["RESULT_DIR"], "figures", "curve_line")
    os.makedirs(output_dir, exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    
    for name, u_pred in loaded_preds.items():
        L = min(len(u_true_vis), len(u_pred))
        err_t = []
        for t in range(L):
            # 2D Norm: sum over dimensions (1, 2, 3) -> [C, H, W]
            diff = np.linalg.norm(u_pred[t] - u_true_vis[t])
            norm = np.linalg.norm(u_true_vis[t]) + 1e-8
            err_t.append(diff / norm)
            
        plt.plot(range(L), err_t, label=name, linewidth=2)

    plt.title("Error Accumulation over Time (Rollout Stability)")
    plt.xlabel("Time Step (t)")
    plt.ylabel("Relative L2 Error")
    plt.yscale('log')
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "error_evolution_log.png"), dpi=300)
    plt.close()

def plot_heatmap_2d(u_field, title, output_dir, filename, config, vmin=None, vmax=None):
    """
    保存单帧或累计误差的热力图 (2D Spatial)。
    [修改] 增加自动降维逻辑，防止 shape=(21, 1, 64, 64) 或 (1, 64, 64) 报错
    """
    output_dir = os.path.join(config["RESULT_DIR"], "figures", output_dir)
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.join(output_dir, filename)
    
    plt.figure(figsize=(6, 5))
    
    # --- [关键修改] 安全降维 ---
    # 只要维度大于2，就一直取第0个分量，直到变成 [H, W] 的二维矩阵
    temp_field = u_field
    while temp_field.ndim > 2:
        temp_field = temp_field[0]
    # -------------------------
    
    sns.heatmap(temp_field, cmap="jet", cbar=True, vmin=vmin, vmax=vmax)
    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

def save_model_results_2d(config, model_name, hist, train_time, params_count, viz_pred_array, model):
    """
    保存模型训练结果，结构对齐 1D Benchmark。
    """
    final_metrics = {k: hist[k][-1] for k in hist.keys() if isinstance(hist[k], list) and len(hist[k]) > 0}
    
    result_packet = {
        "hist": hist, 
        "Time": train_time, 
        "Params": params_count, 
        "Final": final_metrics
    }
    
    # 路径结构: results/checkpoints/{model_name}/
    save_dir = os.path.join(config["RESULT_DIR"], "checkpoints", model_name)
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"[{model_name}] Saving detailed results and model weights to {save_dir}...")
    
    # 1. 保存统计数据
    torch.save(result_packet, os.path.join(save_dir, "results.pt"))
    # 2. 保存可视化预测数据
    np.save(os.path.join(save_dir, "viz_prediction.npy"), viz_pred_array)
    # 3. 保存模型权重
    torch.save(model.state_dict(), os.path.join(save_dir, "model_weights.pth"))

def visualize_model_predictions_from_data_2d(preds_dict, u_true_vis, config):
    """
    [Original] 只展示最后一帧的对比
    """
    print("Generating Final Frame Comparison...")
    rows = len(preds_dict)
    plt.figure(figsize=(15, 3*rows))
    
    u_true_final = u_true_vis[-1, 0] # [H, W]
    
    for idx, (name, pred_traj) in enumerate(preds_dict.items()):
        u_pred_final = pred_traj[-1, 0]
        err = np.abs(u_true_final - u_pred_final)
        
        plt.subplot(rows, 3, idx*3 + 1)
        if idx == 0: plt.title("Ground Truth (Final)")
        plt.imshow(u_true_final, cmap="jet", origin="lower"); plt.ylabel(name, fontsize=12, fontweight='bold')
        plt.subplot(rows, 3, idx*3 + 2)
        if idx == 0: plt.title("Prediction (Final)")
        plt.imshow(u_pred_final, cmap="jet", origin="lower")
        plt.subplot(rows, 3, idx*3 + 3)
        if idx == 0: plt.title("Abs Error")
        plt.imshow(err, cmap="magma", origin="lower"); plt.colorbar()
        
    plt.tight_layout()
    # [MODIFIED] 保存到 figures/snapshots
    path = os.path.join(config["RESULT_DIR"], "figures", "snapshots")
    os.makedirs(path , exist_ok = True )
    plt.savefig(os.path.join(path,"snapshots_model_comparison_final.png"), dpi=300); plt.close()

def plot_snapshots_grid_2d(u_true, preds_dict, times_to_plot, config, vmin=None, vmax=None, err_vmax=None):
    """
    绘制多模型对比快照网格 (GT, Preds, Error)。
    Rows: Ground Truth, Model 1 Pred, Model 1 Err, Model 2 Pred, Model 2 Err...
    Cols: Time steps
    """
    output_dir = os.path.join(config["RESULT_DIR"], "figures", "snapshots")
    os.makedirs(output_dir, exist_ok=True)
    
    model_names = list(preds_dict.keys())
    n_models = len(model_names)
    n_rows = 1 + n_models * 2 # GT + (Pred + Err) for each model
    n_cols = len(times_to_plot)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3*n_cols, 2.5*n_rows), constrained_layout=True)
    if n_cols == 1: axes = axes[:, None]
    
    # 1. Plot Ground Truth (Row 0)
    for j, t_idx in enumerate(times_to_plot):
        ax = axes[0, j]
        if t_idx < len(u_true):
            # [修改点] GT 使用全局 vmin/vmax
            im = ax.imshow(u_true[t_idx, 0], cmap="jet", origin="lower", vmin=vmin, vmax=vmax)
            if j == 0: ax.set_ylabel("Ground Truth", fontsize=10, fontweight='bold')
            ax.set_title(f"t = {t_idx}", fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])

    # 2. Plot Models
    for i, name in enumerate(model_names):
        pred_traj = preds_dict[name]
        row_base = 1 + i * 2
        
        # Row: Prediction
        for j, t_idx in enumerate(times_to_plot):
            ax = axes[row_base, j]
            if t_idx < len(pred_traj):
                # [修改点] 预测图 使用全局 vmin/vmax
                ax.imshow(pred_traj[t_idx, 0], cmap="jet", origin="lower", vmin=vmin, vmax=vmax)
                if j == 0: ax.set_ylabel(f"{name}\nPrediction", fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])
        
        # Row: Error
        for j, t_idx in enumerate(times_to_plot):
            ax = axes[row_base+1, j]
            if t_idx < len(pred_traj):
                diff = np.abs(u_true[t_idx, 0] - pred_traj[t_idx, 0])
                # [修改点] 误差图 使用全局误差最大值 err_vmax
                ax.imshow(diff, cmap="magma", origin="lower", vmin=0, vmax=err_vmax)
                if j == 0: ax.set_ylabel(f"{name}\nError", fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])

    plt.savefig(os.path.join(output_dir, "snapshots_comparison_grid.png"), dpi=300)
    plt.close()

def ensure_eval_data_exists_2d(model, model_name, config, normalizer):
    save_dir = os.path.join(config["RESULT_DIR"], "checkpoints", model_name)
    preds_path = os.path.join(save_dir, "all_preds.npy")
    targets_path = os.path.join(save_dir, "all_targets.npy")
    
    # 1. 检查是否已存在
    # if os.path.exists(preds_path) and os.path.exists(targets_path):
    #     return

    print(f"[{model_name}] Missing full evaluation data. Generating now (Post-Hoc Inference)...")
    os.makedirs(save_dir, exist_ok=True)
    
    # 2. 加载权重
    weights_path = os.path.join(save_dir, "model_weights.pth")
    if not os.path.exists(weights_path):
        print(f"!!! Warning: Weights not found for {model_name} at {weights_path}. Skipping.")
        return

    # 加载模型状态
    state_dict = torch.load(weights_path, map_location=config["DEVICE"])
    model.load_state_dict(state_dict)
    model.to(config["DEVICE"])
    model.eval()
    
    # 3. 获取数据 (100个样本)
    # u_true: [100, T, C, H, W] (Physical), u_norm: [100, T, C, H, W] (Normalized Input)
    u_true, u_norm, params = get_full_test_data_for_eval(config, normalizer, num_samples=100)
    
    all_preds = []
    
    # 批处理推理以防显存溢出
    batch_size = 10 
    num_samples = u_norm.shape[0]
    num_batches = (num_samples + batch_size - 1) // batch_size
    
    with torch.no_grad():
        for i in range(num_batches):
            idx_start = i * batch_size
            idx_end = min((i + 1) * batch_size, num_samples)
            
            # 准备 Batch
            # Input t=0 state: [B, C, H, W]
            curr_norm = u_norm[idx_start:idx_end, 0] 
            batch_params = params[idx_start:idx_end]
            
            # === 分支 A: LFO (Latent Inference) ===
            if "LFO" in model_name:
                # LFO.inference 返回 [B, T, C, H, W] (T steps from t=0)
                steps = config["NT"]
                pred_batch_norm = model.inference(curr_norm, batch_params, steps)
                
            # === 分支 B: Baselines (Autoregressive) ===
            else:
                # 初始化轨迹列表 (包含 t=0)
                batch_traj = [curr_norm] 
                curr = curr_norm
                
                # 自回归循环 t=1 to NT
                for t in range(config["NT"]):
                    pred_next = model(curr, batch_params)
                    batch_traj.append(pred_next)
                    curr = pred_next
                
                # Stack time dimension -> [B, T+1, C, H, W]
                pred_batch_norm = torch.stack(batch_traj, dim=1)

            # 统一解码回物理空间
            pred_batch_phys = normalizer.decode(pred_batch_norm)
            all_preds.append(pred_batch_phys.cpu().numpy())
            
    # 4. 合并保存
    all_preds = np.concatenate(all_preds, axis=0) # [100, T+1, C, H, W]
    u_true_np = u_true.cpu().numpy()
    
    # 确保长度对齐 (以防模型预测长度与 GT 不一致)
    min_t = min(all_preds.shape[1], u_true_np.shape[1])
    all_preds = all_preds[:, :min_t]
    u_true_np = u_true_np[:, :min_t]

    np.save(preds_path, all_preds)
    np.save(targets_path, u_true_np)
    print(f"[{model_name}] Generated & Saved: preds shape {all_preds.shape}")

def load_experiments_2d(config):
    loaded_results = {}
    loaded_preds_vis = {} # 仅用于画图的单样本 (兼容旧逻辑)
    loaded_preds_full = {} # [NEW] 用于统计的 100 样本
    loaded_targets_full = {} # [NEW]

    checkpoints_dir = os.path.join(config["RESULT_DIR"], "checkpoints")
    print(f"\n>>> Scanning for Saved Results in {checkpoints_dir}...")
    
    if not os.path.exists(checkpoints_dir): return {}, {}, {}, {}

    for entry in os.scandir(checkpoints_dir):
        if entry.is_dir():
            model_name = entry.name
            res_path = os.path.join(entry.path, "results.pt")
            
            # 加载结果字典
            if os.path.exists(res_path):
                try:
                    loaded_results[model_name] = torch.load(res_path, map_location="cpu")
                except: pass

            # 加载单样本可视化 (兼容旧逻辑)
            vis_path = os.path.join(entry.path, "viz_prediction.npy")
            if os.path.exists(vis_path):
                loaded_preds_vis[model_name] = np.load(vis_path)
            
            # [NEW] 加载全量评估数据
            full_pred_path = os.path.join(entry.path, "all_preds.npy")
            full_tgt_path = os.path.join(entry.path, "all_targets.npy")
            
            if os.path.exists(full_pred_path) and os.path.exists(full_tgt_path):
                loaded_preds_full[model_name] = np.load(full_pred_path)
                loaded_targets_full[model_name] = np.load(full_tgt_path)
                print(f"Found: {model_name} | Full Eval Data: YES")
            else:
                print(f"Found: {model_name} | Full Eval Data: NO (Will use single sample viz)")

    return loaded_results, loaded_preds_vis, loaded_preds_full, loaded_targets_full

def calculate_rollout_metrics_over_time_2d(u_true, u_pred, dx, dy):
    """
    [NEW] 计算 2D Rollout 过程每一帧的 MSE, Rel L2, Rel H1
    """
    T = min(len(u_true), len(u_pred))
    mse_list = []
    l2_list = []
    h1_list = []
    
    for t in range(T):
        p = u_pred[t]   # [C, H, W]
        gt = u_true[t]  # [C, H, W]
        diff = p - gt
        
        # 1. MSE
        mse = np.mean(diff**2)
        mse_list.append(mse)
        
        # 2. Rel L2
        l2_err = np.linalg.norm(diff)
        l2_gt = np.linalg.norm(gt) + 1e-8
        l2_list.append(l2_err / l2_gt)
        
        # 3. Rel H1 (2D Sobolov)
        # 使用 np.roll 计算中心差分梯度 (假设周期性边界)
        # Axis: -1 is x (W), -2 is y (H)
        
        # X 方向梯度
        grad_p_x = (np.roll(p, -1, axis=-1) - np.roll(p, 1, axis=-1)) / (2*dx)
        grad_gt_x = (np.roll(gt, -1, axis=-1) - np.roll(gt, 1, axis=-1)) / (2*dx)
        grad_diff_x = grad_p_x - grad_gt_x
        
        # Y 方向梯度
        grad_p_y = (np.roll(p, -1, axis=-2) - np.roll(p, 1, axis=-2)) / (2*dy)
        grad_gt_y = (np.roll(gt, -1, axis=-2) - np.roll(gt, 1, axis=-2)) / (2*dy)
        grad_diff_y = grad_p_y - grad_gt_y
        
        # H1 Norm Calculation
        err_h1_sq = np.sum(diff**2) + np.sum(grad_diff_x**2) + np.sum(grad_diff_y**2)
        gt_h1_sq = np.sum(gt**2) + np.sum(grad_gt_x**2) + np.sum(grad_gt_y**2) + 1e-8
        
        h1_list.append(np.sqrt(err_h1_sq / gt_h1_sq))
        
    return np.array(mse_list), np.array(l2_list), np.array(h1_list)

def plot_rollout_metrics_curves(metrics_dict, dt, output_dir):
    """
    [NEW] 绘制 MSE, Rel L2, Rel H1 随时间变化的曲线 (通用)
    """
    os.makedirs(output_dir, exist_ok=True)
    metric_names = ['MSE', 'Rel_L2', 'Rel_H1']
    
    for metric in metric_names:
        plt.figure(figsize=(10, 6))
        for name, data in metrics_dict.items():
            vals = data[metric]
            time_axis = np.arange(len(vals)) * dt
            plt.plot(time_axis, vals, label=name, linewidth=2)
        
        plt.title(f"{metric} Evolution over Time (Rollout)")
        plt.xlabel("Time (t)")
        plt.ylabel(metric)
        plt.yscale('log')
        plt.grid(True, which="both", ls="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"rollout_curve_{metric}.png"), dpi=300)
        plt.close()

def run_analysis_2d(loaded_results, loaded_preds_vis, loaded_preds_full, loaded_targets_full, u_true_vis, config):
    """
    Enhanced Analysis Pipeline for NS 2D
    保留所有可视化功能，并使用 Full Data 增强统计结果。
    """
    if not loaded_results: return
    print(">>> Generating Analysis Reports (Reviewer Enhanced)...")
    
    dx = config["LX"] / config["NX"]
    dy = config["LY"] / config["NY"]
    dt_vis = 1.0 # 默认时间步长
    
    # NS Vorticity 范围
    global_u_min, global_u_max = -2.0, 2.0
    global_err_max = 0.5 

    # ==========================================================================
    # Part 1: 可视化数据清洗 (用于 Heatmaps 和 Snapshots)
    # ==========================================================================
    # 目标：u_true_vis 应为 [T, C, H, W] (单样本)
    if u_true_vis.ndim == 5:
        u_true_vis = u_true_vis[0]
    
    preds_vis_clean = {}
    for name, pred in loaded_preds_vis.items():
        if pred.ndim == 5: 
            preds_vis_clean[name] = pred[0]
        else: 
            preds_vis_clean[name] = pred
        # 截断对齐
        min_len = min(len(u_true_vis), len(preds_vis_clean[name]))
        preds_vis_clean[name] = preds_vis_clean[name][:min_len]

    # ==========================================================================
    # Part 2: 绘图 - Heatmaps (完全保留)
    # ==========================================================================
    T_total = len(u_true_vis)
    times_to_plot = [0, T_total//4, T_total//2, 3*T_total//4, T_total-1]
    
    # 1. Ground Truth Heatmaps
    for t in times_to_plot:
        plot_heatmap_2d(u_true_vis[t, 0], f"Ground Truth (t={t})", 
                       "heatmaps_gt", f"gt_t{t}.png", config, 
                       vmin=global_u_min, vmax=global_u_max)

    # 2. Pred & Error Heatmaps
    for name, u_pred in preds_vis_clean.items():
        for t in times_to_plot:
            if t >= len(u_pred): continue
            # Pred
            plot_heatmap_2d(u_pred[t, 0], f"{name} Pred (t={t})", 
                           "heatmap_pred", f"pred_{name}_t{t}.png", config, 
                           vmin=global_u_min, vmax=global_u_max)
            # Error
            err_field = np.abs(u_true_vis[t, 0] - u_pred[t, 0])
            plot_heatmap_2d(err_field, f"{name} Error (t={t})", 
                           "heatmap_error", f"error_{name}_t{t}.png", config, 
                           vmin=0, vmax=global_err_max)

    # ==========================================================================
    # Part 3: 绘图 - Snapshots Grid (完全保留)
    # ==========================================================================
    plot_snapshots_grid_2d(u_true_vis, preds_vis_clean, times_to_plot, config, 
                          vmin=global_u_min, vmax=global_u_max, err_vmax=global_err_max)
    
    # ==========================================================================
    # Part 4: 绘图 - Training Curves (完全保留)
    # ==========================================================================
    curve_path = os.path.join(config["RESULT_DIR"], "figures", "curve_line_train")
    os.makedirs(curve_path, exist_ok=True)
    keys_to_plot = ["Rel_L2", "Rel_H1", "loss"]
    for key in keys_to_plot:
        plt.figure(figsize=(8, 5))
        has_data = False
        for name, res in loaded_results.items():
            hist = res.get("hist", {})
            if key in hist and len(hist[key]) > 0:
                plt.plot(hist[key], label=name, linewidth=2)
                has_data = True
        if has_data:
            plt.yscale('log'); plt.title(f"Training {key}"); plt.grid(True, alpha=0.3); plt.legend()
            plt.savefig(os.path.join(curve_path, f"curve_{key}.png"), dpi=300)
        plt.close()

    # ==========================================================================
    # Part 5: 统计分析 (增强版：优先使用 Full Data)
    # ==========================================================================
    print(">>> Calculating Metrics (N=100 if available)...")
    
    all_models_rollout_metrics = {}
    table_rows = []
    
    # 确定时间长度
    if len(loaded_targets_full) > 0:
        first_key = list(loaded_targets_full.keys())[0]
        T_seq = loaded_targets_full[first_key].shape[1]
    else:
        T_seq = T_total

    # Checkpoints
    steps = T_seq - 1
    checkpoint_indices = [int(steps * r) for r in [0.2, 0.4, 0.6, 0.8, 1.0]]
    checkpoint_indices = [i for i in checkpoint_indices if i < T_seq]
    
    final_agg_metrics = {}

    for name, res in loaded_results.items():
        # 选择数据源：Full > Single Vis
        if name in loaded_preds_full and name in loaded_targets_full:
            preds = loaded_preds_full[name]   # [N, T, C, H, W]
            targets = loaded_targets_full[name]
        elif name in preds_vis_clean:
            preds = preds_vis_clean[name][None, ...] # 升维到 [1, T, C, H, W]
            targets = u_true_vis[None, ...]
            print(f"[{name}] WARNING: Using single sample for statistics!")
        else:
            continue
            
        # 对齐时间
        L = min(preds.shape[1], targets.shape[1])
        preds = preds[:, :L]; targets = targets[:, :L]
        
        # --- Core Metrics Calculation ---
        diff = preds - targets
        
        # 1. MSE (Mean over N, C, H, W) -> [T]
        mse_seq = np.mean(diff**2, axis=(0, 2, 3, 4))
        
        # 2. Rel L2 (Mean over N)
        # [Fix] 手动计算 Norm，避开 numpy axis tuple 限制
        l2_diff = np.sqrt(np.sum(diff**2, axis=(2, 3, 4))) # [N, T]
        l2_true = np.sqrt(np.sum(targets**2, axis=(2, 3, 4))) + 1e-8
        rel_l2_seq = np.mean(l2_diff / l2_true, axis=0) # [T]
        
        # 3. Rel H1 (Gradients)
        # d/dx (axis=-1), d/dy (axis=-2)
        dx_p = (np.roll(preds, -1, axis=-1) - np.roll(preds, 1, axis=-1)) / (2*dx)
        dx_t = (np.roll(targets, -1, axis=-1) - np.roll(targets, 1, axis=-1)) / (2*dx)
        diff_dx = dx_p - dx_t
        
        dy_p = (np.roll(preds, -1, axis=-2) - np.roll(preds, 1, axis=-2)) / (2*dy)
        dy_t = (np.roll(targets, -1, axis=-2) - np.roll(targets, 1, axis=-2)) / (2*dy)
        diff_dy = dy_p - dy_t
        
        err_h1_sq = np.sum(diff**2, axis=(2,3,4)) + np.sum(diff_dx**2, axis=(2,3,4)) + np.sum(diff_dy**2, axis=(2,3,4))
        tru_h1_sq = np.sum(targets**2, axis=(2,3,4)) + np.sum(dx_t**2, axis=(2,3,4)) + np.sum(dy_t**2, axis=(2,3,4)) + 1e-8
        rel_h1_seq = np.mean(np.sqrt(err_h1_sq / tru_h1_sq), axis=0)

        # 存储用于画图
        all_models_rollout_metrics[name] = {"MSE": mse_seq, "Rel_L2": rel_l2_seq, "Rel_H1": rel_h1_seq}
        
        # 提取 Checkpoints
        for idx in checkpoint_indices:
            if idx >= len(mse_seq): continue
            table_rows.append({
                "Model": name, "Checkpoint": f"{idx/steps:.1f}T", "Step": idx,
                "MSE": mse_seq[idx], "Rel_L2": rel_l2_seq[idx], "Rel_H1": rel_h1_seq[idx]
            })

        # 聚合指标
        final_agg_metrics[name] = {
            "fRMSE": np.sqrt(mse_seq[-1]),
            "Rel_L2_Avg": np.mean(rel_l2_seq),
            "Rel_H1_Avg": np.mean(rel_h1_seq),
            "WLR": np.max(rel_l2_seq),
            "Time (s)": res.get("Time", 0), "Params": res.get("Params", 0)
        }

    # ==========================================================================
    # Part 6: 保存所有图表和表格 (保留 & 新增)
    # ==========================================================================
    
    # 1. Rollout Curves (误差随时间变化曲线)
    curve_output_dir = os.path.join(config["RESULT_DIR"], "figures", "rollout_curves")
    plot_rollout_metrics_curves(all_models_rollout_metrics, dt_vis, curve_output_dir)
    
    # 2. Checkpoint Table CSV
    if table_rows:
        df_rollout = pd.DataFrame(table_rows)
        cols = ["Model", "Checkpoint", "Step", "MSE", "Rel_L2", "Rel_H1"]
        df_rollout = df_rollout[cols] # Reorder
        df_rollout.to_csv(os.path.join(config["RESULT_DIR"], "rollout_checkpoint_table.csv"), index=False)

    # 3. Final Detailed CSV
    df_final = pd.DataFrame(final_agg_metrics).T
    # 调整列顺序
    desired = ["fRMSE", "WLR", "Rel_L2_Avg", "Rel_H1_Avg", "Time (s)", "Params"]
    existing = [c for c in desired if c in df_final.columns]
    df_final = df_final[existing]
    df_final.to_csv(os.path.join(config["RESULT_DIR"], "final_detailed_results.csv"))
    print("\n>>> Final Aggregated Results:\n", df_final)
    
    # 4. Bar Charts (柱状图) - 完全保留
    bar_path = os.path.join(config["RESULT_DIR"], "figures", "bar_charts")
    os.makedirs(bar_path, exist_ok=True)
    for metric_name in df_final.columns:
        plt.figure(figsize=(8, 5))
        names = df_final.index.tolist()
        values = df_final[metric_name].values
        
        # 颜色策略
        palette = sns.color_palette("viridis", len(names))
        if metric_name in ["fRMSE", "WLR", "Rel_L2_Avg", "Rel_H1_Avg"]:
            palette = sns.color_palette("magma", len(names))
            
        bars = plt.bar(names, values, color=palette)
        plt.title(f"Comparison: {metric_name}")
        plt.xticks(rotation=45); plt.grid(axis='y', linestyle='--', alpha=0.5)
        
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, yval, f"{yval:.2e}", 
                     va='bottom', ha='center', fontsize=9)
            
        plt.tight_layout()
        plt.savefig(os.path.join(bar_path, f"bar_{metric_name}.png"), dpi=300)
        plt.close()

# ==============================================================================
# 7. 主流程
# ==============================================================================
def train(trained = True):
    result = get_data_2d_diverse(CONFIG)
    if len(result) == 3: train_data, test_data, normalizer = result
    else: train_data, test_data = result; normalizer = None

    print("Moving data to GPU memory...")
    dev = CONFIG["DEVICE"]
    train_data = (train_data[0].to(dev), train_data[1].to(dev), train_data[2].to(dev))
    test_data = (test_data[0].to(dev), test_data[1].to(dev), test_data[2].to(dev))
    if normalizer: normalizer.cuda()
    
    train_dl = DataLoader(TensorDataset(*train_data), batch_size=CONFIG["BATCH_SIZE"], shuffle=True)
    test_dl = DataLoader(TensorDataset(*test_data), batch_size=CONFIG["BATCH_SIZE"], shuffle=False)
    
    # GT Viz Setup
    gt_path = os.path.join(CONFIG["RESULT_DIR"], "ground_truth_vis.npy")
    if os.path.exists(gt_path):
        u_true_vis = np.load(gt_path)
    else:
        print("Creating GT for viz...")
        preds = [normalizer.decode(test_data[0][0:1]).cpu().numpy()] 
        for i in range(CONFIG["NT"]):
            preds.append(normalizer.decode(test_data[1][i:i+1]).cpu().numpy())
        u_true_vis = np.concatenate(preds, axis=0) # [NT+1, C, H, W]
        np.save(gt_path, u_true_vis)

    in_ch = u_true_vis.shape[1]
    models = {
        "FNO": FNO2D(in_ch=1, out_ch=1, modes=4, width=380),            
        "DeepONet": DeepONet2D(CONFIG["NX"] , CONFIG["NY"] , width=1100 , in_ch=1, out_ch=1), 
        "UNO": UNO2D(in_ch=1, out_ch=1, width=200, modes=4),           
        "PINO": PINO2D(in_ch=1, out_ch=1, modes=12, width=128),        
        "WNO": WNO2D(in_ch=1, out_ch=1, width=1024),    
        "LFO": LFO2D(in_ch=1, out_ch=1, width=68, modes=8, latent_ch=24),
        "Mamba": MambaNO2D(in_ch=1, out_ch=1, d_model=860, d_state=256, n_layers=1, H=CONFIG["NY"], W=CONFIG["NX"]),
    }
    for name , model in models.items():
        print(f"name:{name} : {count_parameters(model)} params")
    
    if trained :
        for name, model in models.items():
            if "LFO" in name: train_lfo_strict(model, name, train_dl, test_dl, CONFIG, normalizer)
            else: train_baseline(model, name, train_dl, test_dl, CONFIG, normalizer)
    else:
        # [MODIFIED] 评估模式：自动补全缺失数据
        print("\n>>> Evaluation Mode: Checking for missing test data (N=100)...")
        for name, model in models.items():
            ckpt_path = os.path.join(CONFIG["RESULT_DIR"], "checkpoints", name)
            # 仅当 Checkpoint 存在时才进行补全
            if os.path.exists(ckpt_path):
                ensure_eval_data_exists_2d(model, name, CONFIG, normalizer)
            else:
                print(f"Skipping {name} (No checkpoint found)")

    # 2. 准备分析
    gt_path = os.path.join(CONFIG["RESULT_DIR"], "ground_truth_vis.npy")
    if not os.path.exists(gt_path):
        u_test_phys, _, _ = get_full_test_data_for_eval(CONFIG, normalizer, num_samples=1)
        np.save(gt_path, u_test_phys.cpu().numpy()) # [1, T, C, H, W]
    
    u_true_vis = np.load(gt_path)

    # 3. 加载全量数据并分析
    loaded_results, loaded_preds_vis, loaded_preds_full, loaded_targets_full = load_experiments_2d(CONFIG)
    run_analysis_2d(loaded_results, loaded_preds_vis, loaded_preds_full, loaded_targets_full, u_true_vis, CONFIG)
    
    print(f"\nAll results saved to {CONFIG['RESULT_DIR']}")

def re_evaluate_only(config):
    """
    不训练，仅加载旧权重，用新的 Inference 策略 (Re-encoding) 重新生成数据和图表。
    (已修复 DataLoader 维度匹配 Bug)
    """
    print(f"\n>>> RE-EVALUATION MODE: {config['EXPERIMENT_ID']}")
    
    # 1. 准备数据
    # get_data_2d_diverse 返回: (train_data, test_data, normalizer)
    result = get_data_2d_diverse(config)
    if len(result) == 3: 
        _, test_data, normalizer = result
    else: 
        _, test_data = result; normalizer = None
    
    # [FIXED] 明确地将 Tensors 移动到 Device，不要在构造函数里用 * 号乱解包
    # test_data 是一个 tuple: (x, y, p)
    test_x = test_data[0].to(config["DEVICE"])
    test_y = test_data[1].to(config["DEVICE"])
    test_p = test_data[2].to(config["DEVICE"])
    
    # 构造 Dataset 和 DataLoader
    # 确保传入的是 3 个完整的 Tensor，维度 0 (样本数) 必须一致
    test_ds = TensorDataset(test_x, test_y, test_p)
    test_dl = DataLoader(test_ds, batch_size=config["BATCH_SIZE"], shuffle=False)

    # 实例化模型
    # 注意：这里的参数必须和你训练时完全一致
    model = LFO2D(in_ch=1, out_ch=1, width=68, modes=8, latent_ch=24).to(config["DEVICE"])
    model_name = "LFO"
    
    # 2. 加载权重
    save_dir = os.path.join(config["RESULT_DIR"], "checkpoints", model_name)
    weights_path = os.path.join(save_dir, "model_weights.pth")
    
    if not os.path.exists(weights_path):
        print(f"!!! Error: No weights found at {weights_path}. You must train first.")
        return

    print(f"Loading weights from {weights_path}...")
    model.load_state_dict(torch.load(weights_path, map_location=config["DEVICE"]))
    model.eval()
    
    # 3. 用新策略重新推理 (refresh_interval=10)
    print(f"Regenerating predictions with refresh_interval=10...")
    
    # 取一个 Batch 做可视化 (通常 Batch 0 包含可视化所需的样本)
    bx, _, bp = next(iter(test_dl))
    
    # 取第一个样本进行长时程推理
    x_start = bx[0:1, 0] # [1, C, H, W]
    bp_sample = bp[0:1]  # [1, 2]
    
    with torch.no_grad():
        # [修改] 关键的一步：开启 Re-encoding
        # 这里的 NT 需要与 config 保持一致
        pred_tensor = model.inference(x_start, bp_sample, config["NT"])
        
    preds = []
    # 解码回 numpy
    for t in range(pred_tensor.shape[1]):
        preds.append(normalizer.decode(pred_tensor[:, t]).cpu().numpy())
    
    # [T, C, H, W]
    pred_vis_array = np.concatenate(preds, axis=0) 
    
    # 4. 覆盖旧的记录文件
    print("Overwriting old result files...")
    np.save(os.path.join(save_dir, "viz_prediction.npy"), pred_vis_array)
    
    # 更新 results.pt (可选，为了防止时间戳混乱)
    res_path = os.path.join(save_dir, "results.pt")
    if os.path.exists(res_path):
        # 只是为了 touch 一下文件，或者你可以选择不更新它，这不影响 CSV 生成
        pass 

    print("Data Updated. Running Analysis...")
    
    # 5. 重新运行分析绘图
    # 加载 GT
    gt_path = os.path.join(config["RESULT_DIR"], "ground_truth_vis.npy")
    if not os.path.exists(gt_path):
        print("Warning: GT file not found, creating from test data...")
        # 紧急生成 GT (如果之前没存的话)
        gt_preds = []
        # test_x 本身包含序列 [B, T, C, H, W]
        # 但我们这里简单处理，假设 test_x 的结构符合预期
        # 这里为了稳健，我们直接跳过 GT 生成，假设之前的代码已经生成了
        pass
    else:
        u_true_vis = np.load(gt_path)
    
    # 重新加载（此时会读到刚覆盖的新 npy）
    loaded_results, loaded_preds = load_experiments_2d(config)
    
    # 确保维度正确 (Squeeze掉多余维度)
    for k, v in loaded_preds.items():
        if v.ndim == 5 and v.shape[0] == 1: # [1, T, C, H, W] -> [T, C, H, W]
            loaded_preds[k] = v[0]
            
    run_analysis_2d(loaded_results, loaded_preds, u_true_vis, config)

# ==============================================================================
# 8. 消融实验：Rollout Training for Baselines
# ==============================================================================
def train_baseline_roll(model, model_name, train_loader, test_loader, config, normalizer):
    """
    针对 Baseline 模型的两阶段训练：
    1. Pretrain (前30%): 强制 Teacher Forcing (One-step)，使用 Flatten 并行加速。
    2. Rollout (后70%): 自回归 Rollout Training，引入累积误差优化。
    """
    model = model.to(config["DEVICE"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["LR"], weight_decay=config["WEIGHT_DECAY"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config["SCHEDULER_STEP"], gamma=config["SCHEDULER_GAMMA"])
    
    # 记录指标
    metrics_names = ["loss", "MSE", "RMSE", "MAE", "nRMSE", "MaxError", "Rel_L2", "Rel_H1"]
    history = {k: [] for k in metrics_names}
    
    pretrain_epochs = int(config["EPOCHS"] * 0.3)
    print(f"\n>>> Training {model_name} with Rollout Strategy (Switch at Ep {pretrain_epochs})...")
    dx, dy = config["LX"]/config["NX"], config["LY"]/config["NY"]

    start_time = time.time()
    
    for epoch in range(config["EPOCHS"]):
        model.train()
        total_loss = 0
        is_pretrain = epoch < pretrain_epochs
        
        for bx, _, bp in train_loader:
            # bx: [B, T, C, H, W], bp: [B, 2]
            bx = bx.to(config["DEVICE"])
            bp = bp.to(config["DEVICE"])
            B, T_seq, C, H, W = bx.shape
            
            optimizer.zero_grad()
            loss = 0.0
            
            # --- 阶段一：One-step Prediction (Flatten Acceleration) ---
            # 将 [B, T, ...] 展平为 [B*(T-1), ...] 一次性计算所有单步
            inp = bx[:, :-1].reshape(-1, C, H, W)
            tar = bx[:, 1:].reshape(-1, C, H, W)
            # 物理参数扩展
            p_flat = bp.unsqueeze(1).repeat(1, T_seq-1, 1).reshape(-1, 2)
            
            pred = model(inp, p_flat)
            loss = F.mse_loss(pred, tar)
            if "PINO" in model_name:
                pred_phys = normalizer.decode(pred)
                inp_phys = normalizer.decode(inp)
                nu = p_flat[:, 0].view(-1, 1, 1, 1)
                dt = p_flat[:, 1].view(-1, 1, 1, 1)
                p_loss = physics_loss_2d(pred_phys, inp_phys, nu, dt, dx, dy) # 需要定义 physics_loss_2d
                loss += 0.1 * p_loss 
                
            else:
                # --- 阶段二：Autoregressive Rollout ---
                # 随机选择起始点，向后推演 K 步
                k_steps = config["ROLLOUT_STEPS"]
                # 确保不越界
                max_start = T_seq - k_steps - 1
                if max_start < 0: 
                    t_start = 0
                    k_steps = T_seq - 1
                else:
                    t_start = random.randint(0, max_start)
                
                # 初始化状态
                curr = bx[:, t_start] # [B, C, H, W]
                rollout_loss = 0.0
                
                for k in range(k_steps):
                    # 自回归：上一步的输出是这一步的输入
                    pred = model(curr, bp)
                    target = bx[:, t_start + k + 1]
                    
                    step_loss = F.mse_loss(pred, target)
                    rollout_loss += step_loss
                    
                    # 更新输入 (No Teacher Forcing)
                    curr = pred
                
                # 平均每步 Loss 并应用权重
                loss += (rollout_loss / k_steps) * config["W_ROLL"]

            loss.backward()
            # 防止多步推演导致梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
            
        scheduler.step()

        # 定期验证与记录
        if (epoch + 1) % 3 == 0:
            val_res = evaluate(model, test_loader, config, normalizer)
            history["loss"].append(total_loss/len(train_loader))
            for k, v in val_res.items(): history[k].append(v)
            print(f"Ep {epoch+1:04d} | Loss: {total_loss:.4e} | L2: {val_res['Rel_L2']:.4e} | H1: {val_res['Rel_H1']:.4e}")

    # 训练结束：生成可视化数据并保存
    print(f"[{model_name}] Generating visualization data (Rollout Inference)...")
    bx, _, bp = next(iter(test_loader))
    curr = bx[0:1, 0].to(config["DEVICE"])
    bp_sample = bp[0:1].to(config["DEVICE"])
    
    model.eval()
    preds = [normalizer.decode(curr).cpu().numpy()]
    with torch.no_grad():
        for _ in range(config["NT"]):
            curr = model(curr, bp_sample)
            preds.append(normalizer.decode(curr).cpu().numpy())
    pred_vis_array = np.concatenate(preds, axis=0)

    train_time = time.time() - start_time
    # 复用现有的保存函数
    save_model_results_2d(config, model_name, history, train_time, sum(p.numel() for p in model.parameters()), pred_vis_array, model)
    return history

def train_roll(trained=True):
    """
    消融实验主入口：对所有 Baseline 模型启用 Rollout Training
    """
    print("\n========================================================")
    print(">>> Starting Ablation Study: Rollout Training for Baselines")
    print("========================================================")
    
    # 1. 加载数据
    result = get_data_2d_diverse(CONFIG)
    if len(result) == 3: train_data, test_data, normalizer = result
    else: train_data, test_data = result; normalizer = None

    print("Moving data to GPU memory...")
    dev = CONFIG["DEVICE"]
    # 确保放到 GPU
    train_data = (train_data[0].to(dev), train_data[1].to(dev), train_data[2].to(dev))
    test_data = (test_data[0].to(dev), test_data[1].to(dev), test_data[2].to(dev))
    if normalizer: normalizer.cuda()
    
    train_dl = DataLoader(TensorDataset(*train_data), batch_size=CONFIG["BATCH_SIZE"], shuffle=True)
    test_dl = DataLoader(TensorDataset(*test_data), batch_size=CONFIG["BATCH_SIZE"], shuffle=False)
    
    # 2. 定义模型 (排除 LFO，只测试 Baseline)
    models = {
        # "FNO": FNO2D(in_ch=1, out_ch=1, modes=4, width=380),            
        # "DeepONet": DeepONet2D(CONFIG["NX"] , CONFIG["NY"] , width=1100 , in_ch=1, out_ch=1), 
        # "UNO": UNO2D(in_ch=1, out_ch=1, width=200, modes=4),           
        "PINO": PINO2D(in_ch=1, out_ch=1, modes=8, width=190),        
        # "WNO": WNO2D(in_ch=1, out_ch=1, width=1024),    
        # "Mamba": MambaNO2D(in_ch=1, out_ch=1, d_model=860, d_state=256, n_layers=1, H=CONFIG["NY"], W=CONFIG["NX"]),
    }
    
    for name, model in models.items():
        print(f"Initialized {name}: {count_parameters(model)} params")
    
    # 3. 执行训练
    if trained:
        for name, model in models.items():
            # 调用新增的 Rollout 训练函数
            train_baseline_roll(model, name, train_dl, test_dl, CONFIG, normalizer)
    
        # [MODIFIED] 评估补全逻辑
    print("\n>>> Ablation Eval: Checking for missing test data...")
    for name, model in models.items():
        ckpt_path = os.path.join(CONFIG["RESULT_DIR"], "checkpoints", name)
        if os.path.exists(ckpt_path):
            ensure_eval_data_exists_2d(model, name, CONFIG, normalizer)

    # 分析流程
    gt_path = os.path.join(CONFIG["RESULT_DIR"], "ground_truth_vis.npy")
    if os.path.exists(gt_path): u_true_vis = np.load(gt_path)
    else: u_true_vis = None 

    loaded_results, loaded_preds_vis, loaded_preds_full, loaded_targets_full = load_experiments_2d(CONFIG)
    run_analysis_2d(loaded_results, loaded_preds_vis, loaded_preds_full, loaded_targets_full, u_true_vis, CONFIG)

def test():
    models = {
        # "FNO": FNO2D(in_ch=1, out_ch=1, modes=4, width=380),            
        # "DeepONet": DeepONet2D(CONFIG["NX"] , CONFIG["NY"] , width=1100 , in_ch=1, out_ch=1), 
        # "UNO": UNO2D(in_ch=1, out_ch=1, width=200, modes=4),           
        "PINO": PINO2D(in_ch=1, out_ch=1, modes=8, width=190),        
        # "WNO": WNO2D(in_ch=1, out_ch=1, width=1024),    
        # "Mamba": MambaNO2D(in_ch=1, out_ch=1, d_model=860, d_state=256, n_layers=1, H=CONFIG["NY"], W=CONFIG["NX"]),
    }
    
    for name, model in models.items():
        print(f"Initialized {name}: {count_parameters(model)} params")

# ==============================================================================
# 9. 消融实验二：向量场架构 (SPS vs Conv vs MLP)
# ==============================================================================
class LatentFlowConv2D(nn.Module):
    """
    Baseline A: 局部卷积向量场 (Local Convolution)
    移除频域全局混合 (FFT)，使用标准的 3x3 卷积，仅具备局部感受野。
    保留了 Mixup 接口 (lam) 以兼容 LFO 的训练逻辑。
    """
    def __init__(self, latent_ch=16, base_ch=32, cond_dim=16, modes=None):
        super().__init__()
        # modes 参数在此处仅为了保持接口签名一致，实际不使用
        self.cond_mlp = nn.Sequential(nn.Linear(2, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim), nn.SiLU())
        
        # Input channels = latent + 1 (lambda) + cond_dim
        in_ch = latent_ch + 1 + cond_dim
        
        # 输入投影
        self.conv0 = nn.Conv2d(in_ch, base_ch, 1)
        
        # 核心动力学层: 使用 3x3 卷积替代 SpectralConv
        # Padding=1 保持空间维度不变
        self.conv1 = nn.Conv2d(base_ch, base_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(base_ch, base_ch, kernel_size=3, padding=1)
        
        # 输出投影
        self.conv_out = nn.Conv2d(base_ch, latent_ch, 1)
        self.act = nn.GELU()

    def forward(self, z, lam, params):
        B, C, H, W = z.shape
        
        # 1. Process Conditions (Physics Params)
        cond = self.cond_mlp(params).view(B, -1, 1, 1).expand(B, -1, H, W)
        
        # 2. Process Lambda (Mixup Coeff)
        # 必须处理，因为 train_lfo_strict 会传入 random lambda
        if lam.dim() == 1:
            lam_map = lam.view(B, 1, 1, 1).expand(B, 1, H, W)
        else:
            lam_map = lam
            
        # 3. Concatenate: [z, lambda, cond]
        x = torch.cat([z, lam_map, cond], dim=1)
        
        # 4. Evolution (Local Convolution)
        x = self.act(self.conv0(x))
        x = self.act(self.conv1(x)) # Layer 1 (Local)
        x = self.act(self.conv2(x)) # Layer 2 (Local)
        
        return self.conv_out(x)

class LatentFlowMLP2D(nn.Module):
    """
    Baseline B: 逐点/全连接向量场 (Pointwise MLP)
    移除所有空间交互，仅使用 1x1 卷积。潜空间中每个点独立演化。
    """
    def __init__(self, latent_ch=16, base_ch=32, cond_dim=16, modes=None):
        super().__init__()
        self.cond_mlp = nn.Sequential(nn.Linear(2, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim), nn.SiLU())
        
        in_ch = latent_ch + 1 + cond_dim
        
        # 输入投影
        self.conv0 = nn.Conv2d(in_ch, base_ch, 1)
        
        # 核心动力学层: 使用 1x1 卷积 (等价于 Pointwise MLP)
        self.conv1 = nn.Conv2d(base_ch, base_ch, kernel_size=1)
        self.conv2 = nn.Conv2d(base_ch, base_ch, kernel_size=1)
        
        # 输出投影
        self.conv_out = nn.Conv2d(base_ch, latent_ch, 1)
        self.act = nn.GELU()

    def forward(self, z, lam, params):
        B, C, H, W = z.shape
        
        # 1. Condition
        cond = self.cond_mlp(params).view(B, -1, 1, 1).expand(B, -1, H, W)
        
        # 2. Lambda
        if lam.dim() == 1:
            lam_map = lam.view(B, 1, 1, 1).expand(B, 1, H, W)
        else:
            lam_map = lam
            
        # 3. Concat
        x = torch.cat([z, lam_map, cond], dim=1)
        
        # 4. Evolution (Pointwise, No Spatial Interaction)
        x = self.act(self.conv0(x))
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        
        return self.conv_out(x)

class LFO_Conv_2D(LFO2D):
    def __init__(self, in_ch=1, out_ch=1, width=32, modes=16, latent_ch=16):
        # 初始化父类
        super().__init__(in_ch, out_ch, width, modes, latent_ch)
        # 覆盖 self.vf 为 Conv 版本
        self.vf = LatentFlowConv2D(latent_ch=latent_ch, base_ch=width, cond_dim=16, modes=modes)

class LFO_MLP_2D(LFO2D):
    def __init__(self, in_ch=1, out_ch=1, width=32, modes=16, latent_ch=16):
        # 初始化父类
        super().__init__(in_ch, out_ch, width, modes, latent_ch)
        # 覆盖 self.vf 为 MLP 版本
        self.vf = LatentFlowMLP2D(latent_ch=latent_ch, base_ch=width, cond_dim=16, modes=modes)

# ==============================================================================
# 10. 消融实验三：ResNet Baseline (Ablation for Encoder/Decoder)
# ==============================================================================
class ResidualBlock2D(nn.Module):
    """
    标准的 2D 残差块，保持空间维度不变 (No stride, No pooling)。
    Structure: Input -> Conv(3x3) -> SiLU -> Conv(3x3) + Input
    """
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.SiLU() # SiLU (Swish) 也就是 x * sigmoid(x)，在物理模型中表现通常优于 ReLU
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x):
        residual = x
        out = self.act(self.conv1(x))
        out = self.conv2(out)
        return out + residual

class ResNetEncoder2D(nn.Module):
    """
    ResNet 版本的 Encoder，用于替代 FNOEncoder2D。
    接口严格对齐：
    1. 自动拼接 Grid 坐标 (in_ch -> in_ch + 2)
    2. 输出维度 [B, latent_ch, H, W]
    """
    def __init__(self, in_ch=1, latent_ch=16, width=32, depth=6):
        super().__init__()
        # input dim = in_ch + 2 (grid x, grid y)
        self.fc_in = nn.Conv2d(in_ch + 2, width, 1)
        
        self.layers = nn.ModuleList([
            ResidualBlock2D(width) for _ in range(depth)
        ])
        
        self.fc_out = nn.Sequential(
            nn.Conv2d(width, width, 1),
            nn.SiLU(),
            nn.Conv2d(width, latent_ch, 1)
        )

    def forward(self, u):
        # 1. Coordinate Encoding (Strictly matching FNOEncoder2D logic)
        B, C, H, W = u.shape
        gridx = torch.linspace(0, 1, W, device=u.device).view(1, 1, 1, W).expand(B, 1, H, W)
        gridy = torch.linspace(0, 1, H, device=u.device).view(1, 1, H, 1).expand(B, 1, H, W)
        x = torch.cat([u, gridx, gridy], dim=1)
        
        # 2. Lift
        x = self.fc_in(x)
        
        # 3. ResNet Backbone
        for layer in self.layers:
            x = layer(x)
            
        # 4. Project to Latent
        return self.fc_out(x)

class ResNetDecoder2D(nn.Module):
    """
    ResNet 版本的 Decoder，用于替代 FNODecoder2D。
    接口严格对齐：输入 [B, latent_ch, H, W]，输出 [B, out_ch, H, W]。
    """
    def __init__(self, latent_ch=16, out_ch=1, width=32, depth=6):
        super().__init__()
        self.fc_in = nn.Conv2d(latent_ch, width, 1)
        
        self.layers = nn.ModuleList([
            ResidualBlock2D(width) for _ in range(depth)
        ])
        
        self.fc_out = nn.Sequential(
            nn.Conv2d(width, width // 2, 1),
            nn.SiLU(),
            nn.Conv2d(width // 2, out_ch, 1)
        )

    def forward(self, z):
        x = self.fc_in(z)
        for layer in self.layers:
            x = layer(x)
        return self.fc_out(x)

# 辅助包装类：为了方便在 train 函数中一键替换，我们派生一个 LFO 版本
class LFO2D_ResNet(LFO2D):
    def __init__(self, in_ch=1, out_ch=1, latent_ch=16, width=32, depth=6, modes=None):
        # 初始化父类，但在之后立即覆盖 enc 和 dec
        # modes 参数在这里被忽略，仅为了兼容接口调用 (Flow 模块仍然需要 modes，由父类处理)
        # 注意：Flow 模块 (self.vf) 仍然保持原来的 Spectral 实现，这是为了控制变量
        super().__init__(in_ch, out_ch, width, modes=12 if modes is None else modes, latent_ch=latent_ch) 
        
        # 覆盖为 ResNet 实现
        self.enc = ResNetEncoder2D(in_ch=in_ch, latent_ch=latent_ch, width=width, depth=depth)
        self.dec = ResNetDecoder2D(latent_ch=latent_ch, out_ch=out_ch, width=width, depth=depth)

def run_ablation_vector_field_2d(trained=True):
    """
    执行消融实验：对比 SPS (Ours), Conv, MLP 三种向量场架构在 2D NS 方程上的效果。
    """
    print("\n" + "="*60)
    print(">>> STARTING ABLATION STUDY: VECTOR FIELD ARCHITECTURE (2D)")
    print("="*60)
    
    # 1. 数据准备 (Strictly following train() logic)
    result = get_data_2d_diverse(CONFIG)
    if len(result) == 3: 
        train_data, test_data, normalizer = result
    else: 
        train_data, test_data = result; normalizer = None

    print("Moving data to GPU memory...")
    dev = CONFIG["DEVICE"]
    # Manual unpacking and moving as per train()
    train_data = (train_data[0].to(dev), train_data[1].to(dev), train_data[2].to(dev))
    test_data = (test_data[0].to(dev), test_data[1].to(dev), test_data[2].to(dev))
    if normalizer: normalizer.cuda()
    
    train_dl = DataLoader(TensorDataset(*train_data), batch_size=CONFIG["BATCH_SIZE"], shuffle=True)
    test_dl = DataLoader(TensorDataset(*test_data), batch_size=CONFIG["BATCH_SIZE"], shuffle=False)
    dx = CONFIG["LX"] / CONFIG["NX"]

    # 2. GT Vis Setup
    gt_path = os.path.join(CONFIG["RESULT_DIR"], "ground_truth_vis.npy")
    if not os.path.exists(gt_path):
        print("Creating GT for viz...")
        # Use first test sample
        preds = [normalizer.decode(test_data[0][0:1]).cpu().numpy()] 
        for i in range(CONFIG["NT"]):
            preds.append(normalizer.decode(test_data[1][i:i+1]).cpu().numpy())
        u_true_vis = np.concatenate(preds, axis=0) # [NT+1, C, H, W]
        np.save(gt_path, u_true_vis)
    else:
        u_true_vis = np.load(gt_path)

    # 3. 定义模型组 (参数量保持相似，latent_ch 和 width 统一)
    # LFO_SPS 即原本的 LFO2D
    # 统一使用较大的 width 和 latent_ch 以体现表达能力差异
    ablation_cfg1 = {
        "in_ch": 1, "out_ch": 1, 
        "width": 48, "latent_ch": 12, "modes": 8
    }
    ablation_cfg = {
        "in_ch": 1, "out_ch": 1, 
        "width": 68, "latent_ch": 12, "modes": 8
    }
    
    models = {
        "LFO": LFO2D(in_ch=1, out_ch=1, width=68, modes=8, latent_ch=24),
        "LFO_1": LFO2D(in_ch=1, out_ch=1, width=68, modes=8, latent_ch=24),
        "LFO_2": LFO2D(in_ch=1, out_ch=1, width=68, modes=8, latent_ch=24),
        "LFO_3": LFO2D(in_ch=1, out_ch=1, width=68, modes=8, latent_ch=24),
        # "LFO_Conv": LFO_Conv_2D(**ablation_cfg),
        # "LFO_MLP": LFO_MLP_2D(**ablation_cfg1),
        # "LFO_RES":LFO2D_ResNet(in_ch=1, out_ch=1, width=68, depth=4, latent_ch=24, modes=4)
    }

    # 4. 训练与生成数据
    if trained:
        for name, model in models.items():
            print(f"\n>>> Training Variant: {name} | Params: {count_parameters(model)}")
            # 复用 LFO 专用训练函数
            train_lfo_strict(model, name, train_dl, test_dl, CONFIG, normalizer)
            
            # [关键] 训练后立即生成全量评估数据
            ckpt_path = os.path.join(CONFIG["RESULT_DIR"], "checkpoints", name)
            if os.path.exists(ckpt_path):
                ensure_eval_data_exists_2d(model, name, CONFIG, normalizer)
    else:
        print(">>> Skipping Training (Eval Only)...")
        for name, model in models.items():
            ckpt_path = os.path.join(CONFIG["RESULT_DIR"], "checkpoints", name)
            if os.path.exists(ckpt_path):
                 ensure_eval_data_exists_2d(model, name, CONFIG, normalizer)
            else:
                print(f"Skipping {name} (No checkpoint found)")

    # 5. 结果对比与可视化
    print("\n>>> Generating Ablation Report...")
    
    # 加载所有结果
    loaded_results, loaded_preds_vis, loaded_preds_full, loaded_targets_full = load_experiments_2d(CONFIG)
    
    # [关键优化] 过滤结果字典，只保留本次消融实验相关的模型
    target_keys = models.keys()
    filtered_results = {k: v for k, v in loaded_results.items() if k in target_keys}
    filtered_preds_vis = {k: v for k, v in loaded_preds_vis.items() if k in target_keys}
    filtered_preds_full = {k: v for k, v in loaded_preds_full.items() if k in target_keys}
    filtered_targets_full = {k: v for k, v in loaded_targets_full.items() if k in target_keys}
    
    if len(filtered_results) > 0:
        # 调用核心分析函数
        run_analysis_2d(filtered_results, filtered_preds_vis, filtered_preds_full, filtered_targets_full, u_true_vis, CONFIG)
        print(f"\nAblation analysis complete. Check '{CONFIG['RESULT_DIR']}/figures' and csv files.")
    else:
        print("No ablation models found in checkpoints.")

# ==============================================================================
# 11. 探究模型内部机理一 (Experiment 1): 2D Latent Phase Space Visualization
# ==============================================================================
from sklearn.decomposition import PCA
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import scipy.stats

def group_test_data_by_re(test_loader, config, max_samples=50):
    """
    遍历 test_loader，根据物理参数 nu (bp[:, 0]) 将数据按 Reynolds 数分组。
    
    Args:
        test_loader: 包含混合工况数据的 DataLoader
        config: 配置字典
        max_samples: 每个 Re 工况最多保留的样本数（防爆内存）
    Returns:
        grouped_data (dict): { re_int_val: {'x': Tensor[N, T, C, H, W], 'p': Tensor[N, 2]} }
    """
    grouped_lists = defaultdict(lambda: {'x': [], 'p': []})
    
    print(">>> Grouping test data by Reynolds number...")
    
    with torch.no_grad():
        for batch in test_loader:
            # 兼容不同的 unpack 方式 (x, y, p) 或 (x, p)
            if len(batch) == 3:
                bx, _, bp = batch
            elif len(batch) == 2:
                bx, bp = batch
            else:
                continue

            # 遍历当前 batch 中的每个样本
            for i in range(len(bx)):
                # 提取参数: bp shape [Batch, 2], index 0 is nu
                nu = bp[i, 0].item()
                
                # 计算 Re = 1/nu (防止除零)
                if nu < 1e-9: continue
                re_val = int(round(1.0 / nu))
                
                # 内存保护：每个工况只存 max_samples 个样本
                if len(grouped_lists[re_val]['x']) < max_samples:
                    # 保持维度 [1, T, C, H, W] 以便后续 cat
                    grouped_lists[re_val]['x'].append(bx[i].unsqueeze(0))
                    grouped_lists[re_val]['p'].append(bp[i].unsqueeze(0))

    # 将列表转换为 Tensor
    grouped_data = {}
    for re_val, data_dict in grouped_lists.items():
        if len(data_dict['x']) > 0:
            x_tensor = torch.cat(data_dict['x'], dim=0).to(config["DEVICE"])
            p_tensor = torch.cat(data_dict['p'], dim=0).to(config["DEVICE"])
            grouped_data[re_val] = {'x': x_tensor, 'p': p_tensor}
            print(f"   -> Found Re={re_val}: {len(data_dict['x'])} samples")
            
    return grouped_data

def load_trained_model_2d(model_class, checkpoint_name, config, **model_kwargs):
    """
    2D 模型加载器：自动定位权重并加载到设备。
    """
    save_dir = os.path.join(config["RESULT_DIR"], "checkpoints", checkpoint_name)
    weights_path = os.path.join(save_dir, "model_weights.pth")
    
    if not os.path.exists(weights_path):
        print(f"   [Loader] Skip {checkpoint_name}: Weights not found at {weights_path}")
        return None
        
    try:
        model = model_class(**model_kwargs)
        # map_location 确保兼容性
        state_dict = torch.load(weights_path, map_location=config["DEVICE"])
        model.load_state_dict(state_dict)
        model.to(config["DEVICE"])
        model.eval()
        print(f"   [Loader] Success: Loaded {checkpoint_name}")
        return model
    except Exception as e:
        print(f"   [Loader] Error loading {checkpoint_name}: {e}")
        return None

def run_exp1_latent_dynamics_2d(models_dict, main_model_key, test_loader, config, normalizer):
    """
    [Refactored] 按 Re 分组可视化潜空间动力学轨迹。
    """
    print(f"\n>>> [Part 11] Running 2D Latent Dynamics Probe (Stratified by Re)...")
    
    save_dir = os.path.join(config["RESULT_DIR"], "figures","exp1_mechanism")
    os.makedirs(save_dir, exist_ok=True)
    
    if main_model_key not in models_dict:
        print(f"   [Skip] Main model '{main_model_key}' not found. Observer required.")
        return
    
    # LFO Encoder 作为观察者 (Observer)
    lfo_model = models_dict[main_model_key]
    observer_enc = lfo_model.enc
    observer_enc.eval()
    
    # 1. 数据分组
    grouped_data = group_test_data_by_re(test_loader, config, max_samples=5)
    
    # 2. 遍历每个 Re 工况
    for re_val, data_batch in grouped_data.items():
        print(f"   --- Analyzing Dynamics for Re={re_val} ---")
        
        start = 1
        u_seq_gt = data_batch['x'][start:start+1] 
        p_sample = data_batch['p'][start:start+1] 
        # 对物理参数进行log处理，与训练时保持一致
        p_sample_processed = preprocess_physics_params(p_sample, log=True)
        T = u_seq_gt.shape[1]
        
        # --- Generate Trajectories ---
        latent_trajs = {} 
        
        with torch.no_grad():
            # A. Ground Truth 投影
            z_gt_list = []
            for t in range(T):
                u_t = u_seq_gt[:, t] 
                u_t_norm = normalizer.encode(u_t)
                
                # [FIXED] Encoder只接受一个参数，移除p_sample
                z_map = observer_enc(u_t_norm) 
                
                z_vec = z_map.view(1, -1).cpu().numpy()
                z_gt_list.append(z_vec)
            latent_trajs["Ground Truth"] = np.concatenate(z_gt_list, axis=0)
            
            # B. Models 推演
            for name, model in models_dict.items():
                model.eval()
                curr_norm = normalizer.encode(u_seq_gt[:, 0])
                curr_traj_vecs = []
                
                # Record t=0
                # [FIXED] Encoder只接受一个参数，移除p_sample
                z_0_map = observer_enc(curr_norm)
                
                curr_traj_vecs.append(z_0_map.view(1, -1).cpu().numpy())
                
                if name == main_model_key:
                    z_curr = z_0_map
                    lam_zeros = torch.zeros(1, device=config["DEVICE"])
                    dt_scale = p_sample_processed[:, 1].view(-1, 1, 1, 1) * 10.0
                    
                    for _ in range(T - 1):
                        # [FIXED] 使用处理后的参数
                        v = model.vf(z_curr, lam_zeros, p_sample_processed)
                        z_curr = z_curr + v * dt_scale
                        curr_traj_vecs.append(z_curr.view(1, -1).cpu().numpy())
                        
                else:
                    u_curr = curr_norm
                    for _ in range(T - 1):
                        # [FIXED] 使用处理后的参数
                        u_next = model(u_curr, p_sample_processed)
                        u_curr = u_next
                        
                        # [FIXED] Encoder只接受一个参数，移除p_sample
                        z_proj_map = observer_enc(u_next)
                        
                        curr_traj_vecs.append(z_proj_map.view(1, -1).cpu().numpy())
                
                latent_trajs[name] = np.concatenate(curr_traj_vecs, axis=0)

        # --- PCA & Visualization ---
        valid_data_list = []
        valid_names = []
        for name, data in latent_trajs.items():
            if np.any(np.isnan(data)) or np.max(np.abs(data)) > 1e6:
                continue
            valid_data_list.append(data)
            valid_names.append(name)
            
        if not valid_data_list: continue

        combined_data = np.concatenate(valid_data_list, axis=0)
        pca = PCA(n_components=3)
        pca_result = pca.fit_transform(combined_data)
        
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        colors_map = {
            "Ground Truth": "red", main_model_key: "black", "LFO_inter": "magenta",
            "FNO": "blue", "DeepONet": "green", "WNO": "orange", "Mamba": "purple", "UNO": "cyan",
        }
        
        start_idx = 0
        for name in valid_names:
            length = len(latent_trajs[name])
            traj_3d = pca_result[start_idx : start_idx + length]
            start_idx += length
            
            color = colors_map.get(name, cm.jet(np.random.rand()))
            style = '-' if name == "Ground Truth" else '--'
            width = 2.0 if name == "Ground Truth" else 1.5
            alpha = 0.9 if name == "Ground Truth" else 0.7
            
            ax.plot(traj_3d[:,0], traj_3d[:,1], traj_3d[:,2], 
                    ls=style, color=color, lw=width, alpha=alpha, label=name)
            
            ax.scatter(traj_3d[0,0], traj_3d[0,1], traj_3d[0,2], marker='^', color=color, s=40) 
            ax.scatter(traj_3d[-1,0], traj_3d[-1,1], traj_3d[-1,2], marker='o', color=color, s=40) 

        ax.set_title(f"Latent Phase Space (Re={re_val})", 
                    fontsize=12)
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
        ax.set_zlabel(f"PC3 ({pca.explained_variance_ratio_[2]:.1%})")
        ax.legend()
        plt.tight_layout()
        
        fname = f"Re{re_val}_latent_dynamics.png"
        out_path = os.path.join(save_dir, fname)
        plt.savefig(out_path, dpi=400)
        plt.close()
        print(f"      Saved: {fname}")

def run_exp1():
    print("\n" + "="*80)
    print(">>> Main Analysis Pipeline: 2D Navier-Stokes (Exp 1: Latent Dynamics)")
    print("="*80)

    # 1. Load Data
    result = get_data_2d_diverse(CONFIG)
    if len(result) == 3: 
        _, test_data_dict, normalizer = result
    else: 
        _, test_data_dict = result; normalizer = None
    
    # [FIXED] 将字典格式的测试集混合成一个大的 Loader，以便 group_test_data_by_re 统一处理
    all_test_x = []
    all_test_y = []
    all_test_p = []
    
    print(">>> Merging test data for grouping...")
    for re, (tx, ty, tp) in test_data_dict.items():
        all_test_x.append(tx)
        all_test_y.append(ty)
        all_test_p.append(tp)
        
    full_test_x = torch.cat(all_test_x).to(CONFIG["DEVICE"])
    full_test_y = torch.cat(all_test_y).to(CONFIG["DEVICE"])
    full_test_p = torch.cat(all_test_p).to(CONFIG["DEVICE"])
    
    # 创建一个包含所有混合 Re 数据的 DataLoader
    merged_test_ds = TensorDataset(full_test_x, full_test_y, full_test_p)
    merged_test_dl = DataLoader(merged_test_ds, batch_size=CONFIG["BATCH_SIZE"], shuffle=False)
    
    if normalizer: normalizer.cuda()

    # 2. Define & Load Models
    print("\n>>> Loading Trained Models...")
    # 注意：这里需要先实例化对象
    models_to_load = {
        # "FNO": FNO2D(in_ch=1, out_ch=1, modes=4, width=380),            
        # "DeepONet": DeepONet2D(CONFIG["NX"] , CONFIG["NY"] , width=1100 , in_ch=1, out_ch=1), 
        # "UNO": UNO2D(in_ch=1, out_ch=1, width=200, modes=4),           
        # "PINO": PINO2D(in_ch=1, out_ch=1, modes=12, width=128),        
        # "WNO": WNO2D(in_ch=1, out_ch=1, width=1024),    
        "LFO": LFO2D(in_ch=1, out_ch=1, width=88, modes=8, latent_ch=24),
        # "Mamba": MambaNO2D(in_ch=1, out_ch=1, d_model=860, d_state=256, n_layers=1, H=CONFIG["NY"], W=CONFIG["NX"]),
    }
    
    loaded_models = {}
    
    for name, model_instance in models_to_load.items():
        # 手动加载权重逻辑
        save_dir = os.path.join(CONFIG["RESULT_DIR"], "checkpoints", name)
        weights_path = os.path.join(save_dir, "model_weights.pth")
        if os.path.exists(weights_path):
            try:
                model_instance.load_state_dict(torch.load(weights_path, map_location=CONFIG["DEVICE"]))
                model_instance.to(CONFIG["DEVICE"])
                model_instance.eval()
                loaded_models[name] = model_instance
                print(f"   Success: Loaded {name}")
            except Exception as e:
                print(f"   Error loading {name}: {e}")
        else:
            print(f"   Skip {name}: No weights found.")

    # 3. 执行实验一
    if "LFO" in loaded_models:
        run_exp1_latent_dynamics_2d(
            models_dict=loaded_models, 
            main_model_key="LFO", 
            test_loader=merged_test_dl, # 传入合并后的 Loader
            config=CONFIG,
            normalizer=normalizer
        )
    else:
        print("\n[Warning] 'LFO' model is missing. Skipping Exp 1.")

# ==============================================================================
# 12. 探究模型内部机理二 (Experiment 2): 2D Radial Energy Spectrum Analysis
# ==============================================================================
def compute_radial_spectrum_2d(u_field):
    """
    计算 2D 物理场的径向平均能谱 (Shell-averaged Energy Spectrum).
    
    Args:
        u_field (np.array): [Batch, H, W] 或 [Batch, C, H, W]
                            如果是多通道 (如 u,v)，计算动能谱 E = 0.5 * (u^2 + v^2)
    Returns:
        k_axis (np.array): 波数 k
        E_k (np.array): 对应的能量 E(k)
    """
    # 1. 预处理维度与物理量
    if u_field.ndim == 4: # [B, C, H, W]
        # 如果是 2 通道 (u, v)，计算动能场 KE = 0.5*(u^2 + v^2)
        if u_field.shape[1] == 2:
            # complex fft input needs scalar field usually, or sum spectra later
            # 这里先计算每个分量的谱然后相加，或者对向量场模做处理
            # 标准做法：E_total(k) = E_u(k) + E_v(k)
            # 简单起见，我们分别计算两个分量的 FFT，然后将功率谱相加
            u = u_field[:, 0, :, :]
            v = u_field[:, 1, :, :]
            psd_u = np.abs(np.fft.fftshift(np.fft.fft2(u, axes=(-2,-1))))**2
            psd_v = np.abs(np.fft.fftshift(np.fft.fft2(v, axes=(-2,-1))))**2
            psd = 0.5 * (psd_u + psd_v) # Kinetic Energy density in Fourier space
        else:
            # 单通道 (如 Vorticity w)
            w = u_field[:, 0, :, :]
            psd = np.abs(np.fft.fftshift(np.fft.fft2(w, axes=(-2,-1))))**2
    else: # [B, H, W]
        psd = np.abs(np.fft.fftshift(np.fft.fft2(u_field, axes=(-2,-1))))**2

    # 2. 对 Batch 维度取平均，得到平均功率谱
    psd_avg = np.mean(psd, axis=0) # [H, W]
    
    H, W = psd_avg.shape
    cx, cy = W // 2, H // 2
    
    # 3. 构建波数网格
    # kx, ky range: [-cx, ..., W-cx-1], [-cy, ..., H-cy-1]
    y, x = np.ogrid[-cy:H-cy, -cx:W-cx]
    r_grid = np.sqrt(x**2 + y**2)
    
    # 4. 径向分桶 (Binning)
    # 半径范围: 1 到 min_edge/2
    max_r = min(H, W) // 2
    bins = np.arange(0.5, max_r + 0.5, 1.0) # centered at 1, 2, 3...
    
    # 使用 statistic='sum' 计算壳层积分 (Shell Integration)
    # E(k) = sum(PSD) inside the ring k <= |k'| < k+1
    # 物理上：E(k) ~ 2*pi*k * PSD_avg(k)
    flat_r = r_grid.flatten()
    flat_psd = psd_avg.flatten()
    
    E_k, bin_edges, _ = scipy.stats.binned_statistic(
        flat_r, flat_psd, statistic='sum', bins=bins
    )
    
    k_axis = (bin_edges[:-1] + bin_edges[1:]) / 2
    
    return k_axis, E_k

def run_exp2_spectral_analysis_2d(models_dict, test_loader, config, normalizer):
    """
    [Refactored] 按 Re 分组计算径向能谱分析 (Radial Energy Spectrum)。
    """
    print(f"\n>>> [Part 12] Running 2D Radial Spectrum Analysis (Stratified by Re)...")
    
    save_dir = os.path.join(config["RESULT_DIR"], "figures", "exp2_spectrum")
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. 数据分组
    grouped_data = group_test_data_by_re(test_loader, config, max_samples=1)
    
    # 2. 遍历每个 Re 工况
    for re_val, data_batch in grouped_data.items():
        print(f"   --- Analyzing Spectrum for Re={re_val} ---")
        
        u_batch = data_batch['x'] # [N, T, C, H, W]
        p_batch = data_batch['p'] # [N, 2]
        p_batch = preprocess_physics_params(p_batch, log=True)
        
        # 取最后时刻 T
        u_true_final = u_batch[:, -1].cpu().numpy()
        
        spectral_results = {}
        
        # A. Ground Truth Spectrum (Average over batch)
        E_gt_list = []
        k_axis = None
        for i in range(len(u_true_final)):
            k_axis, E_i = compute_radial_spectrum_2d(u_true_final[i])
            E_gt_list.append(E_i)
        spectral_results["Ground Truth"] = np.mean(np.stack(E_gt_list), axis=0)
        
        # B. Models Predictions Spectrum
        u0_norm = normalizer.encode(u_batch[:, 0])
        
        for name, model in models_dict.items():
            model.eval()
            try:
                with torch.no_grad():
                    if "LFO" in name:
                        steps = config["NT"]
                        preds_seq = model.inference(u0_norm, p_batch, steps)
                        final_pred_norm = preds_seq[:, -1]
                    else:
                        curr = u0_norm
                        for _ in range(config["NT"]):
                            curr = model(curr, p_batch)
                        final_pred_norm = curr
                    
                    u_pred_phys = normalizer.decode(final_pred_norm).cpu().numpy()
                    
                    E_model_list = []
                    for i in range(len(u_pred_phys)):
                        _, E_i = compute_radial_spectrum_2d(u_pred_phys[i])
                        E_model_list.append(E_i)
                    
                    spectral_results[name] = np.mean(np.stack(E_model_list), axis=0)
                    
            except Exception as e:
                print(f"      [Warning] Model {name} failed on Re={re_val}: {e}")
        
        # C. Visualization
        plt.figure(figsize=(10, 8))
        colors = {
            "Ground Truth": "black", 
            "LFO": "red", 
            "FNO": "blue", 
            "DeepONet": "green", 
            "WNO": "orange", 
            "Mamba": "purple", 
            "UNO": "cyan",
            "LFO_inter": "magenta",
        }
        
        for name, E_k in spectral_results.items():
            color = colors.get(name, "gray")
            lw = 2.5 if name == "Ground Truth" else 1.5
            ls = '-' if name == "Ground Truth" else '--'
            alpha = 1.0 if name == "Ground Truth" else 0.8
            max_k_idx = len(k_axis)
            plt.loglog(k_axis[:max_k_idx], E_k[:max_k_idx], label=name, color=color, linewidth=lw, linestyle=ls, alpha=alpha)

        # 参考线 k^-3
        if len(k_axis) > 10:
            ref_indices = slice(4, 15)
            ref_k = k_axis[ref_indices]
            ref_val = spectral_results["Ground Truth"][int(np.mean(range(4,15)))]
            ref_E = ref_val * (ref_k / ref_k[len(ref_k)//2]) ** (-3.0)
            plt.loglog(ref_k, ref_E, 'k:', linewidth=1.5, label=r"$k^{-3}$ Ref")

        plt.title(f"Energy Spectrum (t=Final)(Re={re_val})", fontsize=14)
        plt.xlabel("Wavenumber $k$"); plt.ylabel("Energy Density $E(k)$")
        plt.grid(True, which="both", ls="--", alpha=0.4); plt.legend()
        
        # [KEY] Save with prefix
        fname = f"Re{re_val}_energy_spectrum.png"
        out_path = os.path.join(save_dir, fname)
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"      Saved: {fname}")

def run_exp2():
    print("\n" + "="*80)
    print(">>> Main Analysis Pipeline: 2D Navier-Stokes (Exp 2: Energy Spectrum)")
    print("="*80)

    # 1. Load Data
    result = get_data_2d_diverse(CONFIG)
    if len(result) == 3: 
        _, test_data_dict, normalizer = result
    else: 
        _, test_data_dict = result; normalizer = None
    
    # [FIXED] 合并数据
    all_test_x = []
    all_test_y = []
    all_test_p = []
    
    print(">>> Merging test data for grouping...")
    for re, (tx, ty, tp) in test_data_dict.items():
        all_test_x.append(tx)
        all_test_y.append(ty)
        all_test_p.append(tp)
        
    full_test_x = torch.cat(all_test_x).to(CONFIG["DEVICE"])
    full_test_y = torch.cat(all_test_y).to(CONFIG["DEVICE"])
    full_test_p = torch.cat(all_test_p).to(CONFIG["DEVICE"])
    
    merged_test_ds = TensorDataset(full_test_x, full_test_y, full_test_p)
    merged_test_dl = DataLoader(merged_test_ds, batch_size=CONFIG["BATCH_SIZE"], shuffle=False)
    
    if normalizer: normalizer.cuda()

    # 2. Define & Load Models
    print("\n>>> Loading Trained Models...")
    models_to_load = {
        # "FNO": FNO2D(in_ch=1, out_ch=1, modes=4, width=380),            
        # "DeepONet": DeepONet2D(CONFIG["NX"] , CONFIG["NY"] , width=1100 , in_ch=1, out_ch=1), 
        # "UNO": UNO2D(in_ch=1, out_ch=1, width=200, modes=4),           
        # "PINO": PINO2D(in_ch=1, out_ch=1, modes=12, width=128),        
        # "WNO": WNO2D(in_ch=1, out_ch=1, width=1024),    
        "LFO": LFO2D(in_ch=1, out_ch=1, width=88, modes=8, latent_ch=24),
        # "Mamba": MambaNO2D(in_ch=1, out_ch=1, d_model=860, d_state=256, n_layers=1, H=CONFIG["NY"], W=CONFIG["NX"]),
    }
    
    loaded_models = {}
    for name, model_instance in models_to_load.items():
        save_dir = os.path.join(CONFIG["RESULT_DIR"], "checkpoints", name)
        weights_path = os.path.join(save_dir, "model_weights.pth")
        if os.path.exists(weights_path):
            try:
                model_instance.load_state_dict(torch.load(weights_path, map_location=CONFIG["DEVICE"],weights_only=True))
                model_instance.to(CONFIG["DEVICE"])
                model_instance.eval()
                loaded_models[name] = model_instance
            except: pass

    # 3. 执行实验二
    run_exp2_spectral_analysis_2d(loaded_models, merged_test_dl, CONFIG, normalizer)

if __name__ == "__main__":
    train(trained = True)
    train_roll(trained = True)
    run_ablation_vector_field_2d(trained = False)
    run_exp1()
    run_exp2()
    # re_evaluate_only(CONFIG)
    # test()