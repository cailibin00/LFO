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
    "EXPERIMENT_ID": "SWE_2D",  
    "EPOCHS": 100, 

    "SEED": 42,
    "DEVICE": torch.device("cuda:1" if torch.cuda.is_available() else "cpu"),
    "DATA_DIR": "generated_data",
    "RESULT_DIR": "results_2d",
    
    "NX": 64, "NY": 64, "NT": 20, 
    # [SWE Params] 物理域大小
    "LX": 2 * math.pi, "LY": 2 * math.pi,          
    
    "TRAIN_RATIO": 0.8,
    "BATCH_SIZE": 8,    
    "LR": 1e-4, 
    "WEIGHT_DECAY": 1e-6,
    "SCHEDULER_STEP": 30,
    "SCHEDULER_GAMMA": 0.5,

    # Loss Weights
    "ROLLOUT_STEPS": 20, 
    "W_REC": 1.0, "W_FLOW": 0.5, "W_ROLL": 0.1,
}

CONFIG["RESULT_DIR"] = os.path.join(CONFIG["RESULT_DIR"], CONFIG["EXPERIMENT_ID"])
os.makedirs(CONFIG["RESULT_DIR"], exist_ok=True)
print(f">>> Running SWE 2D Experiment: {CONFIG['EXPERIMENT_ID']}")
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
    cache_path = os.path.join(config["RESULT_DIR"], "data.pt")
    if os.path.exists(cache_path): 
        print(f"Loading cached data from {cache_path}")
        return torch.load(cache_path, weights_only=False)
    
    print(f"Loading offline data from {config['DATA_DIR']}...")
    file_path = os.path.join(config['DATA_DIR'], "SWE_2D.mat")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found at {file_path}")
    
    raw_data = scipy.io.loadmat(file_path)
    
    # 1. 读取数据: [N, T, 3, H, W]
    # Channel 0: h (height), Channel 1: u (x-vel), Channel 2: v (y-vel)
    if 'data' not in raw_data:
        raise KeyError(f"Expected key 'data' in SWE_2D.mat, found {raw_data.keys()}")
        
    X = torch.tensor(raw_data['data'], dtype=torch.float32)
    print(f"Original Raw Data Shape: {X.shape}")

    # 2. 时间步截断
    wanted_nt = config["NT"]
    if X.shape[1] > wanted_nt:
        X = X[:, :wanted_nt + 1]
    
    # 3. 物理参数设置
    # SWE: P = [g, dt]
    g = 1.0
    # [Config Match] gen_all_data.py 中 t_max=2.0, nt=20 -> dt=0.1
    dt = 0.1 
    print(f"Setting Physics Params: g={g}, dt={dt}")
    P = torch.tensor([g, dt], dtype=torch.float32).repeat(X.shape[0], 1)

    print(f"Final Training Data Shape: {X.shape}")
    
    # 4. 划分训练/测试集
    train_size = int(X.shape[0] * config["TRAIN_RATIO"])
    x_train = X[:train_size]; p_train = P[:train_size]
    x_test = X[train_size:]; p_test = P[train_size:]
    
    # 序列模式: y = x (模型内部处理错位)
    y_train = x_train
    y_test = x_test

    print("Normalizing data (Global Statistics)...")
    # 保持全局归一化，不针对 h, u, v 分别归一化，以保护 UnitGaussianNormalizer 接口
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
    
    # 复用 get_data 的逻辑读取缓存或原始文件
    cache_path = os.path.join(config["RESULT_DIR"], "data.pt")
    if os.path.exists(cache_path):
        result = torch.load(cache_path, weights_only=False)
        # result: ((x_train, ...), (x_test, ...), normalizer)
        # x_test shape: [N_test, T, C, H, W] (对于 SWE_2D)
        test_data = result[1][0] 
        p_test = result[1][2]
    else:
        # Fallback if cache missing (shouldn't happen if trained)
        raise FileNotFoundError("Data cache not found. Please run training at least once to generate data.")

    total_test = test_data.shape[0]
    n_eval = min(num_samples, total_test)
    
    # 提取前 n_eval 个样本
    u_test = test_data[:n_eval] # [100, T, C, H, W] (Normalized in storage)
    p_test = p_test[:n_eval]    # [100, 2]
    
    # 注意：存储的数据通常已经是归一化的 (参见 get_data_2d_diverse 中的 x_test = x_normalizer.encode)
    # 我们需要返回：
    # 1. Targets (物理空间): 用于计算误差
    # 2. Inputs (归一化空间): 用于喂给模型
    
    u_test_norm = u_test.to(config["DEVICE"])
    u_test_phys = normalizer.decode(u_test_norm) # 解码回物理空间作为 GT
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
    def __init__(self, in_ch=1, out_ch=1, d_model=128, d_state=16, n_layers=4, H=64, W=64, patch_size=16):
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
    
    # Periodic BC gradients
    pred_dx = (torch.roll(pred, -1, -1) - torch.roll(pred, 1, -1)) / (2*dx)
    target_dx = (torch.roll(target, -1, -1) - torch.roll(target, 1, -1)) / (2*dx)
    
    pred_dy = (torch.roll(pred, -1, -2) - torch.roll(pred, 1, -2)) / (2*dy)
    target_dy = (torch.roll(target, -1, -2) - torch.roll(target, 1, -2)) / (2*dy)
    
    loss_grad = F.mse_loss(pred_dx, target_dx) + F.mse_loss(pred_dy, target_dy)
    return loss_mse + loss_grad

def physics_loss_2d(pred, prev, g, dt, dx, dy):
    """
    Shallow Water Equations Residuals:
    1. h_t + (hu)_x + (hv)_y = 0
    2. u_t + u*u_x + v*u_y + g*h_x = 0
    3. v_t + u*v_x + v*v_y + g*h_y = 0
    """
    # pred/prev shape: [B, 3, H, W]
    # 如果 in_ch=3, out_ch=3, 这里可以正常解包
    h, u, v = pred[:, 0], pred[:, 1], pred[:, 2]
    h_old, u_old, v_old = prev[:, 0], prev[:, 1], prev[:, 2]
    
    # Time derivatives (Backward Euler approximation)
    h_t = (h - h_old) / dt
    u_t = (u - u_old) / dt
    v_t = (v - v_old) / dt
    
    # Helper for centered difference with periodic boundary
    def d_dx(f): return (torch.roll(f, -1, -1) - torch.roll(f, 1, -1)) / (2 * dx)
    def d_dy(f): return (torch.roll(f, -1, -2) - torch.roll(f, 1, -2)) / (2 * dy)
    
    # Eq 1: Continuity (Conservation of Mass)
    # Conservative form: h_t + (hu)_x + (hv)_y = 0
    res_h = h_t + d_dx(h * u) + d_dy(h * v)
    
    # Eq 2: Momentum X
    # Non-conservative form: u_t + u u_x + v u_y + g h_x = 0
    res_u = u_t + u * d_dx(u) + v * d_dy(u) + g * d_dx(h)
    
    # Eq 3: Momentum Y
    # Non-conservative form: v_t + u v_x + v v_y + g h_y = 0
    res_v = v_t + u * d_dx(v) + v * d_dy(v) + g * d_dy(h)
    
    # Total Residual
    return torch.mean(res_h**2) + torch.mean(res_u**2) + torch.mean(res_v**2)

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
    agg_metrics = {}
    count = 0
    dx = config["LX"] / config["NX"]
    dy = config["LY"] / config["NY"]

    with torch.no_grad():
        for bx, _, bp in loader:
            # [MODIFIED] Evaluate 适配 5D 数据
            bx = bx.to(config["DEVICE"])
            bp = bp.to(config["DEVICE"])
            
            if bx.ndim == 5:
                # bx: [B, T, C, H, W]
                # 单步评估模式：Input t=0..T-1, Target t=1..T
                B, T, C, H, W = bx.shape
                bx_flat = bx[:, :-1].reshape(-1, C, H, W)
                by_flat = bx[:, 1:].reshape(-1, C, H, W)
                bp_flat = bp.unsqueeze(1).repeat(1, T-1, 1).reshape(-1, 2)
            else:
                 raise ValueError(f"Evaluate expects 5D tensor, got {bx.shape}")

            limit = 500
            if bx_flat.shape[0] > limit:
                bx_flat, by_flat, bp_flat = bx_flat[:limit], by_flat[:limit], bp_flat[:limit]

            pred = model(bx_flat, bp_flat)
            pred_phys = normalizer.decode(pred)
            by_phys = normalizer.decode(by_flat)
            
            batch_metrics = calculate_metrics_2d(pred_phys, by_phys, dx, dy)
            for k, v in batch_metrics.items():
                agg_metrics[k] = agg_metrics.get(k, 0.0) + v * bx_flat.shape[0]
            count += bx_flat.shape[0]
            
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

        for bx, _, bp in train_loader:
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
            
            
            # --- 2. 全序列外推 Loss (Sequence Rollout) ---
            loss_roll_val = torch.tensor(0.0, device=bx.device)
            loss_flow = torch.tensor(0.0, device=bx.device)
            
            if not is_pretrain:
                v_targ = (out_single["z_next_target"] - out_single["z"]) / (out_single["dt_scale"] + 1e-6)
                loss_flow = F.mse_loss(out_single["v_pred"], v_targ)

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

        for bx, _, bp in pbar:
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
                loss += 0.1 * p_loss 
                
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

def load_experiments_2d(config):
    loaded_results = {}
    loaded_preds_vis = {} # 仅用于画图的单样本 (Legacy)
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

def ensure_eval_data_exists_2d(model, model_name, config, normalizer):
    save_dir = os.path.join(config["RESULT_DIR"], "checkpoints", model_name)
    preds_path = os.path.join(save_dir, "all_preds.npy")
    targets_path = os.path.join(save_dir, "all_targets.npy")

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
                # LFO inference 返回 [B, T, C, H, W] (含 t=0)
                # steps = NT - 1 (因为 t0 已知)
                steps = config["NT"]
                # LFO.inference 内部会自动处理 decode，所以返回的是 Physical space? 
                # 不，查看 LFO 代码: return self.dec(z)。dec 输出通常是 Normalized 空间的预测。
                # 所以这里得到的是 pred_norm
                pred_batch_norm = model.inference(curr_norm, batch_params, steps)
                
            # === 分支 B: Baselines (Autoregressive) ===
            else:
                # 初始化轨迹列表
                batch_traj = [curr_norm] # t=0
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
    all_preds = np.concatenate(all_preds, axis=0) # [100, T, C, H, W]
    u_true_np = u_true.cpu().numpy()
    
    # 确保长度对齐 (以防模型预测长度与 GT 不一致)
    min_t = min(all_preds.shape[1], u_true_np.shape[1])
    all_preds = all_preds[:, :min_t]
    u_true_np = u_true_np[:, :min_t]

    np.save(preds_path, all_preds)
    np.save(targets_path, u_true_np)
    print(f"[{model_name}] Generated & Saved: preds shape {all_preds.shape}")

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
    Enhanced Analysis Pipeline for SWE 2D
    1. Visualization: Uses single sample (u_true_vis).
    2. Statistics: Uses full 100-sample batch (loaded_preds_full) if available.
    """
    if not loaded_results: return
    print(">>> Generating Analysis Reports (Reviewer Enhanced)...")
    
    # 物理参数
    dx = config["LX"] / config["NX"]
    dy = config["LY"] / config["NY"]
    dt_vis = 1.0 # 默认时间步长
    
    # 全局绘图参数
    global_u_min, global_u_max = 1.0, 1.5
    global_err_max = 0.1 # SWE 误差通常较小，设为 0.1 能看清细节

    # ==========================================================================
    # Part 1: Data Cleaning (维度对齐)
    # ==========================================================================
    # 目标：u_true_vis 应为 [T, C, H, W]
    if u_true_vis.ndim == 5:
        # 如果是 [1, T, C, H, W] -> Squeeze
        u_true_vis = u_true_vis[0]
    
    # 清洗 Visualization Predictions
    preds_vis_clean = {}
    for name, pred in loaded_preds_vis.items():
        # 如果预测结果也是 [1, T, C, H, W]，降维
        if pred.ndim == 5: 
            preds_vis_clean[name] = pred[0]
        else: 
            preds_vis_clean[name] = pred
        
        # 长度截断对齐
        min_len = min(len(u_true_vis), len(preds_vis_clean[name]))
        preds_vis_clean[name] = preds_vis_clean[name][:min_len]

    # ==========================================================================
    # Part 2: Visualization (基于单样本)
    # ==========================================================================
    T_total = len(u_true_vis)
    times_to_plot = [0, T_total//4, T_total//2, 3*T_total//4, T_total-1]
    
    # A. Heatmaps (Channel 0: Height 'h')
    # 1. Ground Truth
    for t in times_to_plot:
        # u_true_vis: [T, C, H, W] -> 取 Channel 0 -> [H, W]
        plot_heatmap_2d(u_true_vis[t, 0], f"Ground Truth (t={t})", 
                       "heatmaps_gt", f"gt_t{t}.png", config, 
                       vmin=global_u_min, vmax=global_u_max)

    # 2. Predictions & Error
    for name, u_pred in preds_vis_clean.items():
        for t in times_to_plot:
            if t >= len(u_pred): continue
            
            # Prediction Heatmap
            plot_heatmap_2d(u_pred[t, 0], f"{name} Pred (t={t})", 
                           "heatmap_pred", f"pred_{name}_t{t}.png", config, 
                           vmin=global_u_min, vmax=global_u_max)
            
            # Error Heatmap (Abs Diff)
            err_field = np.abs(u_true_vis[t, 0] - u_pred[t, 0])
            plot_heatmap_2d(err_field, f"{name} Error (t={t})", 
                           "heatmap_error", f"error_{name}_t{t}.png", config, 
                           vmin=0, vmax=global_err_max)

    # B. Snapshots Grid (多模型对比大图)
    plot_snapshots_grid_2d(u_true_vis, preds_vis_clean, times_to_plot, config, 
                          vmin=global_u_min, vmax=global_u_max, err_vmax=global_err_max)
    
    # C. Training Curves (Loss/Val Metrics)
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
    # Part 3: Statistical Metrics (基于 100 个样本的全量数据)
    # ==========================================================================
    print(">>> Calculating Metrics (N=100)...")
    
    all_models_rollout_metrics = {}
    table_rows = []
    
    # 确定用于统计的时间长度
    if len(loaded_targets_full) > 0:
        first_key = list(loaded_targets_full.keys())[0]
        T_seq = loaded_targets_full[first_key].shape[1]
    else:
        T_seq = T_total

    # 定义检查点 (Checkpoints for CSV)
    steps = T_seq - 1
    checkpoint_indices = [int(steps * r) for r in [0.2, 0.4, 0.6, 0.8, 1.0]]
    checkpoint_indices = [i for i in checkpoint_indices if i < T_seq]
    
    final_agg_metrics = {}

    for name, res in loaded_results.items():
        # --- 数据源选择 ---
        # 优先使用 loaded_preds_full [N, T, C, H, W]
        # 回退使用 preds_vis_clean [T, C, H, W] -> 升维到 [1, T, C, H, W]
        
        if name in loaded_preds_full and name in loaded_targets_full:
            preds = loaded_preds_full[name]
            targets = loaded_targets_full[name]
            # print(f"[{name}] Using full statistics (N={preds.shape[0]})")
        elif name in preds_vis_clean:
            preds = preds_vis_clean[name][None, ...]
            targets = u_true_vis[None, ...]
            print(f"[{name}] WARNING: Using single sample for statistics!")
        else:
            continue
            
        # 确保时间步对齐
        L = min(preds.shape[1], targets.shape[1])
        preds = preds[:, :L]
        targets = targets[:, :L]
        
        # --- 核心指标计算 (Vectorized) ---
        # Input Shape: [N, T, C, H, W]
        diff = preds - targets
        
        # 1. MSE per step (Average over N, C, H, W) -> Result [T]
        mse_seq = np.mean(diff**2, axis=(0, 2, 3, 4))
        
        # 2. Rel L2 per step
        # Formula: Mean_N ( Norm_CHW(diff) / Norm_CHW(true) )
        # axis=(2, 3, 4) 对应 C, H, W
        l2_diff = np.sqrt(np.sum(diff**2, axis=(2, 3, 4))) 
        l2_true = np.sqrt(np.sum(targets**2, axis=(2, 3, 4))) + 1e-8
        rel_l2_seq = np.mean(l2_diff / l2_true, axis=0)      # Mean over N -> [T]
        
        # 3. Rel H1 per step (Sobolev Norm with Gradients)
        # Gradient along W (axis -1) and H (axis -2) using periodic BC (np.roll)
        
        # d/dx
        dx_p = (np.roll(preds, -1, axis=-1) - np.roll(preds, 1, axis=-1)) / (2*dx)
        dx_t = (np.roll(targets, -1, axis=-1) - np.roll(targets, 1, axis=-1)) / (2*dx)
        diff_dx = dx_p - dx_t
        
        # d/dy
        dy_p = (np.roll(preds, -1, axis=-2) - np.roll(preds, 1, axis=-2)) / (2*dy)
        dy_t = (np.roll(targets, -1, axis=-2) - np.roll(targets, 1, axis=-2)) / (2*dy)
        diff_dy = dy_p - dy_t
        
        # Norm Calculation (Squared Sum over C, H, W)
        err_h1_sq = np.sum(diff**2, axis=(2,3,4)) + np.sum(diff_dx**2, axis=(2,3,4)) + np.sum(diff_dy**2, axis=(2,3,4))
        tru_h1_sq = np.sum(targets**2, axis=(2,3,4)) + np.sum(dx_t**2, axis=(2,3,4)) + np.sum(dy_t**2, axis=(2,3,4)) + 1e-8
        
        # Mean over N ( sqrt(err) / sqrt(tru) )
        rel_h1_seq = np.mean(np.sqrt(err_h1_sq / tru_h1_sq), axis=0)

        # 存储曲线数据
        all_models_rollout_metrics[name] = {
            "MSE": mse_seq, "Rel_L2": rel_l2_seq, "Rel_H1": rel_h1_seq
        }
        
        # 提取 Checkpoint 表格行
        for idx in checkpoint_indices:
            if idx >= len(mse_seq): continue
            table_rows.append({
                "Model": name,
                "Checkpoint": f"{idx/steps:.1f}T", 
                "Step": idx,
                "MSE": mse_seq[idx],
                "Rel_L2": rel_l2_seq[idx],
                "Rel_H1": rel_h1_seq[idx]
            })

        # 计算 Final Aggregated Metrics (单值摘要)
        # fRMSE: 最后一帧的 RMSE
        f_rmse = np.sqrt(mse_seq[-1])
        # Rel_L2_Avg: 整条曲线的平均值
        mean_rel_l2 = np.mean(rel_l2_seq)
        mean_rel_h1 = np.mean(rel_h1_seq)
        # WLR: 曲线中的最大值 (Worst Case over time)
        wlr = np.max(rel_l2_seq)

        final_agg_metrics[name] = {
            "fRMSE": f_rmse,
            "Rel_L2_Avg": mean_rel_l2,
            "Rel_H1_Avg": mean_rel_h1,
            "WLR": wlr,
            "Time (s)": res.get("Time", 0),
            "Params": res.get("Params", 0)
        }

    # ==========================================================================
    # Part 4: Saving Reports
    # ==========================================================================
    
    # 1. Rollout Curves Plot
    curve_output_dir = os.path.join(config["RESULT_DIR"], "figures", "rollout_curves")
    plot_rollout_metrics_curves(all_models_rollout_metrics, dt_vis, curve_output_dir)
    
    # 2. Checkpoint Table CSV
    if table_rows:
        df_rollout = pd.DataFrame(table_rows)
        cols = ["Model", "Checkpoint", "Step", "MSE", "Rel_L2", "Rel_H1"]
        df_rollout = df_rollout[cols]
        df_rollout.to_csv(os.path.join(config["RESULT_DIR"], "rollout_checkpoint_table.csv"), index=False)

    # 3. Final Detailed Results CSV
    df_final = pd.DataFrame(final_agg_metrics).T
    # 调整列顺序
    desired_cols = ["fRMSE", "WLR", "Rel_L2_Avg", "Rel_H1_Avg", "Time (s)", "Params"]
    existing_cols = [c for c in desired_cols if c in df_final.columns]
    df_final = df_final[existing_cols]
    
    df_final.to_csv(os.path.join(config["RESULT_DIR"], "final_detailed_results.csv"))
    print("\n>>> Final Aggregated Results:\n", df_final)
    
    # 4. Bar Charts
    bar_path = os.path.join(config["RESULT_DIR"], "figures", "bar_charts")
    os.makedirs(bar_path, exist_ok=True)
    for metric_name in df_final.columns:
        plt.figure(figsize=(8, 5))
        names = df_final.index.tolist()
        values = df_final[metric_name].values
        
        palette = sns.color_palette("viridis", len(names))
        # 误差类指标使用 magma 色系 (颜色越深误差越大)
        if metric_name in ["fRMSE", "WLR", "Rel_L2_Avg", "Rel_H1_Avg"]:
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
        "LFO": LFO2D(in_ch=3, out_ch=3, width=68, modes=8, latent_ch=24),
        "FNO": FNO2D(in_ch=3, out_ch=3, modes=4, width=380),            
        "DeepONet": DeepONet2D(CONFIG["NX"] , CONFIG["NY"] , width=648 , in_ch=3, out_ch=3), 
        "UNO": UNO2D(in_ch=3, out_ch=3, width=200, modes=4),           
        "PINO": PINO2D(in_ch=3, out_ch=3, modes=12, width=128),        
        "WNO": WNO2D(in_ch=3, out_ch=3, width=1024),   
        "Mamba": MambaNO2D(in_ch=3, out_ch=3, d_model=528, d_state=96, n_layers=4, H=CONFIG["NY"], W=CONFIG["NX"]), 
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
            # 只有当 Checkpoint 文件夹存在时才尝试补全
            ckpt_path = os.path.join(CONFIG["RESULT_DIR"], "checkpoints", name)
            if os.path.exists(ckpt_path):
                # 核心调用
                ensure_eval_data_exists_2d(model, name, CONFIG, normalizer)
            else:
                print(f"Skipping {name} (No checkpoint found)")

   # 3. 分析流程
    # 确保 GT 存在 (用于画图)
    gt_path = os.path.join(CONFIG["RESULT_DIR"], "ground_truth_vis.npy")
    if not os.path.exists(gt_path):
        u_test_phys, _, _ = get_full_test_data_for_eval(CONFIG, normalizer, num_samples=1)
        np.save(gt_path, u_test_phys.cpu().numpy()) # [1, T, C, H, W]
    
    u_true_vis = np.load(gt_path)

    # 加载所有数据 (包括刚刚生成的 full data)
    loaded_results, loaded_preds_vis, loaded_preds_full, loaded_targets_full = load_experiments_2d(CONFIG)
    
    # 运行分析
    run_analysis_2d(loaded_results, loaded_preds_vis, loaded_preds_full, loaded_targets_full, u_true_vis, CONFIG)
    print(f"\nAll results saved to {CONFIG['RESULT_DIR']}")

# ==============================================================================
# 8. Ablation Study: Rollout Training for Baselines
# ==============================================================================
def train_baseline_roll(model, model_name, train_loader, test_loader, config, normalizer):
    """
    Two-Stage Training for Baselines (Ablation Study):
    1. Pretrain (< 30% Epochs): Flattened One-Step Prediction (Teacher Forcing).
    2. Rollout (>= 30% Epochs): Autoregressive Rollout (No Teacher Forcing).
    """
    model = model.to(config["DEVICE"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["LR"], weight_decay=config["WEIGHT_DECAY"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config["SCHEDULER_STEP"], gamma=config["SCHEDULER_GAMMA"])
    
    metrics_names = ["loss", "MSE", "RMSE", "MAE", "nRMSE", "MaxError", "Rel_L2", "Rel_H1"]
    history = {k: [] for k in metrics_names}
    
    pretrain_epochs = int(config["EPOCHS"] * 0.3)
    print(f"\n>>> Training {model_name} with Rollout Strategy (Switch at Ep {pretrain_epochs})...")
    
    start_time = time.time()
    
    for epoch in range(config["EPOCHS"]):
        model.train()
        total_loss = 0
        is_pretrain = epoch < pretrain_epochs
        
        # Progress bar (optional, matches style)

        for bx, _, bp in train_loader:
            # bx: [B, T, C, H, W], bp: [B, 2]
            bx = bx.to(config["DEVICE"])
            bp = bp.to(config["DEVICE"])
            B, T_seq, C, H, W = bx.shape
            
            optimizer.zero_grad()
            loss = 0.0
            
            if is_pretrain:
                # --- Stage 1: One-step Prediction (Flatten Acceleration) ---
                # Flatten [B, T, ...] -> [B*(T-1), ...] for parallel computation
                # This is computationally equivalent to Teacher Forcing on the whole sequence
                inp = bx[:, :-1].reshape(-1, C, H, W)
                tar = bx[:, 1:].reshape(-1, C, H, W)
                
                # Expand physics params to match flattened batch
                p_flat = bp.unsqueeze(1).repeat(1, T_seq-1, 1).reshape(-1, 2)
                
                pred = model(inp, p_flat)
                loss = F.mse_loss(pred, tar)
                
            else:
                # --- Stage 2: Autoregressive Rollout ---
                # 1. Determine steps
                k_steps = config["ROLLOUT_STEPS"]
                
                # 2. Random Start Point (Ensure we don't go out of bounds)
                # We need to predict t_start+1 to t_start+k_steps
                max_start = T_seq - k_steps - 1
                if max_start < 0: 
                    t_start = 0
                    k_steps = T_seq - 1 # Adjust to max available sequence length
                else:
                    t_start = random.randint(0, max_start)
                
                # 3. Initialize current state
                curr = bx[:, t_start] # [B, C, H, W]
                rollout_loss = 0.0
                
                # 4. Autoregressive Loop
                for k in range(k_steps):
                    # Prediction
                    pred = model(curr, bp)
                    
                    # Target
                    target = bx[:, t_start + k + 1]
                    
                    # Accumulate MSE
                    rollout_loss += F.mse_loss(pred, target)
                    
                    # Update Input (No Teacher Forcing)
                    curr = pred
                
                # Apply Rollout Weight
                loss = (rollout_loss / k_steps) * config["W_ROLL"]

            loss.backward()
            # Gradient Clipping (Essential for Rollout stability)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
            
        scheduler.step()

        # Evaluation
        if (epoch + 1) % 3 == 0:
            val_res = evaluate(model, test_loader, config, normalizer)
            history["loss"].append(total_loss/len(train_loader))
            for k, v in val_res.items(): history[k].append(v)
            print(f"Ep {epoch+1:04d} | Loss: {total_loss:.4e} | L2: {val_res['Rel_L2']:.4e} | H1: {val_res['Rel_H1']:.4e}")

    # End of Training: Generate Visualization Data (Full Rollout)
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
    save_model_results_2d(config, model_name, history, train_time, sum(p.numel() for p in model.parameters()), pred_vis_array, model)
    return history

def train_roll(trained=True):
    """
    Main Entry for Ablation Study: Rollout Training for Baselines.
    """
    print("\n========================================================")
    print(">>> Starting Ablation Study: Rollout Training for Baselines (SWE)")
    print("========================================================")
    
    # 1. Load Data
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
    
    # 2. Define Models (Excluded LFO, specific params for SWE)
    models = {
        "FNO": FNO2D(in_ch=3, out_ch=3, modes=4, width=380),            
        "DeepONet": DeepONet2D(CONFIG["NX"] , CONFIG["NY"] , width=648 , in_ch=3, out_ch=3), 
        "UNO": UNO2D(in_ch=3, out_ch=3, width=200, modes=4),           
        "PINO": PINO2D(in_ch=3, out_ch=3, modes=12, width=128),        
        "WNO": WNO2D(in_ch=3, out_ch=3, width=1024),   
        "Mamba": MambaNO2D(in_ch=3, out_ch=3, d_model=528, d_state=96, n_layers=4, H=CONFIG["NY"], W=CONFIG["NX"]), 
    }
    
    for name, model in models.items():
        print(f"Initialized {name}: {count_parameters(model)} params")
    
    # 3. Execute Training
    if trained:
        for name, model in models.items():
            # Use the new Rollout function
            train_baseline_roll(model, name, train_dl, test_dl, CONFIG, normalizer)
    else:
        # [MODIFIED] 评估补全逻辑
        print("\n>>> Ablation Eval: Checking for missing test data...")
        for name, model in models.items():
            ckpt_path = os.path.join(CONFIG["RESULT_DIR"], "checkpoints", name)
            if os.path.exists(ckpt_path):
                ensure_eval_data_exists_2d(model, name, CONFIG, normalizer)

    # 分析流程
    gt_path = os.path.join(CONFIG["RESULT_DIR"], "ground_truth_vis.npy")
    if os.path.exists(gt_path): u_true_vis = np.load(gt_path)
    else: u_true_vis = None # run_analysis_2d handles None implicitly or regenerates

    loaded_results, loaded_preds_vis, loaded_preds_full, loaded_targets_full = load_experiments_2d(CONFIG)
    run_analysis_2d(loaded_results, loaded_preds_vis, loaded_preds_full, loaded_targets_full, u_true_vis, CONFIG)

if __name__ == "__main__":
    train(trained = False)
    # train_roll(trained = False)

    