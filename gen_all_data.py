import numpy as np
import scipy.io
import os
from scipy.fftpack import fft, ifft, fftfreq, fft2, ifft2
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
import multiprocessing

def run_single_ks_sim(seed, nx, nt, t_max, L_len):
    """
    Independent worker function for one KS simulation sample.
    Re-computes operators locally to avoid pickling overhead.
    """
    np.random.seed(seed)
    
    # 1. Grid & Operators
    kx = 2 * np.pi * fftfreq(nx, d=L_len/nx)
    ky = 2 * np.pi * fftfreq(nx, d=L_len/nx)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    
    K2 = KX**2 + KY**2
    K4 = K2**2
    # Linear Operator: L = k^2 - k^4
    L_op = K2 - K4 
    
    # De-aliasing Mask (2/3 Rule)
    k_max = np.max(np.abs(kx))
    dealias_mask = (np.abs(KX) < (2./3.)*k_max) * (np.abs(KY) < (2./3.)*k_max)

    # 2. Time Stepping Setup
    # [Optimization] IFRK4 is stable. 
    # dt=0.025 is sufficient for N=128, L=100. (conservative limit is ~0.05)
    record_dt = t_max / nt
    target_sim_dt = 2.5e-2 
    n_substeps = int(np.ceil(record_dt / target_sim_dt))
    dt = record_dt / n_substeps
    
    # Integrating Factors
    E = np.exp(L_op * dt)
    E_half = np.exp(L_op * dt / 2.0)

    # 3. Initial Condition
    # Gaussian Random Field
    alpha, tau = 2.5, 3.0
    sqrt_eig = (4 * np.pi**2 * K2 + tau**2)**(-alpha/2.0)
    sqrt_eig[0,0] = 0.0
    xi = np.random.randn(nx, nx) + 1j * np.random.randn(nx, nx)
    u0 = np.real(ifft2(sqrt_eig * xi))
    
    u0 = (u0 - u0.mean()) / (u0.std() + 1e-8) # Normalize
    u_hat = fft2(u0)
    u_hat[0,0] = 0 
    
    # Helper for Nonlinear Term: N(u) = -0.5 * |grad u|^2
    def compute_N(uh):
        uh_masked = uh * dealias_mask 
        ux = np.real(ifft2(1j * KX * uh_masked))
        uy = np.real(ifft2(1j * KY * uh_masked))
        nl_phys = -0.5 * (ux**2 + uy**2)
        return fft2(nl_phys) * dealias_mask

    # Burn-in (Fast Semi-Implicit)
    lhs = 1.0 - (dt/2.0) * L_op
    rhs = 1.0 + (dt/2.0) * L_op
    for _ in range(200): # 200 steps is enough for burn-in
        nl = compute_N(u_hat)
        u_hat = (rhs * u_hat + dt * nl) / lhs
        u_hat[0,0] = 0
    
    # Main Loop (IFRK4)
    traj = [np.real(ifft2(u_hat))]
    
    for t in range(nt):
        for _ in range(n_substeps):
            A = dt * compute_N(u_hat)
            B = dt * compute_N(E_half * (u_hat + A/2.0))
            C = dt * compute_N(E_half * u_hat + B/2.0)
            D = dt * compute_N(E * u_hat + E_half * C)
            
            u_hat = E * u_hat + (1.0/6.0) * (E * A + 2.0 * E_half * (B + C) + D)
            u_hat[0,0] = 0
            
            # Fast fail check
            if np.isnan(u_hat[0,1]):
                return None # Signal failure
        
        traj.append(np.real(ifft2(u_hat)))
    
    return np.stack(traj, axis=-1).astype(np.float32)

# ==========================================
# NS 2D 独立 Worker (用于多进程并行)
# ==========================================
def run_single_ns_worker(seed, nx, nt, Re, t_step):
    """
    Navier-Stokes 2D 的独立仿真单元
    Re: 雷诺数
    t_step: 记录数据的时间间隔 (物理时间)
    """
    np.random.seed(seed)
    
    # 物理参数
    nu = 1.0/Re
    ny = nx
    L = 1.0
    
    # 时间步设置
    # sim_dt 需要足够小以满足 CFL 条件和精度
    # Re 越大，流动越剧烈，通常需要更小的时间步，这里取保守值 1e-3
    sim_dt = 1e-3
    record_steps = int(t_step / sim_dt)
    
    # 网格
    x = np.linspace(0, L, nx, endpoint=False)
    y = np.linspace(0, L, ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')
    
    # 波数
    kx = 2 * np.pi * fftfreq(nx, d=L/nx)
    ky = 2 * np.pi * fftfreq(ny, d=L/ny)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    K2[0,0] = 1e-10 # 防止除零
    
    # 强迫项 (Forcing) - 确定性
    f_real = 0.1 * (np.sin(2*np.pi*(X+Y)) + np.cos(2*np.pi*(X+Y)))
    f_hat = fft2(f_real)
    
    # 初始条件: 高斯随机场
    # 这里内联简单的 GRF 生成以避免依赖 self
    alpha = 2.5
    tau = 3.0
    sqrt_eig = (4 * np.pi**2 * K2 + tau**2)**(-alpha/2.0)
    sqrt_eig[0,0] = 0.0
    xi = np.random.randn(nx, nx) + 1j * np.random.randn(nx, nx)
    w0 = np.real(ifft2(sqrt_eig * xi))
    
    w_hat = fft2(w0)
    
    # 记录轨迹
    traj = [w0]
    
    # 预计算 Crank-Nicolson 因子
    factor = 0.5 * nu * K2 * sim_dt
    num = 1.0 - factor
    denom = 1.0 + factor
    
    # 主循环
    for t in range(nt):
        for _ in range(record_steps):
            # 1. 求解流函数 psi_hat = w_hat / K2
            psi_hat = w_hat / K2
            
            # 2. 计算速度 (谱空间)
            # u = psi_y -> iky * psi
            # v = -psi_x -> -ikx * psi
            u_hat = 1j * KY * psi_hat
            v_hat = -1j * KX * psi_hat
            
            # 3. 转回物理空间计算非线性项 (Advection)
            u = np.real(ifft2(u_hat))
            v = np.real(ifft2(v_hat))
            
            w_x = np.real(ifft2(1j * KX * w_hat))
            w_y = np.real(ifft2(1j * KY * w_hat))
            
            # Advection = u * w_x + v * w_y
            advection = u * w_x + v * w_y
            advection_hat = fft2(advection)
            
            # 4. Crank-Nicolson Update
            # RHS = (1 - factor)*w_old - dt*Adv + dt*f
            rhs = num * w_hat - sim_dt * advection_hat + sim_dt * f_hat
            w_hat = rhs / denom
        
        # 记录当前帧
        traj.append(np.real(ifft2(w_hat)))
    
    # 堆叠并转为 float32
    return np.stack(traj, axis=-1).astype(np.float32)

# ==========================================
# 独立 Worker 函数 (用于多进程并行)
# ==========================================
def run_single_cgl_worker(seed, nx, nt, t_max):
    """CGL 2D 的独立仿真单元"""
    np.random.seed(seed)
    
    # 参数配置
    L_len = 20.0 * np.pi
    b = 2.0
    c = -2.0
    
    # 空间网格
    kx = 2 * np.pi * fftfreq(nx, d=L_len/nx)
    ky = 2 * np.pi * fftfreq(nx, d=L_len/nx)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    
    # 去混叠掩码 (2/3 规则)
    k_max = np.max(np.abs(kx))
    dealias_mask = (np.abs(KX) < (2./3.)*k_max) * (np.abs(KY) < (2./3.)*k_max)

    # 线性算子
    L_op = 1.0 - (1.0 + 1j * b) * K2
    
    # 时间步设置
    record_dt = t_max / nt
    target_sim_dt = 1e-3
    n_substeps = int(np.ceil(record_dt / target_sim_dt))
    dt = record_dt / n_substeps
    
    # 积分算子
    E = np.exp(L_op * dt)
    E_half = np.exp(L_op * dt / 2.0)
    
    # 初始条件
    noise = (np.random.randn(nx, nx) + 1j * np.random.randn(nx, nx))
    A0 = 0.1 * noise
    A_hat = fft2(A0)
    
    # 非线性项辅助函数
    def compute_N(Ah):
        A_phys = ifft2(Ah)
        nl = -(1.0 + 1j * c) * (np.abs(A_phys)**2) * A_phys
        return fft2(nl) * dealias_mask
    
    # Burn-in (预热 5.0s)
    burn_in_steps = int(5.0 / dt)
    for _ in range(burn_in_steps):
        k1 = dt * compute_N(A_hat)
        k2 = dt * compute_N(E_half * (A_hat + k1/2.0))
        k3 = dt * compute_N(E_half * A_hat + k2/2.0)
        k4 = dt * compute_N(E * A_hat + E_half * k3)
        A_hat = E * A_hat + (1.0/6.0) * (E * k1 + 2*E_half*(k2 + k3) + k4)

    # 主循环
    traj = []
    # 记录 t=0
    A_rec = ifft2(A_hat)
    traj.append(np.stack([np.real(A_rec), np.imag(A_rec)], axis=0))

    for t in range(nt):
        for _ in range(n_substeps):
            k1 = dt * compute_N(A_hat)
            k2 = dt * compute_N(E_half * (A_hat + k1/2.0))
            k3 = dt * compute_N(E_half * A_hat + k2/2.0)
            k4 = dt * compute_N(E * A_hat + E_half * k3)
            A_hat = E * A_hat + (1.0/6.0) * (E * k1 + 2*E_half*(k2 + k3) + k4)
        
        A_rec = ifft2(A_hat)
        traj.append(np.stack([np.real(A_rec), np.imag(A_rec)], axis=0))
    
    # 返回 float32 节省传输带宽
    return np.stack(traj, axis=0).astype(np.float32)

class PDEGenerator:
    """
    A unified generator for Scientific ML benchmarks using Pseudo-Spectral Methods.
    Reproduces datasets similar to FNO, PDEBench, and standard physics literature.
    """
    def __init__(self, save_dir='generated_data'):
        self.save_dir = save_dir
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        print(f"Data will be saved to: {os.path.abspath(self.save_dir)}")

    def _save(self, name, data_dict):
        # [修改] 保存前强制检查 NaN 并转换为 float32 减小体积和避免精度冲突
        clean_dict = {}
        for k, v in data_dict.items():
            if isinstance(v, np.ndarray):
                if np.isnan(v).any() or np.isinf(v).any():
                    print(f"!!! WARNING: Found NaN/Inf in generated data for {k}. Replacing with zeros.")
                    v = np.nan_to_num(v)
                clean_dict[k] = v.astype(np.float32) # 强制 float32
            else:
                clean_dict[k] = v
        
        path = os.path.join(self.save_dir, f'{name}.mat')
        scipy.io.savemat(path, clean_dict, do_compression=True)
        print(f"Saved {name} to {path}")

    # (ACC)=========================================================================
    # 1. 1D Viscous Burgers Equation
    # Method: Pseudo-Spectral with Crank-Nicolson (Linear) + Adams-Bashforth (Non-linear)
    # =========================================================================
    def generate_burgers(self, n_samples=100, nx=1024, nt=100, t_max=1.0, nu=0.01):
        print(f"\n[1/5] Generating Burgers Equation (nu={nu})...")
        x = np.linspace(0, 2*np.pi, nx, endpoint=False)
        dt = t_max / nt
        
        # Wave numbers
        k = fftfreq(nx, d=2*np.pi/nx) * 2*np.pi
        k2 = k**2
        
        # Precompute Crank-Nicolson operators
        # Eq: u_t + 0.5(u^2)_x = nu * u_xx
        # In Fourier: (1 + 0.5*nu*k2*dt) u_hat_new = (1 - 0.5*nu*k2*dt) u_hat - dt * nonlinear
        # Nonlinear term handled explicitly (Euler or AB2)
        
        data_u = []
        
        for _ in tqdm(range(n_samples)):
            # Initial Condition: Gaussian Random Field
            u0 = self._gaussian_random_field_1d(nx)
            
            u = u0.copy()
            u_hat = fft(u)
            
            traj = [u]
            
            for t in range(nt):
                u_hat_old = u_hat.copy()
                
                # Pseudo-Spectral derivative of u^2
                u_phys = np.real(ifft(u_hat))
                u2_hat = fft(0.5 * u_phys**2)
                derivative_term = 1j * k * u2_hat
                
                # Semi-Implicit Step (Crank-Nicolson for diffusion, Explicit for advection)
                # (1 + dt*nu/2 * k^2) * u_new = (1 - dt*nu/2 * k^2) * u_old - dt * (u u_x)_hat
                denom = 1 + 0.5 * nu * k2 * dt
                num = 1 - 0.5 * nu * k2 * dt
                
                u_hat = (num * u_hat - dt * derivative_term) / denom
                
                traj.append(np.real(ifft(u_hat)))
                
            data_u.append(np.stack(traj, axis=1)) # [x, t]
            
        self._save('Burgers_1D', {'u': np.array(data_u), 'x': x, 't': np.linspace(0, t_max, nt+1)})

    # =========================================================================
    # 2. 1D KdV Equation (Solitons)
    # Method: Integrating Factor RK4 (Stable and accurate for solitons)
    # Equation: u_t + 6uu_x + delta^2 u_xxx = 0
    # =========================================================================
    # def generate_kdv(self, n_samples=50, nx=512, nt=200, t_max=2.0, delta=0.0025):
    #     print(f"\n[2/5] Generating KdV Equation (2-Soliton collision, IFRK4)...")
    #     L_len = 2.0
    #     x = np.linspace(0, L_len, nx, endpoint=False)
    #     dt = t_max / nt
        
    #     k = 2 * np.pi * fftfreq(nx, d=L_len/nx)
    #     # Linear operator L: u_t = L(u) + N(u)
    #     # u_t = -delta^2 u_xxx - 6uu_x
    #     # L = -delta^2 * (ik)^3 = i * delta^2 * k^3
    #     L_op = 1j * (delta**2) * k**3
        
    #     # Integrating Factor Operators for RK4
    #     # v = exp(-Lt) * u
    #     E = np.exp(L_op * dt)
    #     E_half = np.exp(L_op * dt / 2)
        
    #     data_u = []
        
    #     for _ in tqdm(range(n_samples)):
    #         # IC: Two solitons
    #         # Standard Soliton: u(x,t) = c/2 * sech^2( sqrt(c)/2 * (x - ct - x0) )
    #         # Width scaling relation: width propto delta / sqrt(c)
    #         c1, c2 = np.random.uniform(100, 140), np.random.uniform(40, 80)
    #         x1, x2 = np.random.uniform(0.2, 0.4), np.random.uniform(0.6, 0.8)
            
    #         def soliton(x, c, x0):
    #             # Adjusted width to match dispersion delta
    #             width = np.sqrt(delta) * 12.0 / np.sqrt(c) 
    #             return 0.5 * c * (1/np.cosh((x - x0)/width))**2

    #         u = soliton(x, c1, x1) + soliton(x, c2, x2)
    #         u_hat = fft(u)
            
    #         traj = [u]
            
    #         # Integrating Factor RK4 Stepper
    #         # N(u) = -6 u u_x = -3 (u^2)_x => Fourier: -3 * ik * fft(u^2)
    #         def compute_N(uh):
    #             u_phys = np.real(ifft(uh))
    #             return -3j * k * fft(u_phys**2)

    #         for t in range(nt):
    #             # RK4 slopes in transformed variables
    #             # k1
    #             A = dt * compute_N(u_hat)
                
    #             # k2
    #             # u at t+dt/2 is estimated as: E_half * (u_hat + A/2)
    #             B = dt * compute_N(E_half * (u_hat + A/2.0))
                
    #             # k3
    #             C = dt * compute_N(E_half * u_hat + B/2.0)
                
    #             # k4
    #             # u at t+dt is: E * u_hat + E_half * C
    #             D = dt * compute_N(E * u_hat + E_half * C)
                
    #             # Update
    #             u_hat = E * u_hat + (1.0/6.0) * (E * A + 2 * E_half * (B + C) + D)
                
    #             traj.append(np.real(ifft(u_hat)))
                
    #         data_u.append(np.stack(traj, axis=1))
            
    #     self._save('KdV_1D', {'u': np.array(data_u), 'x': x, 't': np.linspace(0, t_max, nt+1)})

    # =========================================================================
    # 2. 1D Allen-Cahn Equation
    # Method: Integrating Factor RK4 (Handling Stiff Diffusion + Reaction)
    # Equation: u_t - epsilon*u_xx + gamma*(u^3 - u) = 0
    # Rearranged: u_t = epsilon*u_xx - gamma*(u^3 - u)
    # Characteristics: Sharp interfaces, Phase separation
    # =========================================================================
    def generate_allen_cahn(self, n_samples=100, nx=1024, nt=100, t_max=1.0):
        """
        Generates 1D Allen-Cahn data.
        Parameters: epsilon=1e-4, gamma=5.0
        Domain: x in [0, 1.0]
        """
        # Hardcoded technical specs
        epsilon = 1e-4
        gamma = 5.0
        
        print(f"\n[2/5] Generating Allen-Cahn (eps={epsilon}, gamma={gamma})...")
        
        # Domain [0, 1.0]
        L_len = 1.0
        x = np.linspace(0, L_len, nx, endpoint=False)
        
        # Time Stepping Setup
        # record_dt: Interval between saved frames
        # sim_dt: Internal integration step (must be small for stability)
        record_dt = t_max / nt
        target_sim_dt = 1e-4 # Critical for resolving steep interfaces with eps=1e-4
        n_substeps = int(np.ceil(record_dt / target_sim_dt))
        dt = record_dt / n_substeps
        
        # Wavenumbers for domain [0, 1]
        k = 2 * np.pi * fftfreq(nx, d=L_len/nx)
        k2 = k**2
        
        # Linear Operator L = epsilon * d^2/dx^2 -> -epsilon * k^2
        L_op = -epsilon * k2
        
        # Integrating Factor Operators for RK4
        E = np.exp(L_op * dt)
        E_half = np.exp(L_op * dt / 2.0)
        
        data_u = []
        
        for _ in tqdm(range(n_samples)):
            # IC: Gaussian Random Field
            u = self._gaussian_random_field_1d(nx)
            u_hat = fft(u)
            
            traj = [u]
            
            # Non-linear term N(u)
            # PDE: u_t = L(u) - gamma*(u^3 - u)
            # So N(u) = gamma * (u - u^3)
            def compute_N(uh):
                u_phys = np.real(ifft(uh))
                nl_phys = gamma * (u_phys - u_phys**3)
                return fft(nl_phys)

            for t in range(nt):
                # Sub-stepping loop
                for _ in range(n_substeps):
                    # IFRK4 Stepper
                    A = dt * compute_N(u_hat)
                    B = dt * compute_N(E_half * (u_hat + A/2.0))
                    C = dt * compute_N(E_half * u_hat + B/2.0)
                    D = dt * compute_N(E * u_hat + E_half * C)
                    
                    u_hat = E * u_hat + (1.0/6.0) * (E * A + 2 * E_half * (B + C) + D)
                
                # Record frame
                traj.append(np.real(ifft(u_hat)))
            
            # Output Shape Requirement: [T_steps, Spatial_Points]
            # traj is list of (nx,) arrays. np.stack(traj, axis=0) -> (nt+1, nx)
            data_u.append(np.stack(traj, axis=0))
            
        # Final save: data_u will be stacked to [N_samples, T_steps, Spatial_Points]
        self._save('AllenCahn_1D', {'u': np.array(data_u), 'x': x, 't': np.linspace(0, t_max, nt+1)})

    # =========================================================================
    # [旗舰版] 2. 1D Nonlinear Schrodinger Equation (NLS) - Integrable Turbulence
    # -------------------------------------------------------------------------
    # 理论保证：
    # 1. 高波峰 (High Peak): 基于 Peregrine Soliton 理论，Modulation Instability
    #    会导致波峰达到背景振幅的 3 倍。我们设定背景为 1.0，因此波峰将集中在 3.0 左右。
    # 2. 高频/高难度 (High Freq/Complexity): 通过扩大域 (16pi) 并使用随机相位噪声，
    #    我们处于 "Integrable Turbulence" (可积湍流) 区域。这意味着域内会同时存在
    #    数十个随机生成的波包，相互碰撞、融合，视觉复杂度和 KS 方程几乎一致。
    # -------------------------------------------------------------------------
    def generate_nls(self, n_samples=1000, nx=2048, nt=100, t_max=15.0):
        # [修改] 关键修改: 
        # 1. 域长度 L=64pi (约201.0)，大域产生湍流，提供 KS 般的高频密集度
        # 2. 增加子步数 sub_steps=10，保证高频模式下的数值稳定性
        L_len = 64.0 * np.pi 
        print(f"\n[2/5] Generating NLS (High-Challenge/Turbulence, L={L_len:.1f}, Peak~3+)...")
        
        x = np.linspace(0, L_len, nx, endpoint=False)
        
        # 记录的时间步长
        dt_record = t_max / nt
        
        # 内部模拟使用更小的步长以保证 split-step 的精度
        n_substeps = 10
        dt = dt_record / n_substeps
        
        # 波数 k
        k = 2 * np.pi * fftfreq(nx, d=L_len/nx)
        k2 = k**2
        
        # Split-Step 线性算子 (作用于 dt)
        linear_propagator_half = np.exp(-1j * k2 * dt / 2.0 * 0.5)
        
        data_u = []
        
        for _ in tqdm(range(n_samples)):
            # [修改] 初始条件调优
            # 1. Base=1.1 -> 理论最大峰值 3.3 (满足 > 3 的要求)
            # 2. alpha=1.0 -> 引入更多高频噪声 (KS 的粗糙感)
            base_amp = 1.1
            noise = self._gaussian_random_field_1d(nx, alpha=1.0, tau=1.0)
            noise = noise / np.std(noise)
            
            # 初始场：强背景 + 宽带噪声 (10% 扰动)
            u = base_amp * (1.0 + 0.1 * noise)
            
            u_hat = fft(u)
            traj = [u]
            
            for t in range(nt):
                # 使用子步进行精细演化
                for _ in range(n_substeps):
                    # Step 1: Linear Half-Step
                    u_hat = u_hat * linear_propagator_half
                    
                    # Step 2: Nonlinear Full-Step
                    u_phys = ifft(u_hat)
                    nonlinear_phase = 1j * (np.abs(u_phys)**2) * dt
                    u_phys = u_phys * np.exp(nonlinear_phase)
                    
                    # Step 3: Linear Half-Step
                    u_hat = fft(u_phys) * linear_propagator_half
                
                # 仅保存记录点
                traj.append(ifft(u_hat))
            
            data_u.append(np.stack(traj, axis=1))
            
        self._save('NLS_1D', {'u': np.array(data_u), 'x': x, 't': np.linspace(0, t_max, nt+1)})

    # (ACC)=========================================================================
    # 3. 1D KS (Kuramoto-Sivashinsky) Equation
    # Method: Integrating Factor RK4 with sub-stepping
    # =========================================================================
    def generate_ks(self, n_samples=50, nx=1024, nt=500, t_max=10.0, L_len=64.0):
        print(f"\n[3/5] Generating KS Equation (IFRK4 with sub-stepping)...")
        x = np.linspace(0, L_len, nx, endpoint=False)
        record_dt = t_max / nt
        
        # Use sub-steps for stability/accuracy (KS is stiff)
        n_substeps = 4
        dt = record_dt / n_substeps
        
        k = 2 * np.pi * fftfreq(nx, d=L_len/nx)
        # Equation: u_t + u_xx + u_xxxx + u u_x = 0
        # u_t = -u_xx - u_xxxx - u u_x
        # Linear L = k^2 - k^4
        L_op = k**2 - k**4 
        
        # Integrating Factor Operators
        E = np.exp(L_op * dt)
        E_half = np.exp(L_op * dt / 2)
        
        data_u = []
        
        for _ in tqdm(range(n_samples)):
            # Random IC
            u = np.random.randn(nx)
            u_hat = fft(u)
            
            # Helper for Nonlinear term: N(u) = -u u_x = -0.5 (u^2)_x
            def compute_N(uh):
                u_phys = np.real(ifft(uh))
                return -0.5j * k * fft(u_phys**2)
            
            # Spin up to remove initial noise (burn-in)
            # Using simple Semi-Implicit for burn-in speed
            burn_in_steps = 2000
            lhs = 1.0 - (dt/2.0) * L_op
            rhs = 1.0 + (dt/2.0) * L_op
            for _ in range(burn_in_steps):
                nl = compute_N(u_hat)
                u_hat = (rhs * u_hat + dt * nl) / lhs
            
            # Main Loop
            traj = [np.real(ifft(u_hat))]
            
            for t in range(nt):
                for _ in range(n_substeps):
                    # IFRK4 Step
                    A = dt * compute_N(u_hat)
                    B = dt * compute_N(E_half * (u_hat + A/2.0))
                    C = dt * compute_N(E_half * u_hat + B/2.0)
                    D = dt * compute_N(E * u_hat + E_half * C)
                    
                    u_hat = E * u_hat + (1.0/6.0) * (E * A + 2 * E_half * (B + C) + D)
                
                traj.append(np.real(ifft(u_hat)))
                
            data_u.append(np.stack(traj, axis=1))
            
        self._save('KS_1D', {'u': np.array(data_u), 'x': x, 't': np.linspace(0, t_max, nt+1)})



    # (ACC)=========================================================================
    # 4. 2D Navier-Stokes (Vorticity Form)
    # Method: Crank-Nicolson for Viscous, Pseudo-Spectral for Advection
    # Corresponds to FNO paper setup
    # =========================================================================
    # def generate_ns_2d(self, n_samples=20, nx=64, nt=50, Re=1000, t_step=1.0):
    #     """
    #     Generates 2D Navier-Stokes data. 
    #     Note: This is computationally heavier. Default samples set low.
    #     Re=1000 (nu=1e-3). Time step is recording step (simulation dt is smaller).
    #     """
    #     print(f"\n[4/5] Generating Navier-Stokes 2D (Re={Re})...")
    #     nu = 1/Re
    #     ny = nx
    #     L = 1.0
        
    #     # Simulation parameters
    #     sim_dt = 1e-3
    #     record_steps = int(t_step / sim_dt)
        
    #     # Grid
    #     x = np.linspace(0, L, nx, endpoint=False)
    #     y = np.linspace(0, L, ny, endpoint=False)
    #     X, Y = np.meshgrid(x, y, indexing='ij')
        
    #     # Wavenumbers
    #     kx = 2 * np.pi * fftfreq(nx, d=L/nx)
    #     ky = 2 * np.pi * fftfreq(ny, d=L/ny)
    #     KX, KY = np.meshgrid(kx, ky, indexing='ij')
    #     K2 = KX**2 + KY**2
    #     K2[0,0] = 1e-10 # Avoid division by zero
        
    #     # Forcing (Deterministic, standard benchmark forcing)
    #     # f(x,y) = 0.1 * (sin(2pi(x+y)) + cos(2pi(x+y)))
    #     f_real = 0.1 * (np.sin(2*np.pi*(X+Y)) + np.cos(2*np.pi*(X+Y)))
    #     f_hat = fft2(f_real)
        
    #     data_w = [] # Vorticity
        
    #     for _ in tqdm(range(n_samples)):
    #         # Initial Condition: Random Gaussian field
    #         w0 = self._gaussian_random_field_2d(nx)
    #         w_hat = fft2(w0)
            
    #         traj = [w0]
            
    #         # Solver Loop
    #         for t in range(nt):
    #             for sub_step in range(record_steps):
    #                 # Compute Stream Function psi: -Lap(psi) = w  => psi_hat = w_hat / K2
    #                 psi_hat = w_hat / K2
                    
    #                 # Velocity in Fourier: u = psi_y, v = -psi_x
    #                 # u_hat = i ky psi_hat, v_hat = -i kx psi_hat
    #                 u_hat = 1j * KY * psi_hat
    #                 v_hat = -1j * KX * psi_hat
                    
    #                 # Compute advection (u*w_x + v*w_y) in Real Space
    #                 u = np.real(ifft2(u_hat))
    #                 v = np.real(ifft2(v_hat))
                    
    #                 w_x = np.real(ifft2(1j * KX * w_hat))
    #                 w_y = np.real(ifft2(1j * KY * w_hat))
                    
    #                 advection = u * w_x + v * w_y
    #                 advection_hat = fft2(advection)
                    
    #                 # Crank-Nicolson Update
    #                 # (1 + 0.5*nu*K2*dt) w_new = (1 - 0.5*nu*K2*dt) w_old - dt*Advection + dt*f
    #                 factor = 0.5 * nu * K2 * sim_dt
    #                 num = 1.0 - factor
    #                 denom = 1.0 + factor
                    
    #                 rhs = num * w_hat - sim_dt * advection_hat + sim_dt * f_hat
    #                 w_hat = rhs / denom
                
    #             traj.append(np.real(ifft2(w_hat)))
            
    #         data_w.append(np.stack(traj, axis=-1)) # [x, y, t]
            
    #     self._save('NavierStokes_2D', {'w': np.array(data_w), 't': np.linspace(0, nt*t_step, nt+1)})
    def generate_ns_2d(self, Re_list=[100, 1000, 10000], n_samples_per_re=1000, nx=64, nt=20, t_step=1.0):
        """
        生成 2D Navier-Stokes 数据，支持多个 Reynolds 数。
        每个 Re 独立保存为一个 .mat 文件以节省内存。
        """
        import multiprocessing
        
        # 计算核心数，预留一点给系统
        num_cores = max(1, multiprocessing.cpu_count() - 2)
        print(f"\n[4/5] Generating Navier-Stokes 2D (Multi-Re: {Re_list})")
        print(f"      Compute: {num_cores} workers (Parallel CPU)")
        
        # 遍历每个雷诺数工况
        for Re in Re_list:
            print(f"\n   >>> Processing Re={Re} ...")
            
            data_w = []
            seeds = np.random.randint(0, 1000000, size=n_samples_per_re)
            
            # 并行计算当前 Re 的所有样本
            with ProcessPoolExecutor(max_workers=num_cores) as executor:
                futures = [
                    executor.submit(run_single_ns_worker, seed, nx, nt, Re, t_step)
                    for seed in seeds
                ]
                
                # 使用 tqdm 显示进度
                for future in tqdm(futures, total=n_samples_per_re, desc=f"Re={Re}"):
                    try:
                        res = future.result()
                        data_w.append(res)
                    except Exception as e:
                        print(f"Error: {e}")

            if not data_w:
                print(f"   [Warning] No data generated for Re={Re}")
                continue

            # 堆叠数据: [N_samples, H, W, T]
            print(f"   Stacking data for Re={Re}...")
            final_w = np.stack(data_w, axis=0)
            
            # 构造保存字典
            save_dict = {
                'w': final_w,
                't': np.linspace(0, nt*t_step, nt+1),
                'nx': nx,
                'Re': Re,
                'visc': 1.0/Re
            }
            
            # 立即保存并释放内存
            filename = f"NavierStokes_2D_Re{Re}" # _save 会自动添加 .mat
            self._save(filename, save_dict)
            
            # 手动清理内存
            del data_w
            del final_w
            print(f"   [Done] Saved {filename}.mat")

    # =========================================================================
    # 7. 2D Shallow Water Equations (SWE)
    # Equations:
    #   h_t + div(h u) = 0
    #   u_t + (u.grad)u + g grad(h) = 0
    # =========================================================================
    def generate_swe_2d(self, n_samples=1000, nx=64, nt=20, t_max=2.0):
        print(f"\n[7/7] Generating Shallow Water Equations 2D (Rotational Form)...")
        # Parameters
        g = 1.0
        H0 = 1.0
        L_len = 2.0 * np.pi
        
        # Grid
        # x = np.linspace(0, L_len, nx, endpoint=False) # Not strictly needed for calculation
        
        # Wavenumbers
        kx = 2 * np.pi * fftfreq(nx, d=L_len/nx)
        ky = 2 * np.pi * fftfreq(nx, d=L_len/nx)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        
        # Dealiasing mask (2/3 rule)
        k_max = np.max(np.abs(kx))
        dealias_mask = (np.abs(KX) < (2./3.)*k_max) * (np.abs(KY) < (2./3.)*k_max)
        
        # Time Stepping
        record_dt = t_max / nt
        sim_dt = 5e-3 # Conservative for stability
        n_substeps = int(np.ceil(record_dt / sim_dt))
        dt = record_dt / n_substeps
        
        data_all = []
        
        for _ in tqdm(range(n_samples)):
            # Initial Condition: h = H0 + noise, u=0, v=0
            h_noise = self._gaussian_random_field_2d(nx, alpha=2.5, tau=3.0)
            # Normalize noise to small perturbation
            h_noise = h_noise / (np.std(h_noise) + 1e-8)
            h0 = H0 + 0.1 * h_noise 
            u0 = np.zeros((nx, nx))
            v0 = np.zeros((nx, nx))
            
            # Spectral Init
            h_hat = fft2(h0) * dealias_mask
            u_hat = fft2(u0) * dealias_mask
            v_hat = fft2(v0) * dealias_mask
            
            # Store initial state in Physical space
            traj = [np.stack([np.real(ifft2(h_hat)), 
                              np.real(ifft2(u_hat)), 
                              np.real(ifft2(v_hat))], axis=0)]
            
            # RHS Function (Rotational Form)
            def get_rhs(hh, uh, vh):
                # 1. Compute Omega and Gradients needed in spectral
                # Vorticity: w = v_x - u_y -> ikx*vh - iky*uh
                w_hat = 1j * KX * vh - 1j * KY * uh
                
                # 2. Transform to Physical
                h_p = np.real(ifft2(hh))
                u_p = np.real(ifft2(uh))
                v_p = np.real(ifft2(vh))
                w_p = np.real(ifft2(w_hat))
                
                # 3. Compute Nonlinear products
                # Fluxes for continuity
                hu = h_p * u_p
                hv = h_p * v_p
                
                # Kinetic Energy
                KE = 0.5 * (u_p**2 + v_p**2)
                
                # Rotational Advection Terms
                # u_t term: v*w
                # v_t term: -u*w
                adv_u = v_p * w_p
                adv_v = -u_p * w_p
                
                # 4. Transform back to Spectral
                hu_hat = fft2(hu)
                hv_hat = fft2(hv)
                KE_hat = fft2(KE)
                adv_u_hat = fft2(adv_u)
                adv_v_hat = fft2(adv_v)
                
                # 5. Assemble RHS
                # h_t = -div(hu) = -(hu)_x - (hv)_y
                dh = -1j * KX * hu_hat - 1j * KY * hv_hat
                
                # u_t = v*w - KE_x - g*h_x
                du = adv_u_hat - 1j * KX * KE_hat - g * 1j * KX * hh
                
                # v_t = -u*w - KE_y - g*h_y
                dv = adv_v_hat - 1j * KY * KE_hat - g * 1j * KY * hh
                
                return dh * dealias_mask, du * dealias_mask, dv * dealias_mask

            # RK4 Loop
            for t in range(nt):
                for _ in range(n_substeps):
                    k1h, k1u, k1v = get_rhs(h_hat, u_hat, v_hat)
                    
                    k2h, k2u, k2v = get_rhs(h_hat + 0.5*dt*k1h,
                                            u_hat + 0.5*dt*k1u,
                                            v_hat + 0.5*dt*k1v)
                                            
                    k3h, k3u, k3v = get_rhs(h_hat + 0.5*dt*k2h,
                                            u_hat + 0.5*dt*k2u,
                                            v_hat + 0.5*dt*k2v)
                                            
                    k4h, k4u, k4v = get_rhs(h_hat + dt*k3h,
                                            u_hat + dt*k3u,
                                            v_hat + dt*k3v)
                    
                    h_hat = h_hat + (dt/6.0)*(k1h + 2*k2h + 2*k3h + k4h)
                    u_hat = u_hat + (dt/6.0)*(k1u + 2*k2u + 2*k3u + k4u)
                    v_hat = v_hat + (dt/6.0)*(k1v + 2*k2v + 2*k3v + k4v)
                
                # Record
                h_rec = np.real(ifft2(h_hat))
                u_rec = np.real(ifft2(u_hat))
                v_rec = np.real(ifft2(v_hat))
                traj.append(np.stack([h_rec, u_rec, v_rec], axis=0))
            
            data_all.append(np.stack(traj, axis=0))
            
        self._save('SWE_2D', {'data': np.array(data_all).astype(np.float32), 'dt': t_max/nt})
    

    # =========================================================================
    # 5. 2D Gray-Scott Reaction Diffusion
    # Method: Finite Difference Laplacian + Euler Step (Standard for Pattern Formation)
    # =========================================================================
    def generate_grayscott(self, n_samples=10, nx=128, nt=200):
        print(f"\n[5/5] Generating Gray-Scott 2D (Pattern Formation)...")
        Du, Dv = 0.16, 0.08
        F, k = 0.055, 0.062
        dt = 1.0
        
        data_u = []
        
        def laplacian(Z):
            return (np.roll(Z, 1, axis=0) + np.roll(Z, -1, axis=0) +
                    np.roll(Z, 1, axis=1) + np.roll(Z, -1, axis=1) - 4*Z)
        
        for _ in tqdm(range(n_samples)):
            u = np.ones((nx, nx))
            v = np.zeros((nx, nx))
            
            # Start disturbance in center
            r = 10
            cx, cy = nx//2, nx//2
            u[cx-r:cx+r, cy-r:cy+r] = 0.50
            v[cx-r:cx+r, cy-r:cy+r] = 0.25
            
            # Noise
            u += np.random.normal(0, 0.02, (nx, nx))
            v += np.random.normal(0, 0.02, (nx, nx))
            
            traj = [u.copy()]
            
            # Skip initial transient
            for _ in range(200):
                lu = laplacian(u)
                lv = laplacian(v)
                uvv = u*v*v
                u += (Du*lu - uvv + F*(1-u)) * dt
                v += (Dv*lv + uvv - (F+k)*v) * dt
            
            # Record
            for t in range(nt):
                for _ in range(10): # Sub-steps
                    lu = laplacian(u)
                    lv = laplacian(v)
                    uvv = u*v*v
                    u += (Du*lu - uvv + F*(1-u)) * dt
                    v += (Dv*lv + uvv - (F+k)*v) * dt
                traj.append(u.copy())
                
            data_u.append(np.stack(traj, axis=-1))
        print("Saving data (Converting to float32 to prevent overflow)...")
        self._save('GrayScott_2D', {'u': np.array(data_u ,dtype=np.float32)})

    # =========================================================================
    # [新增] 6. 2D Kuramoto-Sivashinsky (KS) Equation
    # Characteristics:
    #   - High-Frequency Chaos: Contains stiff 4th-order derivative (hyper-diffusion)
    #   - Scale Separation: Energy input at low k, dissipation at high k
    #   - Extensive Chaos: Large domain (64pi) ensures complex cellular textures
    # Equation: u_t = -nabla^2 u - nabla^4 u - 0.5 * |nabla u|^2
    # =========================================================================
    def generate_ks_2d(self, n_samples=1200, nx=128, nt=50, t_max=10.0):
        # 参数设置
        L_len = 32.0 * np.pi 
        num_cores = multiprocessing.cpu_count()
        # 预留 1-2 个核给系统，防止卡死
        workers = max(1, num_cores - 2)
        
        print(f"\n[Parallel KS_2D] Starting generation...")
        print(f"   Config: {n_samples} samples, {nx}x{nx}, t_max={t_max}")
        print(f"   Compute: Using {workers} CPU cores (Pool)")
        print(f"   Solver: Optimized IFRK4 (dt=2.5e-2)")
        
        # Grid for saving
        x = np.linspace(0, L_len, nx, endpoint=False)
        y = np.linspace(0, L_len, nx, endpoint=False)
        t = np.linspace(0, t_max, nt+1)

        data_u = []
        seeds = np.random.randint(0, 1000000, size=n_samples)
        
        # Execute in parallel
        with ProcessPoolExecutor(max_workers=workers) as executor:
            # Submit all tasks
            futures = [
                executor.submit(run_single_ks_sim, seed, nx, nt, t_max, L_len) 
                for seed in seeds
            ]
            
            # Progress bar
            valid_count = 0
            for future in tqdm(futures, total=n_samples, desc="Simulating"):
                result = future.result()
                if result is not None:
                    data_u.append(result)
                    valid_count += 1
                else:
                    print("!", end="", flush=True)

        print(f"\nGeneration complete. Valid samples: {len(data_u)}/{n_samples}")
        
        if len(data_u) > 0:
            print("Stacking data (this may use significant RAM)...")
            final_u = np.stack(data_u, axis=0) # [N, H, W, T]
            
            self._save('KS_2D', {
                'u': final_u, 
                'x': x, 
                'y': y, 
                't': t
            })
        else:
            print("No valid data generated!")
    
    # =========================================================================
    # 8. 2D Complex Ginzburg-Landau (CGL) Equation
    # Equation: A_t = A + (1+ib)Delta A - (1+ic)|A|^2 A
    # Regime: Defect Turbulence (b=2, c=-2)
    # =========================================================================
    # def generate_cgl_2d(self, n_samples=1000, nx=128, nt=20, t_max=2.0):
    #     print(f"\n[8/8] Generating CGL 2D (Complex Ginzburg-Landau, b=2, c=-2)...")
    #     # Defect Turbulence Parameters
    #     L_len = 20.0 * np.pi
    #     b = 2.0
    #     c = -2.0
        
    #     # Wavenumbers
    #     kx = 2 * np.pi * fftfreq(nx, d=L_len/nx)
    #     ky = 2 * np.pi * fftfreq(nx, d=L_len/nx)
    #     KX, KY = np.meshgrid(kx, ky, indexing='ij')
    #     K2 = KX**2 + KY**2
        
    #     # De-aliasing Mask (2/3 Rule)
    #     k_max = np.max(np.abs(kx))
    #     dealias_mask = (np.abs(KX) < (2./3.)*k_max) * (np.abs(KY) < (2./3.)*k_max)

    #     # Linear Operator: L = 1 + (1+ib)*Laplacian = 1 - (1+ib)*k^2
    #     L_op = 1.0 - (1.0 + 1j * b) * K2
        
    #     # Time Stepping
    #     record_dt = t_max / nt
    #     target_sim_dt = 1e-3 # Critical for resolving defects
    #     n_substeps = int(np.ceil(record_dt / target_sim_dt))
    #     dt = record_dt / n_substeps
        
    #     # Integrating Factors
    #     E = np.exp(L_op * dt)
    #     E_half = np.exp(L_op * dt / 2.0)
        
    #     data_all = []
        
    #     for _ in tqdm(range(n_samples)):
    #         # Initial Condition: Small random noise
    #         noise = (np.random.randn(nx, nx) + 1j * np.random.randn(nx, nx))
    #         A0 = 0.1 * noise
    #         A_hat = fft2(A0)
            
    #         # Helper for Nonlinear Term: N(A) = -(1+ic)|A|^2 A
    #         def compute_N(Ah):
    #             A_phys = ifft2(Ah)
    #             # De-aliasing needed on the cubic term
    #             nl = -(1.0 + 1j * c) * (np.abs(A_phys)**2) * A_phys
    #             return fft2(nl) * dealias_mask
            
    #         # Burn-in to develop turbulence (t=5.0)
    #         burn_in_steps = int(5.0 / dt)
    #         for _ in range(burn_in_steps):
    #             k1 = dt * compute_N(A_hat)
    #             k2 = dt * compute_N(E_half * (A_hat + k1/2.0))
    #             k3 = dt * compute_N(E_half * A_hat + k2/2.0)
    #             k4 = dt * compute_N(E * A_hat + E_half * k3)
    #             A_hat = E * A_hat + (1.0/6.0) * (E * k1 + 2*E_half*(k2 + k3) + k4)

    #         # Record Loop
    #         traj = []
    #         # Save first frame (phys space)
    #         A_rec = ifft2(A_hat)
    #         traj.append(np.stack([np.real(A_rec), np.imag(A_rec)], axis=0)) # [2, H, W]

    #         for t in range(nt):
    #             for _ in range(n_substeps):
    #                 k1 = dt * compute_N(A_hat)
    #                 k2 = dt * compute_N(E_half * (A_hat + k1/2.0))
    #                 k3 = dt * compute_N(E_half * A_hat + k2/2.0)
    #                 k4 = dt * compute_N(E * A_hat + E_half * k3)
    #                 A_hat = E * A_hat + (1.0/6.0) * (E * k1 + 2*E_half*(k2 + k3) + k4)
                
    #             A_rec = ifft2(A_hat)
    #             traj.append(np.stack([np.real(A_rec), np.imag(A_rec)], axis=0))
            
    #         data_all.append(np.stack(traj, axis=0)) # [T, 2, H, W]
            
    #     self._save('CGL_2D_plus', {'A': np.array(data_all).astype(np.float32), 'dt': t_max/nt})
    
    def generate_cgl_2d(self, n_samples=1000, nx=128, nt=20, t_max=2.0): 
        print(f"\n[Parallel CGL_2D] Generating {n_samples} samples (nx={nx}, t_max={t_max})...")
        print(f"Using {multiprocessing.cpu_count()} CPU cores.")
        
        # 准备种子
        seeds = np.random.randint(0, 1000000, size=n_samples)
        data_all = []
        
        # 并行执行
        with ProcessPoolExecutor() as executor:
            futures = [
                executor.submit(run_single_cgl_worker, seed, nx, nt, t_max)
                for seed in seeds
            ]
            
            for future in tqdm(futures, total=n_samples, desc="CGL Simulation"):
                try:
                    res = future.result()
                    data_all.append(res)
                except Exception as e:
                    print(f"Error in worker: {e}")

        if not data_all:
            print("Generation failed!")
            return

        print("Stacking data...")
        final_data = np.stack(data_all, axis=0)
        
        # 保存 dt 以便 CGL_2D.py 读取
        self._save('CGL_2D_1', {
            'A': final_data, 
            'dt': t_max/nt,
            't': np.linspace(0, t_max, nt+1)
        })

    # Helper: Gaussian Random Field for IC
    def _gaussian_random_field_1d(self, nx, alpha=2.5, tau=3.0):
        k = fftfreq(nx) * nx
        sqrt_eig = (4 * np.pi**2 * k**2 + tau**2)**(-alpha/2.0)
        sqrt_eig[0] = 0.0
        xi = np.random.randn(nx) + 1j * np.random.randn(nx)
        return np.real(ifft(sqrt_eig * xi))

    def _gaussian_random_field_2d(self, nx, alpha=2.5, tau=3.0):
        kx = fftfreq(nx) * nx
        ky = fftfreq(nx) * nx
        KX, KY = np.meshgrid(kx, ky)
        sqrt_eig = (4 * np.pi**2 * (KX**2 + KY**2) + tau**2)**(-alpha/2.0)
        sqrt_eig[0,0] = 0.0
        xi = np.random.randn(nx, nx) + 1j * np.random.randn(nx, nx)
        return np.real(ifft2(sqrt_eig * xi))


if __name__ == "__main__":
    # Create generator
    gen = PDEGenerator()
    
    # Run generation
    # 我们将样本量提升到学术界常用的标准（1000训练+200测试 = 1200）
    # 这样可以直接用于高质量的论文级实验
    
    # 1. Burgers (1D): 快速，生成 1200 个样本
    # 质量: nx=1024 保证了高雷诺数下的激波分辨率
    # gen.generate_burgers(n_samples=1200, nx=1024, nt=100)

    # 2. Allen-Cahn (1D) [NEW]
    # 使用新实现的函数
    # gen.generate_allen_cahn(n_samples=1200, nx=1024, nt=100)

    # # 3. KS (1D): 较慢 (刚性方程)，生成 1200 个样本
    # # 质量: ETDRK4 方法保证了混沌吸引子的正确统计特性
    # gen.generate_ks(n_samples=1200, nx=1024, nt=100 , t_max = 10.0)
    

    # # 4. Navier-Stokes (2D): 极慢
    # # 数量: 1000 个样本是 FNO 类模型的标准 Baseline (训练集 800-1000)
    # # 质量: nx=64 是 SciML 领域的标准 benchmark 分辨率
    # # 注意：在单核 CPU 上运行这行代码可能需要数小时。请确保有足够时间或在服务器运行。
    # gen.generate_ns_2d(n_samples=1000, nx=64, nt=20, Re=1000) 
    gen.generate_ns_2d(
        Re_list=[100, 1000, 10000], 
        n_samples_per_re=1000, 
        nx=64, 
        nt=20, 
        t_step=1.0
    )

    # 8. SWE (2D) [新增]
    # gen.generate_swe_2d(n_samples=1000, nx=64, nt=20)

    # 9. CGL (2D) [新增]
    # gen.generate_cgl_2d(n_samples=1000, nx=128, nt=20 , t_max=2.0)
    
    # 5. Gray-Scott (2D): 中等速度
    # 质量: 捕捉图灵斑图的精细结构
    # gen.generate_grayscott(n_samples=1000, nx=128, nt=50)

    # 6. KS_2D
    # gen.generate_ks_2d(n_samples=1200, nx=128, nt=20)



