"""
谱范数计算与约束工具

此模块提供高效的谱范数计算和约束实现，用于抑制模型的域敏感性。
谱范数约束是基于Token-level CMD理论，防止各阶矩差异随序列长度指数增长。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralNormCalculator:
    """计算和约束矩阵的谱范数，防止域差异放大
    
    根据Token-level CMD理论，对线性变换施加谱范数约束可以防止
    域差异随着序列长度增加而指数增长。
    
    属性:
        trace_estimation: 是否使用矩阵迹估计加速计算
        n_power_iterations: 幂迭代法的迭代次数
    """
    
    def __init__(self, trace_estimation=True, n_power_iterations=5):
        """初始化谱范数计算器
        
        Args:
            trace_estimation: 是否使用矩阵迹估计加速计算
            n_power_iterations: 幂迭代法的迭代次数，数值越大精度越高但计算开销越大
        """
        self.trace_estimation = trace_estimation
        self.n_power_iterations = n_power_iterations
        
        # 缓存最近计算的谱范数，减少重复计算
        self.cached_matrices = {}
        self.cache_size_limit = 50
    
    def power_iteration(self, matrix, n_iters=None):
        """使用幂迭代法估计矩阵的谱范数
        
        Args:
            matrix: 需要计算谱范数的矩阵
            n_iters: 迭代次数，若为None则使用默认值
            
        Returns:
            矩阵的谱范数估计值
        """
        if n_iters is None:
            n_iters = self.n_power_iterations
            
        # 检查缓存
        matrix_id = id(matrix)
        if matrix_id in self.cached_matrices:
            cached_norm, cached_matrix = self.cached_matrices[matrix_id]
            if torch.allclose(matrix, cached_matrix, rtol=1e-5, atol=1e-5):
                return cached_norm
            
        # 重塑矩阵为2D形式
        orig_shape = matrix.shape
        if matrix.ndim > 2:
            matrix = matrix.reshape(matrix.shape[0], -1)
            
        h, w = matrix.shape
        
        # 通常情况下，使用标准幂迭代法
        u = torch.randn(h, 1, device=matrix.device, dtype=matrix.dtype)
        u = u / torch.norm(u)
        
        for _ in range(n_iters):
            v = torch.matmul(matrix.t(), u)
            v = v / (torch.norm(v) + 1e-8)
            u = torch.matmul(matrix, v)
            u = u / (torch.norm(u) + 1e-8)
            
        sigma = torch.matmul(torch.matmul(u.t(), matrix), v)
        
        # 更新缓存，控制缓存大小
        norm_value = sigma.item()
        if len(self.cached_matrices) >= self.cache_size_limit:
            # 移除最旧的条目
            oldest_key = next(iter(self.cached_matrices))
            del self.cached_matrices[oldest_key]
        
        # 存储新的计算结果
        self.cached_matrices[matrix_id] = (norm_value, matrix.detach().clone())
        
        return norm_value
    
    def trace_based_estimation(self, matrix):
        """使用矩阵迹估计法快速估计谱范数
        
        适用于处理大型矩阵时提高性能，精度略低于幂迭代法。
        
        Args:
            matrix: 需要计算谱范数的矩阵
            
        Returns:
            矩阵的谱范数估计值
        """
        # 确保矩阵是2D的
        if matrix.ndim > 2:
            matrix = matrix.reshape(matrix.shape[0], -1)
            
        # 计算 M = matrix.T @ matrix
        M = torch.matmul(matrix.t(), matrix)
        
        # 估计最大特征值 (谱范数的平方)
        trace = torch.trace(M)
        n = M.shape[0]
        
        # 迹除以维度可以作为特征值平均的估计
        # 我们使用一个缩放因子来更好地估计最大特征值
        scaling_factor = 1.5  # 经验缩放因子
        est_lambda_max = (trace / n) * scaling_factor
        
        return torch.sqrt(est_lambda_max).item()
    
    def calculate_spectral_norm(self, matrix):
        """计算矩阵的谱范数，自动选择最佳方法
        
        Args:
            matrix: 需要计算谱范数的矩阵
            
        Returns:
            矩阵的谱范数
        """
        # 对于小矩阵或需要高精度时使用幂迭代法
        # 对于大矩阵可以使用迹估计法提高性能
        if not self.trace_estimation or matrix.numel() < 10000:
            return self.power_iteration(matrix)
        else:
            return self.trace_based_estimation(matrix)
    
    def apply_constraint(self, matrix, max_norm=1.0, eps=1e-6):
        """应用谱范数约束，使矩阵的谱范数不超过max_norm
        
        Args:
            matrix: 需要约束的矩阵
            max_norm: 最大允许的谱范数
            eps: 数值稳定性常数
            
        Returns:
            约束后的矩阵
        """
        current_norm = self.calculate_spectral_norm(matrix)
        if current_norm > max_norm:
            scale = max_norm / (current_norm + eps)
            return matrix * scale
        return matrix
    
    def adaptive_constraint(self, matrix, domain_discrepancy, base_max_norm=1.0, min_norm=0.5, eps=1e-6):
        """根据观察到的域差异自适应调整谱范数约束
        
        当域差异大时施加更严格的约束，小时则放宽约束。
        
        Args:
            matrix: 需要约束的矩阵
            domain_discrepancy: 观察到的域差异度量
            base_max_norm: 基础最大谱范数
            min_norm: 最小允许谱范数
            eps: 数值稳定性常数
            
        Returns:
            约束后的矩阵
        """
        # 根据域差异程度调整最大允许谱范数
        # 域差异越大，约束越严格（谱范数上限越低）
        adaptive_max_norm = base_max_norm / (1.0 + 0.5 * domain_discrepancy)
        adaptive_max_norm = max(min_norm, adaptive_max_norm)  # 确保谱范数不会过低
        
        return self.apply_constraint(matrix, max_norm=adaptive_max_norm, eps=eps)


class SpectralNormConv2d(nn.Conv2d):
    """应用了谱范数约束的卷积层
    
    在前向传播中动态应用谱范数约束，可以自适应调整约束强度。
    
    属性:
        max_norm: 最大允许的谱范数
        domain_discrepancy: 当前的域差异度量
    """
    
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, 
                 dilation=1, groups=1, bias=True, max_norm=1.0):
        """初始化谱范数约束卷积层
        
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            kernel_size: 卷积核大小
            stride: 步长
            padding: 填充
            dilation: 扩张率
            groups: 分组数
            bias: 是否使用偏置
            max_norm: 最大允许的谱范数
        """
        super().__init__(in_channels, out_channels, kernel_size, stride, 
                         padding, dilation, groups, bias)
        self.max_norm = max_norm
        self.spectral_norm_calc = SpectralNormCalculator()
        self.domain_discrepancy = 0.0
        self.register_buffer('scale_factor', torch.ones(1))
    
    def update_domain_discrepancy(self, discrepancy):
        """更新当前的域差异度量
        
        Args:
            discrepancy: 新的域差异度量
        """
        self.domain_discrepancy = discrepancy
        # 域差异越大，缩放因子越小，约束越严格
        scale_factor = 1.0 / (1.0 + 0.2 * discrepancy)
        scale_factor = max(0.5, min(1.0, scale_factor))
        self.scale_factor.copy_(torch.tensor(scale_factor))
    
    def forward(self, x):
        """前向传播，动态应用谱范数约束
        
        Args:
            x: 输入特征
            
        Returns:
            应用了约束的卷积结果
        """
        # 在训练模式下应用谱范数约束
        if self.training:
            weight = self.spectral_norm_calc.adaptive_constraint(
                self.weight, 
                self.domain_discrepancy,
                base_max_norm=self.max_norm * self.scale_factor.item()
            )
        else:
            weight = self.weight
            
        return F.conv2d(x, weight, self.bias, self.stride, 
                        self.padding, self.dilation, self.groups)
