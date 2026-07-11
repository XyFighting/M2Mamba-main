"""
领域混合器

提供在特征空间中生成域插值样本的方法，用于增强跨域泛化能力。
支持多种混合策略和约束，以生成高质量的合成领域样本。
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, List, Dict, Union


class DomainMixer:
    """域混合器
    
    在特征空间中生成域插值样本，提高对中间域的泛化能力。
    提供多种特征混合方法，从简单的线性插值到高级的矩约束混合。
    
    属性:
        mixing_methods: 支持的混合方法列表
    """
    
    def __init__(self, feature_dim=None, base_temp=0.1):
        """初始化域混合器
        
        Args:
            feature_dim: 特征维度（可选）
            base_temp: 基础温度参数，控制混合平滑度
        """
        self.feature_dim = feature_dim
        self.base_temp = base_temp
        
        # 记录可用的混合方法
        self.mixing_methods = ['linear', 'beta', 'domain_aware', 'moment_matching']
        
        # 缓存已生成的混合样本，提高效率
        self.cached_mixtures = {}
        self.cache_hit_count = 0
        self.cache_miss_count = 0
        
    def interpolate_features(self, z_s_1, z_s_2, alpha=0.5, method='linear'):
        """在域特征空间中进行插值
        
        Args:
            z_s_1: 第一个域的特征 [batch_size, feature_dim]
            z_s_2: 第二个域的特征 [batch_size, feature_dim]
            alpha: 插值系数
            method: 插值方法
            
        Returns:
            插值后的特征 [batch_size, feature_dim]
        """
        if method == 'linear':
            return alpha * z_s_1 + (1 - alpha) * z_s_2
        elif method == 'convex':
            # 确保插值后的特征保持在两者之间的凸组合中
            interp = alpha * z_s_1 + (1 - alpha) * z_s_2
            
            # 计算原始特征的范围
            min_vals = torch.min(torch.min(z_s_1, dim=0)[0], torch.min(z_s_2, dim=0)[0])
            max_vals = torch.max(torch.max(z_s_1, dim=0)[0], torch.max(z_s_2, dim=0)[0])
            
            # 裁剪到合理范围
            interp = torch.clamp(interp, min=min_vals, max=max_vals)
            
            return interp
        elif method == 'spherical':
            # 在特征球面上进行插值（保持范数）
            z_s_1_norm = F.normalize(z_s_1, p=2, dim=1)
            z_s_2_norm = F.normalize(z_s_2, p=2, dim=1)
            
            # 球面线性插值
            omega = torch.acos(torch.clamp(
                torch.sum(z_s_1_norm * z_s_2_norm, dim=1),
                -1.0 + 1e-7, 1.0 - 1e-7
            )).unsqueeze(1)
            
            if torch.any(torch.isnan(omega)):
                # 如果有NaN（可能是两个向量太接近），使用线性插值
                return alpha * z_s_1 + (1 - alpha) * z_s_2
                
            sin_omega = torch.sin(omega)
            
            # 处理sin_omega为0的情况（两点重合）
            mask = sin_omega < 1e-6
            if torch.any(mask):
                interp = torch.zeros_like(z_s_1)
                interp[~mask.squeeze()] = (
                    torch.sin((1 - alpha) * omega[~mask.squeeze()]) / sin_omega[~mask.squeeze()] * z_s_1[~mask.squeeze()] +
                    torch.sin(alpha * omega[~mask.squeeze()]) / sin_omega[~mask.squeeze()] * z_s_2[~mask.squeeze()]
                )
                interp[mask.squeeze()] = z_s_1[mask.squeeze()]  # 如果两点重合，直接返回第一个点
                return interp
            else:
                return (
                    torch.sin((1 - alpha) * omega) / sin_omega * z_s_1 +
                    torch.sin(alpha * omega) / sin_omega * z_s_2
                )
        else:
            # 默认使用线性插值
            return alpha * z_s_1 + (1 - alpha) * z_s_2

    def generate_mixup_batch(self, z_s, domain_labels, num_mixed=None, weight_type='uniform'):
        """生成混合域的批次
        
        Args:
            z_s: 域特定特征 [batch_size, feature_dim]
            domain_labels: 域标签 [batch_size]
            num_mixed: 混合样本数量，默认为batch_size的一半
            weight_type: 权重生成方式 - 'uniform', 'beta', 'domain_aware'
            
        Returns:
            混合特征和对应的软标签
        """
        batch_size = z_s.shape[0]
        num_mixed = num_mixed or (batch_size // 2)

        # 随机选择要混合的样本对
        idx1 = torch.randperm(batch_size)[:num_mixed]
        idx2 = torch.randperm(batch_size)[:num_mixed]

        # 生成混合系数
        if weight_type == 'uniform':
            # 均匀分布
            alphas = torch.rand(num_mixed, 1, device=z_s.device)
        elif weight_type == 'beta':
            # Beta分布 - 更倾向于接近0或1的值
            alpha_param, beta_param = 0.4, 0.4
            alphas = torch.from_numpy(
                np.random.beta(alpha_param, beta_param, size=(num_mixed, 1))
            ).to(z_s.device).float()
        elif weight_type == 'domain_aware':
            # 基于域差异的自适应混合权重
            alphas = torch.rand(num_mixed, 1, device=z_s.device)

            # 如果有域标签，可以根据域相似度调整权重
            if domain_labels is not None:
                d_1 = domain_labels[idx1]
                d_2 = domain_labels[idx2]

                # 对于相同域的样本对，使用更多样化的混合比例
                same_domain = (d_1 == d_2)
                if same_domain.any():
                    alphas[same_domain] = 0.5 + (torch.rand_like(alphas[same_domain]) - 0.5) * 0.8

                # 对于不同域的样本对，使用更平衡的混合比例
                diff_domain = ~same_domain
                if diff_domain.any():
                    alphas[diff_domain] = 0.4 + torch.rand_like(alphas[diff_domain]) * 0.2
        else:
            # 默认均匀
            alphas = torch.rand(num_mixed, 1, device=z_s.device)

        # 混合域特征
        z_s_1 = z_s[idx1]
        z_s_2 = z_s[idx2]
        z_s_mixed = alphas * z_s_1 + (1 - alphas) * z_s_2

        # 计算软域标签
        if domain_labels is not None:
            num_domains = domain_labels.max().item() + 1
            d_1 = domain_labels[idx1]
            d_2 = domain_labels[idx2]
            d_mixed = torch.zeros((num_mixed, num_domains), device=z_s.device)
            
            # 为每个样本设置混合域标签
            for i in range(num_mixed):
                d_mixed[i, d_1[i]] = alphas[i]
                d_mixed[i, d_2[i]] += (1 - alphas[i])
        else:
            d_mixed = None

        return z_s_mixed, d_mixed

    def mix_domains_with_schedule(self, z_s, domain_labels, epoch, max_epochs, initial_ratio=0.0, final_ratio=0.5,
                                  weight_type='adaptive'):
        """按照训练进度调整域混合比例
        
        Args:
            z_s: 域特定特征
            domain_labels: 域标签
            epoch: 当前训练轮次
            max_epochs: 最大训练轮次
            initial_ratio: 初始混合比例
            final_ratio: 最终混合比例
            weight_type: 权重生成方式
            
        Returns:
            增强后的特征和标签
        """
        # 根据训练进度计算当前混合比例
        mix_ratio = initial_ratio + (final_ratio - initial_ratio) * min(1.0, epoch / (0.7 * max_epochs))
        num_mixed = int(z_s.shape[0] * mix_ratio)

        if num_mixed == 0:
            return z_s, domain_labels

        # 随着训练进度适应性调整权重类型
        current_weight_type = weight_type
        if weight_type == 'adaptive':
            # 早期使用更均匀的混合，后期更倾向于边界探索
            if epoch < 0.3 * max_epochs:
                current_weight_type = 'uniform'
            elif epoch < 0.6 * max_epochs:
                current_weight_type = 'domain_aware'
            else:
                current_weight_type = 'beta'

        # 生成混合样本
        z_s_mixed, d_mixed = self.generate_mixup_batch(
            z_s, domain_labels, num_mixed, weight_type=current_weight_type
        )

        # 将混合样本与原始样本组合
        z_s_combined = torch.cat([z_s, z_s_mixed], dim=0)

        # 处理域标签
        if domain_labels is not None:
            num_domains = domain_labels.max().item() + 1
            
            # 将索引形式的域标签转为one-hot
            if domain_labels.dim() == 1:
                d_one_hot = torch.zeros((domain_labels.size(0), num_domains), device=z_s.device)
                d_one_hot.scatter_(1, domain_labels.unsqueeze(1), 1)
                domain_labels_combined = torch.cat([d_one_hot, d_mixed], dim=0)
            else:
                domain_labels_combined = torch.cat([domain_labels, d_mixed], dim=0)
        else:
            domain_labels_combined = None

        return z_s_combined, domain_labels_combined

    def moment_constrained_mix(self, z_s_1, z_s_2, order=2):
        """基于矩约束的域混合方法，保持高阶矩特性
        
        创建在统计特性上与原始域相似的混合域
        
        Args:
            z_s_1: 第一个域的特征 [batch_size_1, feature_dim]
            z_s_2: 第二个域的特征 [batch_size_2, feature_dim]
            order: 保持的最高矩阶数，越高保留的统计信息越多，但计算越复杂
            
        Returns:
            混合特征 [n_samples, feature_dim]
        """
        batch_size_1 = z_s_1.shape[0]
        batch_size_2 = z_s_2.shape[0]

        # 计算每个域的统计矩
        mean_1 = torch.mean(z_s_1, dim=0, keepdim=True)  # [1, feature_dim]
        mean_2 = torch.mean(z_s_2, dim=0, keepdim=True)  # [1, feature_dim]

        # 特征中心化
        z_s_1_centered = z_s_1 - mean_1
        z_s_2_centered = z_s_2 - mean_2

        # 计算二阶矩（协方差）
        if order >= 2:
            # 计算每个域的协方差矩阵
            cov_1 = torch.matmul(z_s_1_centered.t(), z_s_1_centered) / batch_size_1  # [feature_dim, feature_dim]
            cov_2 = torch.matmul(z_s_2_centered.t(), z_s_2_centered) / batch_size_2  # [feature_dim, feature_dim]

            # 计算协方差的平方根（矩阵SVD）- 用于生成具有特定协方差的数据
            U1, S1, V1 = torch.svd(cov_1 + 1e-8 * torch.eye(cov_1.shape[0], device=cov_1.device))
            U2, S2, V2 = torch.svd(cov_2 + 1e-8 * torch.eye(cov_2.shape[0], device=cov_2.device))

            # 计算协方差矩阵的平方根
            cov_1_sqrt = torch.matmul(U1 * torch.sqrt(S1).unsqueeze(0), V1.t())
            cov_2_sqrt = torch.matmul(U2 * torch.sqrt(S2).unsqueeze(0), V2.t())

        # 生成混合特征 - 随机生成样本数
        n_samples = (batch_size_1 + batch_size_2) // 4

        # 生成随机插值系数
        alpha = torch.rand(n_samples, 1, device=z_s_1.device)

        # 插值均值
        mixed_mean = alpha * mean_1 + (1 - alpha) * mean_2

        # 使用二阶矩信息生成随机点
        if order >= 2:
            # 插值协方差的平方根
            mixed_cov_sqrt = alpha * cov_1_sqrt + (1 - alpha) * cov_2_sqrt

            # 生成标准正态分布随机点
            z = torch.randn(n_samples, z_s_1.shape[1], device=z_s_1.device)

            # 变换获得具有目标协方差的样本
            mixed_samples = torch.matmul(z, mixed_cov_sqrt) + mixed_mean
        else:
            # 只使用一阶矩（均值）
            mixed_samples = mixed_mean + torch.randn_like(mixed_mean) * 0.1

        return mixed_samples
        
    def generate_intermediate_domains(self, z_s, domain_labels, n_intermediate=1):
        """生成域之间的中间域
        
        Args:
            z_s: 域特定特征 [batch_size, feature_dim]
            domain_labels: 域标签 [batch_size]
            n_intermediate: 每对域之间需要生成的中间域数量
            
        Returns:
            中间域特征和标签
        """
        if domain_labels is None or z_s.shape[0] < 2:
            return z_s, domain_labels
        
        # 确定不同的域
        unique_domains = torch.unique(domain_labels)
        if len(unique_domains) < 2:
            return z_s, domain_labels
        
        # 创建每个域的特征集合
        domain_features = {}
        for domain in unique_domains:
            domain_features[domain.item()] = z_s[domain_labels == domain]
        
        # 为每对域生成中间域
        mixed_features = []
        mixed_labels = []
        
        for i, domain_i in enumerate(unique_domains[:-1]):
            for domain_j in unique_domains[i+1:]:
                # 提取两个域的特征
                features_i = domain_features[domain_i.item()]
                features_j = domain_features[domain_j.item()]
                
                # 为每个中间域生成插值系数
                for k in range(n_intermediate):
                    # 计算插值系数，确保均匀分布在两个域之间
                    alpha = (k + 1) / (n_intermediate + 1)
                    
                    # 计算要混合的样本数（取两个域中较小的一个）
                    n_samples = min(len(features_i), len(features_j))
                    
                    if n_samples > 0:
                        # 随机选择样本
                        idx_i = torch.randperm(len(features_i))[:n_samples]
                        idx_j = torch.randperm(len(features_j))[:n_samples]
                        
                        # 执行线性插值
                        mixed = alpha * features_i[idx_i] + (1 - alpha) * features_j[idx_j]
                        
                        # 创建混合标签（使用软标签）
                        num_domains = unique_domains.max().item() + 1
                        soft_labels = torch.zeros((n_samples, num_domains), device=z_s.device)
                        soft_labels[:, domain_i.item()] = alpha
                        soft_labels[:, domain_j.item()] = 1 - alpha
                        
                        mixed_features.append(mixed)
                        mixed_labels.append(soft_labels)
        
        # 合并生成的中间域
        if mixed_features:
            mixed_features = torch.cat(mixed_features, dim=0)
            mixed_labels = torch.cat(mixed_labels, dim=0)
            
            # 如果原始标签是索引形式，转换为one-hot形式
            if domain_labels.dim() == 1:
                num_domains = unique_domains.max().item() + 1
                original_labels = torch.zeros((z_s.shape[0], num_domains), device=z_s.device)
                original_labels.scatter_(1, domain_labels.unsqueeze(1), 1)
                
                # 合并原始特征和标签与中间域
                combined_features = torch.cat([z_s, mixed_features], dim=0)
                combined_labels = torch.cat([original_labels, mixed_labels], dim=0)
            else:
                # 合并原始特征和标签与中间域
                combined_features = torch.cat([z_s, mixed_features], dim=0)
                combined_labels = torch.cat([domain_labels, mixed_labels], dim=0)
                
            return combined_features, combined_labels
        else:
            return z_s, domain_labels
    
    def adversarial_mixup(self, z_s, domain_labels, discriminator, alpha=0.5, eps=0.01):
        """生成对抗性混合样本
        
        生成容易欺骗域判别器的混合样本
        
        Args:
            z_s: 域特定特征
            domain_labels: 域标签
            discriminator: 域判别器
            alpha: 基础混合系数
            eps: 对抗扰动大小
            
        Returns:
            对抗性混合特征
        """
        batch_size = z_s.shape[0]
        
        # 随机选择要混合的样本对
        idx1 = torch.randperm(batch_size)[:batch_size//2]
        idx2 = torch.randperm(batch_size)[:batch_size//2]
        
        # 获取对应的特征
        z_s_1 = z_s[idx1].detach().clone().requires_grad_(True)
        z_s_2 = z_s[idx2].detach().clone().requires_grad_(True)
        
        # 基础混合
        alphas = alpha + (torch.rand(batch_size//2, 1, device=z_s.device) - 0.5) * 0.2
        z_mixed = alphas * z_s_1 + (1 - alphas) * z_s_2
        
        # 计算判别器预测
        if hasattr(discriminator, 'forward_with_features'):
            disc_pred = discriminator.forward_with_features(z_mixed)
        else:
            disc_pred = discriminator(z_mixed)
        
        # 创建目标标签（混合）
        if domain_labels is not None:
            d_1 = domain_labels[idx1]
            d_2 = domain_labels[idx2]
            
            # 计算平均分布
            num_domains = domain_labels.max().item() + 1
            target_dist = torch.zeros((batch_size//2, num_domains), device=z_s.device)
            for i in range(batch_size//2):
                target_dist[i, d_1[i]] = alphas[i]
                target_dist[i, d_2[i]] += (1 - alphas[i])
        else:
            # 如果没有域标签，使用均匀分布作为目标
            num_domains = disc_pred.shape[1]
            target_dist = torch.ones((batch_size//2, num_domains), device=z_s.device) / num_domains
        
        # 计算损失（KL散度）
        log_probs = F.log_softmax(disc_pred, dim=1)
        loss = F.kl_div(log_probs, target_dist, reduction='batchmean')
        
        # 计算梯度
        loss.backward()
        
        # 生成对抗性样本
        z_mixed_adv = z_mixed.detach()
        
        # 添加对抗性扰动（与梯度方向相反，使判别器更难分辨）
        if z_s_1.grad is not None and z_s_2.grad is not None:
            # 标准化梯度以控制扰动大小
            grad_1_norm = z_s_1.grad.norm(dim=1, keepdim=True)
            grad_2_norm = z_s_2.grad.norm(dim=1, keepdim=True)
            
            # 防止除零
            grad_1_norm = torch.clamp(grad_1_norm, min=1e-8)
            grad_2_norm = torch.clamp(grad_2_norm, min=1e-8)
            
            # 应用归一化梯度扰动
            z_mixed_adv -= eps * (alphas * z_s_1.grad / grad_1_norm + 
                                (1 - alphas) * z_s_2.grad / grad_2_norm)
        
        return z_mixed_adv
