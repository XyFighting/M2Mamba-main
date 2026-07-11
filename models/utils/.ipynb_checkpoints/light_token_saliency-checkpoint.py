"""
Token显著性权重计算 - 优化版
此模块提供轻量化的Token显著性权重计算功能，用于在跨域学习中强调重要token。
基于Token-level CMD理论，通过抑制非独立协方差项来提高跨域泛化能力。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenSaliencyWeighter:
    """计算并应用Token显著性权重 - 优化版

    计算每个token的显著性权重，用于在处理域差异时给予关键token更多的关注。
    基于Token-level CMD理论，通过抑制非独立协方差项提高泛化能力。
    """

    @staticmethod
    def compute_information_content(token_features, eps=1e-8):
        """优化的信息量计算方法

        通过特征维度上的方差计算token信息量，使用更高效的计算方式。

        Args:
            token_features: Token特征张量 [batch_size, seq_len, feature_dim]
            eps: 数值稳定性常数

        Returns:
            信息量权重 [batch_size, seq_len]
        """
        # 使用更高效的方法计算方差
        mean = torch.mean(token_features, dim=-1, keepdim=True)
        var_across_features = torch.mean((token_features - mean) ** 2, dim=-1)

        # 使用最大值归一化代替SoftMax来减少计算
        max_var = torch.max(var_across_features, dim=-1, keepdim=True)[0]
        normalized_var = var_across_features / (max_var + eps)

        # 可选: 使用线性归一化代替SoftMax进一步减少计算
        # weights = normalized_var / (torch.sum(normalized_var, dim=-1, keepdim=True) + eps)

        # 标准SoftMax，计算成本较高但效果更好
        weights = F.softmax(normalized_var, dim=-1)
        return weights

    @staticmethod
    def compute_domain_sensitivity(token_features_s, token_features_t, temperature=1.0):
        """优化的域敏感度计算

        使用L1距离快速计算域敏感度。

        Args:
            token_features_s: 源域token特征 [batch_size, seq_len, feature_dim]
            token_features_t: 目标域token特征 [batch_size, seq_len, feature_dim]
            temperature: 温度参数，控制权重分布的平滑程度

        Returns:
            域敏感度权重 [batch_size, seq_len]
        """
        # 使用L1距离代替逐元素差的绝对值然后取平均
        sensitivity = torch.norm(token_features_s - token_features_t, p=1, dim=-1) / token_features_s.size(-1)

        # 直接归一化而不使用temperature参数，减少超参数
        return F.normalize(sensitivity, p=1, dim=-1)

    @staticmethod
    def combine_weights(info_weights, sensitivity_weights, alpha=0.5):
        """简化的权重组合方法

        Args:
            info_weights: 信息量权重
            sensitivity_weights: 域敏感度权重
            alpha: 信息量权重的比例

        Returns:
            组合权重
        """
        # 直接线性组合，无需额外操作
        return alpha * info_weights + (1 - alpha) * sensitivity_weights

    @staticmethod
    def apply_weights(features, weights, mode='attention'):
        """轻量化的权重应用

        Args:
            features: 特征张量 [batch_size, seq_len, feature_dim]
            weights: 权重张量 [batch_size, seq_len]
            mode: 权重应用模式，'attention'或'gating'

        Returns:
            加权特征 [batch_size, seq_len, feature_dim]
        """
        # 扩展权重为 [batch_size, seq_len, 1]
        weights = weights.unsqueeze(-1)

        if mode == 'attention':
            # 直接加权，最轻量化选项
            return features * weights
        elif mode == 'gating':
            # 简化的门控机制，使用ReLU+缩放代替sigmoid减少计算量
            gate = torch.clamp(weights * 2.0, 0, 1)
            return features * gate
        else:
            raise ValueError(f"不支持的模式: {mode}")


class AdaptiveTokenWeighter(nn.Module):
    """改进的自适应Token权重模块，集成了统计特性先验

    通过结合统计特性和可学习参数来自动强调重要token特征，提高域适应性能。

    属性:
        hidden_dim: 权重计算的隐藏层维度
        temperature: 权重分布的温度参数
        use_context: 是否考虑上下文信息
        use_statistical_prior: 是否使用统计特性作为先验
        prior_weight: 统计先验的权重
    """

    def __init__(self, feature_dim, hidden_dim=64, temperature=0.1, use_context=True,
                 use_statistical_prior=True, prior_weight=0.3):
        """初始化自适应Token权重模块

        Args:
            feature_dim: token特征维度
            hidden_dim: 权重计算的隐藏层维度
            temperature: 权重分布的温度参数
            use_context: 是否考虑上下文信息
            use_statistical_prior: 是否使用统计特性作为先验
            prior_weight: 统计先验的初始权重（可学习）
        """
        super().__init__()

        self.temperature = temperature
        self.use_context = use_context
        self.use_statistical_prior = use_statistical_prior

        # Token重要性评估网络
        self.importance_net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )

        # 上下文编码器(可选)
        if use_context:
            self.context_encoder = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim)
            )

            self.context_weight_net = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1)
            )

        # 统计先验融合参数(可学习)
        if use_statistical_prior:
            # 可学习的先验权重系数
            self.prior_weight = nn.Parameter(torch.tensor(prior_weight))

            # 对统计先验进行加权的网络
            self.prior_adapter = nn.Sequential(
                nn.Linear(1, hidden_dim // 4),
                nn.GELU(),
                nn.Linear(hidden_dim // 4, 1),
                nn.Sigmoid()
            )

    def compute_context_vectors(self, features):
        """计算每个token的上下文向量

        Args:
            features: 特征张量 [batch_size, seq_len, feature_dim]

        Returns:
            上下文向量 [batch_size, seq_len, hidden_dim]
        """
        batch_size, seq_len = features.shape[0], features.shape[1]

        # 计算全局上下文
        global_context = torch.mean(features, dim=1, keepdim=True)  # [batch_size, 1, feature_dim]
        global_context = global_context.expand(-1, seq_len, -1)  # [batch_size, seq_len, feature_dim]

        # 编码全局上下文
        encoded_context = self.context_encoder(global_context)

        return encoded_context

    def compute_statistical_weights(self, features, source_features=None, target_features=None):
        """计算基于统计特性的token权重

        Args:
            features: 当前特征 [batch_size, seq_len, feature_dim]
            source_features: 源域特征 [batch_size, seq_len, feature_dim] (可选)
            target_features: 目标域特征 [batch_size, seq_len, feature_dim] (可选)

        Returns:
            统计权重 [batch_size, seq_len, 1]
        """
        # 计算信息量权重
        info_weights = TokenSaliencyWeighter.compute_information_content(features)

        # 如果有源域和目标域特征，计算域敏感度权重
        if source_features is not None and target_features is not None:
            sensitivity_weights = TokenSaliencyWeighter.compute_domain_sensitivity(
                source_features, target_features
            )
            # 组合两种权重
            weights = TokenSaliencyWeighter.combine_weights(
                info_weights, sensitivity_weights, alpha=0.5
            )
        else:
            weights = info_weights

        # 将权重转换为 [batch_size, seq_len, 1] 格式
        return weights.unsqueeze(-1)

    def forward(self, features, source_features=None, target_features=None):
        """计算并应用自适应权重

        Args:
            features: token特征张量 [batch_size, seq_len, feature_dim]
            source_features: 源域特征 [batch_size, seq_len, feature_dim] (可选)
            target_features: 目标域特征 [batch_size, seq_len, feature_dim] (可选)

        Returns:
            加权特征 [batch_size, seq_len, feature_dim]
        """
        # 计算网络学习的重要性分数
        learned_importance = self.importance_net(features)  # [batch_size, seq_len, 1]

        # 结合上下文信息(如果启用)
        if self.use_context:
            context_vectors = self.compute_context_vectors(features)

            # 拼接特征和上下文
            combined = torch.cat([
                features,
                context_vectors
            ], dim=-1)

            # 计算上下文感知的权重
            context_importance = self.context_weight_net(combined)

            # 结合两种重要性分数
            learned_importance = learned_importance + context_importance

        # 如果使用统计先验
        if self.use_statistical_prior:
            # 计算统计权重
            statistical_weights = self.compute_statistical_weights(
                features, source_features, target_features
            )

            # 使用网络调整统计权重的影响
            prior_factor = self.prior_adapter(statistical_weights)

            # 结合学习权重和统计先验
            final_importance = (1 - self.prior_weight) * learned_importance + \
                               self.prior_weight * prior_factor * statistical_weights
        else:
            final_importance = learned_importance

        # 应用温度缩放
        final_importance = final_importance / self.temperature

        # 计算注意力权重
        attention_weights = F.softmax(final_importance, dim=1)  # 在序列维度上归一化

        # 应用权重
        weighted_features = features * attention_weights

        return weighted_features


class LightweightTokenWeighter(nn.Module):
    """轻量级Token权重模块

    使用最小化的计算方法自动强调重要token特征，提高域适应性能。
    相比原始AdaptiveTokenWeighter，计算开销大幅降低。

    属性:
        feature_dim: 特征维度
        use_domain_info: 是否使用域信息
        prior_weight: 统计先验的权重
    """

    def __init__(self, feature_dim, use_domain_info=True, prior_weight=0.5):
        """初始化轻量级Token权重模块

        Args:
            feature_dim: token特征维度
            use_domain_info: 是否使用域信息
            prior_weight: 统计先验的权重（固定值，不可学习）
        """
        super().__init__()

        self.feature_dim = feature_dim
        self.use_domain_info = use_domain_info
        self.prior_weight = prior_weight

        # 轻量级特征映射，替代多层神经网络
        self.feature_map = nn.Linear(feature_dim, 1)

        # 可选: 使用一个小型线性层处理统计先验
        self.prior_scale = nn.Parameter(torch.ones(1))

    def forward(self, features, source_features=None, target_features=None):
        """计算并应用轻量级权重

        Args:
            features: token特征张量 [batch_size, seq_len, feature_dim]
            source_features: 源域特征 [batch_size, seq_len, feature_dim] (可选)
            target_features: 目标域特征 [batch_size, seq_len, feature_dim] (可选)

        Returns:
            加权特征 [batch_size, seq_len, feature_dim]
        """
        # 1. 使用简单线性映射计算特征重要性
        learned_importance = self.feature_map(features)  # [batch_size, seq_len, 1]

        # 2. 结合统计信息（如可用）
        if self.use_domain_info and source_features is not None and target_features is not None:
            # 计算统计先验
            info_weights = TokenSaliencyWeighter.compute_information_content(features)
            sensitivity_weights = TokenSaliencyWeighter.compute_domain_sensitivity(
                source_features, target_features
            )
            statistical_weights = TokenSaliencyWeighter.combine_weights(
                info_weights, sensitivity_weights
            ).unsqueeze(-1)

            # 组合学习权重和统计权重
            final_importance = (1 - self.prior_weight) * learned_importance + \
                               self.prior_weight * self.prior_scale * statistical_weights
        else:
            # 只使用学习权重
            final_importance = learned_importance

        # 计算注意力权重
        attention_weights = F.softmax(final_importance, dim=1)  # 在序列维度上归一化

        # 应用权重
        weighted_features = features * attention_weights

        return weighted_features


class EfficientTokenWeighter:
    """无参数高效Token权重计算器

    完全没有可学习参数，使用纯统计方法计算权重。
    适用于计算资源受限或需要快速推理的场景。
    """

    def __init__(self, info_weight=0.7, use_exp=False):
        """初始化高效权重计算器

        Args:
            info_weight: 信息量权重的比例
            use_exp: 是否使用指数缩放获得更尖锐的权重分布
        """
        self.info_weight = info_weight
        self.use_exp = use_exp

    def __call__(self, features, source_features=None, target_features=None):
        """计算并应用高效权重

        Args:
            features: token特征张量 [batch_size, seq_len, feature_dim]
            source_features: 源域特征 [batch_size, seq_len, feature_dim] (可选)
            target_features: 目标域特征 [batch_size, seq_len, feature_dim] (可选)

        Returns:
            加权特征 [batch_size, seq_len, feature_dim]
        """
        # 计算信息量权重
        info_weights = TokenSaliencyWeighter.compute_information_content(features)

        # 计算权重
        if source_features is not None and target_features is not None:
            # 如果有域信息，计算域敏感度
            sensitivity_weights = TokenSaliencyWeighter.compute_domain_sensitivity(
                source_features, target_features
            )
            # 结合权重
            weights = self.info_weight * info_weights + (1 - self.info_weight) * sensitivity_weights
        else:
            # 只使用信息量权重
            weights = info_weights

        # 可选：使用指数函数增强权重对比度
        if self.use_exp:
            weights = torch.exp(weights * 2)
            weights = weights / weights.sum(dim=-1, keepdim=True)

        # 应用权重
        return features * weights.unsqueeze(-1)


# 保留原来的AdaptiveTokenWeighter作为备选，但默认使用轻量级实现
def create_token_weighter(feature_dim, mode="lightweight", **kwargs):
    """创建适合的token权重模块

    工厂函数，根据需求创建不同级别的权重计算模块。

    Args:
        feature_dim: 特征维度
        mode: 模式，"lightweight"(轻量), "efficient"(高效无参数), "adaptive"(原始完整版)
        **kwargs: 传递给相应权重器的参数

    Returns:
        创建的权重计算模块
    """
    if mode == "lightweight":
        return LightweightTokenWeighter(feature_dim, **kwargs)
    elif mode == "efficient":
        return EfficientTokenWeighter(**kwargs)
    elif mode == "adaptive":
        return AdaptiveTokenWeighter(feature_dim, **kwargs)
    else:
        raise ValueError(f"不支持的模式: {mode}")