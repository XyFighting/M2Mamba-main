"""
Token显著性权重计算

此模块提供Token显著性权重计算功能，用于在跨域学习中强调重要token。
基于Token-level CMD理论，通过抑制非独立协方差项来提高跨域泛化能力。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenSaliencyWeighter:
    """计算并应用Token显著性权重
    
    计算每个token的显著性权重，用于在处理域差异时给予关键token更多的关注。
    基于Token-level CMD理论，通过抑制非独立协方差项提高泛化能力。
    """
    
    @staticmethod
    def compute_information_content(token_features, eps=1e-8):
        """基于特征统计特性计算token的信息量
        
        通过特征维度上的方差计算token信息量，方差越大通常表示信息量越丰富。
        
        Args:
            token_features: Token特征张量 [batch_size, seq_len, feature_dim]
            eps: 数值稳定性常数
            
        Returns:
            信息量权重 [batch_size, seq_len]
        """
        # 计算特征维度上的方差
        var_across_features = torch.var(token_features, dim=-1)
        
        # 归一化权重，添加eps避免除零
        max_var = torch.max(var_across_features, dim=-1, keepdim=True)[0]
        normalized_var = var_across_features / (max_var + eps)
        
        # 使用SoftMax获得和为1的权重
        weights = F.softmax(normalized_var, dim=-1)
        return weights
    
    @staticmethod
    def compute_domain_sensitivity(token_features_s, token_features_t, temperature=1.0):
        """计算token在不同域之间的敏感度
        
        计算两个域的对应token特征差异，差异越大表示该token对域区分越敏感。
        
        Args:
            token_features_s: 源域token特征 [batch_size, seq_len, feature_dim]
            token_features_t: 目标域token特征 [batch_size, seq_len, feature_dim]
            temperature: 温度参数，控制权重分布的平滑程度
            
        Returns:
            域敏感度权重 [batch_size, seq_len]
        """
        # 计算每个位置的特征差异
        feature_diff = torch.abs(token_features_s - token_features_t)
        sensitivity = torch.mean(feature_diff, dim=-1)
        
        # 应用温度缩放
        sensitivity = sensitivity / temperature
        
        # 归一化权重
        weights = F.softmax(sensitivity, dim=-1)
        return weights
    
    @staticmethod
    def combine_weights(info_weights, sensitivity_weights, alpha=0.5):
        """结合信息量和域敏感度权重
        
        Args:
            info_weights: 信息量权重
            sensitivity_weights: 域敏感度权重
            alpha: 信息量权重的比例
            
        Returns:
            组合权重
        """
        return alpha * info_weights + (1 - alpha) * sensitivity_weights
    
    @staticmethod
    def apply_weights(features, weights, mode='attention'):
        """应用权重抑制协方差项
        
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
            # 注意力模式：直接加权
            weighted_features = features * weights
            return weighted_features
        elif mode == 'gating':
            # 门控模式：使用sigmoid激活
            gate = torch.sigmoid(weights * 5.0)  # 缩放使sigmoid更陡峭
            return features * gate
        else:
            raise ValueError(f"不支持的模式: {mode}")


# class AdaptiveTokenWeighter(nn.Module):
#     """可学习的自适应Token权重模块
#
#     通过学习权重参数自动强调重要token特征，提高域适应性能。
#
#     属性:
#         hidden_dim: 权重计算的隐藏层维度
#         temperature: 权重分布的温度参数
#         use_context: 是否考虑上下文信息
#     """
#
#     def __init__(self, feature_dim, hidden_dim=64, temperature=0.1, use_context=True):
#         """初始化自适应Token权重模块
#
#         Args:
#             feature_dim: token特征维度
#             hidden_dim: 权重计算的隐藏层维度
#             temperature: 权重分布的温度参数
#             use_context: 是否考虑上下文信息
#         """
#         super().__init__()
#
#         self.temperature = temperature
#         self.use_context = use_context
#
#         # Token重要性评估网络
#         self.importance_net = nn.Sequential(
#             nn.Linear(feature_dim, hidden_dim),
#             nn.GELU(),
#             nn.Linear(hidden_dim, 1)
#         )
#
#         # 上下文编码器(可选)
#         if use_context:
#             self.context_encoder = nn.Sequential(
#                 nn.Linear(feature_dim, hidden_dim),
#                 nn.GELU(),
#                 nn.Linear(hidden_dim, hidden_dim)
#             )
#
#             self.context_weight_net = nn.Sequential(
#                 nn.Linear(hidden_dim * 2, hidden_dim),
#                 nn.GELU(),
#                 nn.Linear(hidden_dim, 1)
#             )
#
#     def compute_context_vectors(self, features):
#         """计算每个token的上下文向量
#
#         Args:
#             features: 特征张量 [batch_size, seq_len, feature_dim]
#
#         Returns:
#             上下文向量 [batch_size, seq_len, hidden_dim]
#         """
#         batch_size, seq_len = features.shape[0], features.shape[1]
#
#         # 计算全局上下文
#         global_context = torch.mean(features, dim=1, keepdim=True)  # [batch_size, 1, feature_dim]
#         global_context = global_context.expand(-1, seq_len, -1)     # [batch_size, seq_len, feature_dim]
#
#         # 编码全局上下文
#         encoded_context = self.context_encoder(global_context)
#
#         return encoded_context
#
#     def forward(self, features):
#         """计算并应用自适应权重
#
#         Args:
#             features: token特征张量 [batch_size, seq_len, feature_dim]
#
#         Returns:
#             加权特征 [batch_size, seq_len, feature_dim]
#         """
#         # 计算基础重要性分数
#         importance = self.importance_net(features)  # [batch_size, seq_len, 1]
#
#         # 结合上下文信息(如果启用)
#         if self.use_context:
#             context_vectors = self.compute_context_vectors(features)
#
#             # 拼接特征和上下文
#             combined = torch.cat([
#                 features,
#                 context_vectors
#             ], dim=-1)
#
#             # 计算上下文感知的权重
#             context_importance = self.context_weight_net(combined)
#
#             # 结合两种重要性分数
#             importance = importance + context_importance
#
#         # 应用温度缩放
#         importance = importance / self.temperature
#
#         # 计算注意力权重
#         attention_weights = F.softmax(importance, dim=1)  # 在序列维度上归一化
#
#         # 应用权重
#         weighted_features = features * attention_weights
#
#         return weighted_features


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
                nn.Linear(hidden_dim*2, hidden_dim),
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