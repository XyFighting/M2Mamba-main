"""
贝叶斯蒙特卡洛采样工具

提供贝叶斯蒙特卡洛方法用于不确定性量化和预测，支持
模型不确定性和数据不确定性的分解。包含用于主动学习、
样本加权和不确定性驱动决策的工具。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as dist
import numpy as np
from typing import Tuple, List, Dict, Optional, Union, Any


class BayesianMonteCarlo:
    """贝叶斯蒙特卡洛采样辅助类
    
    通过重复采样提高决策鲁棒性并量化预测不确定性。
    支持将不确定性分解为认知不确定性（模型不确定性）和
    偶然不确定性（数据内在不确定性）。
    
    包含用于不确定性可视化、主动学习、模型校准和特征重要性分析的工具。
    """
    
    @staticmethod
    def draw_samples(mu, logvar, num_samples=10):
        """从正态分布中采样
        
        Args:
            mu: 均值 [batch_size, feature_dim]
            logvar: 对数方差 [batch_size, feature_dim]
            num_samples: 采样数量
            
        Returns:
            采样结果 [num_samples, batch_size, feature_dim]
        """
        # 计算标准差
        std = torch.exp(0.5 * logvar)
        
        # 生成随机噪声
        eps = torch.randn(num_samples, *mu.shape, device=mu.device)
        
        # 使用重参数化技巧生成样本
        return mu.unsqueeze(0) + eps * std.unsqueeze(0)

    @staticmethod
    def predictive_distribution(model, x, num_samples=10):
        """计算预测分布和不确定性估计
        
        Args:
            model: 模型
            x: 输入数据
            num_samples: 采样数量
            
        Returns:
            mean_prediction: 预测平均值 [batch_size, num_classes]
            uncertainty: 不确定性 [batch_size]
        """
        model.eval()
        predictions = []

        with torch.no_grad():
            # 获取特征
            z_i, z_s, mu, logvar = model.feature_extractor(x)

            # 进行多次采样
            z_s_samples = BayesianMonteCarlo.draw_samples(mu, logvar, num_samples)

            # 计算每个样本的预测
            for i in range(num_samples):
                z_s_i = z_s_samples[i]
                z_combined = torch.cat([z_s_i, z_i], dim=1)

                # 使用多域分类器进行预测
                class_logits = model.multi_classifier(z_combined)
                
                # 处理不同形式的输出
                if isinstance(class_logits, list):
                    # 将所有域的预测加权平均
                    domain_weights = F.softmax(model.domain_discriminator(z_s_i, z_i), dim=1)
                    class_probs = torch.zeros_like(class_logits[0])
                    for d, logits in enumerate(class_logits):
                        class_probs += domain_weights[:, d:d + 1] * F.softmax(logits, dim=1)
                else:
                    class_probs = F.softmax(class_logits, dim=1)

                predictions.append(class_probs)

        # 堆叠所有预测
        stacked_predictions = torch.stack(predictions, dim=0)  # [num_samples, batch_size, num_classes]
        
        # 计算预测平均
        mean_prediction = torch.mean(stacked_predictions, dim=0)  # [batch_size, num_classes]

        # 计算预测不确定性（熵）
        uncertainty = -torch.sum(mean_prediction * torch.log(mean_prediction + 1e-10), dim=1)

        return mean_prediction, uncertainty

    @staticmethod
    def decompose_uncertainty(model, x, num_samples=10, temperature=1.0):
        """将预测不确定性分解为认知不确定性和偶然不确定性
        
        Args:
            model: 模型
            x: 输入数据
            num_samples: 采样数量
            temperature: 温度参数
            
        Returns:
            mean_prediction: 预测平均值
            epistemic_uncertainty: 认知不确定性（模型不确定性）
            aleatoric_uncertainty: 偶然不确定性（数据不确定性）
        """
        model.eval()
        
        # 存储每个样本的预测概率
        sample_probs = []

        with torch.no_grad():
            # 获取特征
            z_i, z_s, mu, logvar = model.feature_extractor(x)

            # 进行多次采样
            z_s_samples = BayesianMonteCarlo.draw_samples(mu, logvar, num_samples)

            # 计算每个样本的预测
            for i in range(num_samples):
                z_s_i = z_s_samples[i]
                z_combined = torch.cat([z_s_i, z_i], dim=1)

                # 使用多域分类器进行预测
                class_logits = model.multi_classifier(z_combined)

                if isinstance(class_logits, list):
                    # 域加权平均
                    domain_weights = F.softmax(model.domain_discriminator(z_s_i, z_i) / temperature, dim=1)
                    class_probs = torch.zeros_like(F.softmax(class_logits[0], dim=1))
                    for d, logits in enumerate(class_logits):
                        class_probs += domain_weights[:, d:d + 1] * F.softmax(logits / temperature, dim=1)
                else:
                    class_probs = F.softmax(class_logits / temperature, dim=1)

                sample_probs.append(class_probs)

        # 堆叠所有样本的预测
        stacked_probs = torch.stack(sample_probs)  # [num_samples, batch_size, num_classes]

        # 贝叶斯模型平均 - 得到预测平均
        mean_probs = torch.mean(stacked_probs, dim=0)  # [batch_size, num_classes]

        # 分解不确定性
        # 认知不确定性（模型的不确定性）- 样本间的变异
        # 用KL散度计算样本预测与均值预测的差异
        epistemic_uncertainty = torch.stack([
            torch.sum(
                sample * torch.log(sample / (mean_probs + 1e-10) + 1e-10), 
                dim=1
            )
            for sample in stacked_probs
        ]).mean(dim=0)

        # 偶然不确定性（数据的内在不确定性）- 平均预测的熵
        aleatoric_uncertainty = -torch.sum(mean_probs * torch.log(mean_probs + 1e-10), dim=1)

        return mean_probs, epistemic_uncertainty, aleatoric_uncertainty

    @staticmethod
    def model_averaging(model, x, num_samples=10, temperature=1.0, alpha=0.5):
        """进行贝叶斯模型平均，并分解不确定性
        
        Args:
            model: 模型
            x: 输入数据
            num_samples: 采样数量
            temperature: 温度参数
            alpha: 混合参数
            
        Returns:
            adjusted_probs: 调整后的预测概率
            model_uncertainty: 模型不确定性
            data_uncertainty: 数据不确定性
        """
        # 获取预测分布和不确定性分解
        mean_probs, model_uncertainty, data_uncertainty = BayesianMonteCarlo.decompose_uncertainty(
            model, x, num_samples, temperature
        )
        
        # 根据不确定性调整预测
        # alpha控制调整程度：alpha越大则调整越小
        adjusted_probs = mean_probs ** alpha
        adjusted_probs = adjusted_probs / adjusted_probs.sum(dim=1, keepdim=True)
        
        return adjusted_probs, model_uncertainty, data_uncertainty

    @staticmethod
    def calibrate_predictions(predictions, temperature=1.0):
        """使用温度缩放校准预测
        
        Args:
            predictions: 模型预测 [batch_size, num_classes]
            temperature: 温度参数
            
        Returns:
            校准后的预测
        """
        # 温度缩放是后校准的简单有效方法
        # 较高的温度会使分布更均匀（降低置信度），较低的温度会使分布更尖锐（提高置信度）
        if isinstance(predictions, list):
            return [F.softmax(p / temperature, dim=1) for p in predictions]
        else:
            return F.softmax(predictions / temperature, dim=1)

    @staticmethod
    def ensemble_predictions(predictions, weights=None):
        """集成多个预测
        
        Args:
            predictions: 预测列表 [num_models, batch_size, num_classes]
            weights: 集成权重 [num_models]
            
        Returns:
            集成预测 [batch_size, num_classes]
        """
        if weights is None:
            # 如果没有提供权重，使用平均集成
            return torch.mean(torch.stack(predictions), dim=0)
        else:
            # 应用加权集成
            weights = torch.tensor(weights, device=predictions[0].device)
            weights = weights / weights.sum()  # 归一化权重
            
            weighted_sum = torch.zeros_like(predictions[0])
            for i, pred in enumerate(predictions):
                weighted_sum += weights[i] * pred
                
            return weighted_sum
    
    @staticmethod
    def bald_acquisition(model, x, num_samples=20):
        """计算Bayesian Active Learning by Disagreement (BALD) 获取函数
        
        BALD度量了模型对样本的不确定性，是预测熵与期望熵之差。
        高BALD值表明样本信息量大，适合用于主动学习。
        
        Args:
            model: 模型
            x: 输入数据
            num_samples: 采样数量
            
        Returns:
            bald_scores: BALD评分 [batch_size]
        """
        model.eval()
        predictions = []
        
        with torch.no_grad():
            # 获取特征
            z_i, z_s, mu, logvar = model.feature_extractor(x)
            
            # 进行多次采样
            z_s_samples = BayesianMonteCarlo.draw_samples(mu, logvar, num_samples)
            
            # 计算每个样本的预测
            for i in range(num_samples):
                z_s_i = z_s_samples[i]
                z_combined = torch.cat([z_s_i, z_i], dim=1)
                
                # 获取分类预测
                class_logits = model.multi_classifier(z_combined)
                
                # 处理输出格式
                if isinstance(class_logits, list):
                    domain_weights = F.softmax(model.domain_discriminator(z_s_i, z_i), dim=1)
                    class_probs = torch.zeros_like(F.softmax(class_logits[0], dim=1))
                    for d, logits in enumerate(class_logits):
                        class_probs += domain_weights[:, d:d+1] * F.softmax(logits, dim=1)
                else:
                    class_probs = F.softmax(class_logits, dim=1)
                
                predictions.append(class_probs)
            
            # 堆叠预测结果
            stacked_preds = torch.stack(predictions)  # [num_samples, batch_size, num_classes]
            
            # 计算平均预测
            mean_preds = torch.mean(stacked_preds, dim=0)  # [batch_size, num_classes]
            
            # 计算预测熵 (总不确定性)
            predictive_entropy = -torch.sum(mean_preds * torch.log(mean_preds + 1e-10), dim=1)
            
            # 计算期望熵 (偶然不确定性)
            expected_entropy = -torch.mean(
                torch.sum(stacked_preds * torch.log(stacked_preds + 1e-10), dim=2),
                dim=0
            )
            
            # BALD = 预测熵 - 期望熵 = 互信息 = 认知不确定性
            bald_scores = predictive_entropy - expected_entropy
            
            return bald_scores
    
    @staticmethod
    def uncertainty_sampling(model, unlabeled_loader, n_samples=10, method='bald', batch_size=None):
        """基于不确定性的样本选择
        
        用于主动学习场景，从未标记池中选择最不确定的样本进行标注。
        
        Args:
            model: 模型
            unlabeled_loader: 未标记数据加载器
            n_samples: 要选择的样本数量
            method: 不确定性度量方法 ('bald', 'entropy', 'variance')
            batch_size: 批处理大小，None则返回所有结果
            
        Returns:
            indices: 选择的样本索引
            scores: 对应的不确定性分数
        """
        model.eval()
        uncertainty_scores = []
        all_indices = []
        
        with torch.no_grad():
            for batch_idx, (inputs, _, indices) in enumerate(unlabeled_loader):
                # 确保indices存在，否则使用批次内索引
                if indices is None:
                    start_idx = batch_idx * unlabeled_loader.batch_size
                    indices = torch.arange(start_idx, start_idx + len(inputs))
                
                inputs = inputs.to(next(model.parameters()).device)
                all_indices.append(indices)
                
                # 根据选择的方法计算不确定性
                if method == 'bald':
                    scores = BayesianMonteCarlo.bald_acquisition(model, inputs, n_samples)
                elif method == 'entropy':
                    preds, uncertainty = BayesianMonteCarlo.predictive_distribution(model, inputs, n_samples)
                    scores = uncertainty
                elif method == 'variance':
                    # 采样并计算方差
                    z_i, z_s, mu, logvar = model.feature_extractor(inputs)
                    z_s_samples = BayesianMonteCarlo.draw_samples(mu, logvar, n_samples)
                    
                    all_preds = []
                    for i in range(n_samples):
                        z_combined = torch.cat([z_s_samples[i], z_i], dim=1)
                        logits = model.multi_classifier(z_combined)
                        if isinstance(logits, list):
                            # 使用第一个域的预测（简化）
                            probs = F.softmax(logits[0], dim=1)
                        else:
                            probs = F.softmax(logits, dim=1)
                        all_preds.append(probs)
                    
                    # 计算预测方差之和
                    stacked_preds = torch.stack(all_preds)  # [n_samples, batch, classes]
                    scores = torch.sum(torch.var(stacked_preds, dim=0), dim=1)
                else:
                    raise ValueError(f"未知的不确定性方法: {method}")
                
                uncertainty_scores.append(scores)
        
        # 合并所有批次的结果
        all_scores = torch.cat(uncertainty_scores)
        all_indices = torch.cat(all_indices)
        
        # 根据不确定性对样本排序
        _, sorted_idx = torch.sort(all_scores, descending=True)
        
        # 选择最不确定的n_samples个样本
        selected_indices = all_indices[sorted_idx[:n_samples]]
        selected_scores = all_scores[sorted_idx[:n_samples]]
        
        return selected_indices, selected_scores
    
    @staticmethod
    def compute_prediction_intervals(model, x, confidence=0.95, num_samples=50):
        """计算预测区间
        
        对回归任务，计算给定置信度的预测区间。
        
        Args:
            model: 模型
            x: 输入数据
            confidence: 置信水平 (0到1之间)
            num_samples: 采样数量
            
        Returns:
            y_mean: 预测均值
            lower_bound: 预测下界
            upper_bound: 预测上界
        """
        model.eval()
        predictions = []
        
        # 计算alpha值（双尾）
        alpha = (1 - confidence) / 2
        
        with torch.no_grad():
            # 获取特征
            z_i, z_s, mu, logvar = model.feature_extractor(x)
            
            # 进行多次采样
            z_s_samples = BayesianMonteCarlo.draw_samples(mu, logvar, num_samples)
            
            # 预测每个样本
            for i in range(num_samples):
                z_s_i = z_s_samples[i]
                z_combined = torch.cat([z_s_i, z_i], dim=1)
                
                # 对于回归任务，预测单一值而非概率分布
                # 假设模型有regression_head用于回归预测
                if hasattr(model, 'regression_head'):
                    pred = model.regression_head(z_combined)
                else:
                    # 如果没有专门的回归头，使用分类器输出的期望值
                    logits = model.multi_classifier(z_combined)
                    if isinstance(logits, list):
                        logits = logits[0]  # 使用第一个域的预测
                    
                    # 对于单值回归，可能是直接输出或者是加权平均
                    if logits.shape[1] == 1:
                        pred = logits
                    else:
                        # 如果是多值输出，计算期望值（适用于值回归或概率加权）
                        values = torch.arange(0, logits.shape[1], device=logits.device).float()
                        probs = F.softmax(logits, dim=1)
                        pred = torch.sum(probs * values.unsqueeze(0), dim=1, keepdim=True)
                
                predictions.append(pred)
            
            # 堆叠预测
            stacked_preds = torch.cat(predictions, dim=1)  # [batch_size, num_samples]
            
            # 计算均值和分位数
            y_mean = torch.mean(stacked_preds, dim=1)
            lower_bound = torch.quantile(stacked_preds, alpha, dim=1)
            upper_bound = torch.quantile(stacked_preds, 1 - alpha, dim=1)
            
            return y_mean, lower_bound, upper_bound
    
    @staticmethod
    def uncertainty_weighted_loss(predictions, targets, uncertainties, loss_fn, max_weight=10.0):
        """基于不确定性加权的损失函数
        
        使低不确定性样本具有更高权重，高不确定性样本具有更低权重。
        
        Args:
            predictions: 模型预测
            targets: 目标标签
            uncertainties: 样本不确定性评分
            loss_fn: 基础损失函数
            max_weight: 最大权重限制，防止样本权重过大
            
        Returns:
            加权损失
        """
        # 计算基础损失
        base_loss = loss_fn(predictions, targets)
        
        # 根据不确定性计算权重（不确定性越高，权重越低）
        weights = 1.0 / (uncertainties + 1e-8)
        
        # 权重归一化
        weights = weights / weights.mean()
        
        # 限制权重范围，防止极端值
        weights = torch.clamp(weights, min=1.0/max_weight, max=max_weight)
        
        # 应用权重
        weighted_loss = base_loss * weights
        
        # 返回平均加权损失
        return weighted_loss.mean()
    
    @staticmethod
    def reject_uncertain_predictions(predictions, uncertainties, threshold=0.5):
        """拒绝高不确定性预测
        
        建立一个拒绝机制，仅接受确定性足够高的预测，拒绝高不确定性预测。
        
        Args:
            predictions: 模型预测 [batch_size, num_classes]
            uncertainties: 不确定性分数 [batch_size]
            threshold: 拒绝阈值
            
        Returns:
            accepted_predictions: 接受的预测
            accepted_indices: 接受的样本索引
            rejected_indices: 拒绝的样本索引
        """
        # 找出不确定性低于阈值的样本索引
        accepted_mask = uncertainties < threshold
        rejected_mask = ~accepted_mask
        
        # 获取接受和拒绝的样本索引
        accepted_indices = torch.where(accepted_mask)[0]
        rejected_indices = torch.where(rejected_mask)[0]
        
        # 如果没有接受的预测，返回空结果
        if len(accepted_indices) == 0:
            return None, accepted_indices, rejected_indices
        
        # 仅保留接受的预测
        accepted_predictions = predictions[accepted_mask]
        
        return accepted_predictions, accepted_indices, rejected_indices
    
    @staticmethod
    def mc_dropout_forward(model, x, num_samples=10, dropout_rate=0.1):
        """使用MC Dropout进行前向传播
        
        作为替代的不确定性估计方法，使用Dropout在测试时作为贝叶斯近似。
        
        Args:
            model: 模型
            x: 输入数据
            num_samples: 采样数量
            dropout_rate: dropout率
            
        Returns:
            mean_prediction: 预测均值
            uncertainty: 不确定性评分
        """
        # 临时启用dropout
        model.train()  # 设置训练模式以启用dropout
        
        # 存储所有预测
        predictions = []
        
        # 临时设置所有dropout层的概率
        original_rates = {}
        for name, module in model.named_modules():
            if isinstance(module, nn.Dropout):
                original_rates[name] = module.p
                module.p = dropout_rate
        
        with torch.no_grad():
            for _ in range(num_samples):
                # 前向传播
                outputs = model(x)
                
                # 获取分类预测
                if isinstance(outputs, dict):
                    logits = outputs['class_logits']
                else:
                    logits = outputs
                
                # 获取概率
                if isinstance(logits, list):
                    # 使用第一个域的预测（简化）
                    probs = F.softmax(logits[0], dim=1)
                else:
                    probs = F.softmax(logits, dim=1)
                
                predictions.append(probs)
        
        # 恢复原始dropout率
        for name, module in model.named_modules():
            if isinstance(module, nn.Dropout) and name in original_rates:
                module.p = original_rates[name]
        
        # 恢复评估模式
        model.eval()
        
        # 堆叠预测结果
        stacked_preds = torch.stack(predictions)  # [num_samples, batch_size, num_classes]
        
        # 计算平均预测
        mean_prediction = torch.mean(stacked_preds, dim=0)
        
        # 计算不确定性（熵）
        uncertainty = -torch.sum(mean_prediction * torch.log(mean_prediction + 1e-10), dim=1)
        
        return mean_prediction, uncertainty
    
    @staticmethod
    def confidence_intervals_for_classification(predictions, confidence_level=0.95):
        """计算分类任务的置信区间
        
        Args:
            predictions: 多次采样的分类预测 [num_samples, batch_size, num_classes]
            confidence_level: 置信水平 (0到1之间)
            
        Returns:
            mean_probs: 平均预测概率
            lower_bound: 下置信界
            upper_bound: 上置信界
            ci_width: 置信区间宽度 (不确定性指标)
        """
        # 确保输入是合适的维度
        if len(predictions.shape) != 3:
            raise ValueError("Predictions should have shape [num_samples, batch_size, num_classes]")
            
        num_samples, batch_size, num_classes = predictions.shape
        
        # 计算alpha值（双尾）
        alpha = (1 - confidence_level) / 2
        lower_percentile = alpha * 100
        upper_percentile = (1 - alpha) * 100
        
        # 计算平均预测概率
        mean_probs = torch.mean(predictions, dim=0)  # [batch_size, num_classes]
        
        # 计算每个类别的置信区间
        lower_bound = torch.zeros_like(mean_probs)
        upper_bound = torch.zeros_like(mean_probs)
        
        for b in range(batch_size):
            for c in range(num_classes):
                class_probs = predictions[:, b, c]  # [num_samples]
                lower_bound[b, c] = torch.quantile(class_probs, alpha)
                upper_bound[b, c] = torch.quantile(class_probs, 1 - alpha)
        
        # 计算置信区间宽度
        ci_width = upper_bound - lower_bound
        
        return mean_probs, lower_bound, upper_bound, ci_width
    
    @staticmethod
    def decision_boundary_uncertainty(model, input_range=(-5, 5), resolution=100, feature_dims=(0, 1)):
        """可视化二维决策边界和不确定性区域
        
        Args:
            model: 模型
            input_range: 输入范围元组 (min, max)
            resolution: 网格分辨率
            feature_dims: 用于可视化的两个特征维度
            
        Returns:
            决策边界和不确定性数据
        """
        import numpy as np
        import matplotlib.pyplot as plt
        
        # 创建网格
        x1 = np.linspace(input_range[0], input_range[1], resolution)
        x2 = np.linspace(input_range[0], input_range[1], resolution)
        X1, X2 = np.meshgrid(x1, x2)
        
        # 准备网格点
        grid_points = np.zeros((resolution * resolution, 2))
        grid_points[:, 0] = X1.flatten()
        grid_points[:, 1] = X2.flatten()
        
        # 转换为张量
        device = next(model.parameters()).device
        grid_tensor = torch.tensor(grid_points, dtype=torch.float32, device=device)
        
        # 获取预测和不确定性
        with torch.no_grad():
            predictions, uncertainties = BayesianMonteCarlo.predictive_distribution(model, grid_tensor)
        
        # 转换为numpy
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
        if isinstance(uncertainties, torch.Tensor):
            uncertainties = uncertainties.cpu().numpy()
            
        # 获取预测类别和不确定性
        if predictions.shape[1] > 1:
            # 多分类情况
            predicted_class = np.argmax(predictions, axis=1)
        else:
            # 二分类情况
            predicted_class = (predictions > 0.5).astype(int)
            
        # 重塑为网格形式
        decision_boundary = predicted_class.reshape(resolution, resolution)
        uncertainty_map = uncertainties.reshape(resolution, resolution)
        
        # 创建可视化
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 绘制决策边界
        im1 = ax1.pcolormesh(X1, X2, decision_boundary, cmap='coolwarm', alpha=0.8, shading='auto')
        fig.colorbar(im1, ax=ax1, label='Predicted Class')
        ax1.set_title('Decision Boundary')
        ax1.set_xlabel(f'Feature {feature_dims[0]}')
        ax1.set_ylabel(f'Feature {feature_dims[1]}')
        
        # 绘制不确定性映射
        im2 = ax2.pcolormesh(X1, X2, uncertainty_map, cmap='viridis', alpha=0.8, shading='auto')
        fig.colorbar(im2, ax=ax2, label='Uncertainty')
        ax2.set_title('Uncertainty Map')
        ax2.set_xlabel(f'Feature {feature_dims[0]}')
        ax2.set_ylabel(f'Feature {feature_dims[1]}')
        
        plt.tight_layout()
        
        return {
            'fig': fig,
            'grid_x': X1,
            'grid_y': X2,
            'decision_boundary': decision_boundary,
            'uncertainty_map': uncertainty_map
        }
    
    @staticmethod
    def sensitivity_analysis(model, x, num_samples=10, feature_dims=None, std_scale=0.1):
        """敏感性分析：评估哪些特征对预测不确定性贡献最大
        
        Args:
            model: 模型
            x: 输入数据样本
            num_samples: 蒙特卡洛采样次数
            feature_dims: 要分析的特征维度列表，None表示全部
            std_scale: 特征扰动的标准差缩放
            
        Returns:
            特征敏感性分数
        """
        device = x.device
        batch_size = x.shape[0]
        
        # 确定特征维度
        if feature_dims is None:
            if len(x.shape) == 2:
                feature_dims = list(range(x.shape[1]))
            elif len(x.shape) == 4:  # 图像数据
                # 对于图像，使用通道维度
                feature_dims = list(range(x.shape[1]))
            else:
                raise ValueError(f"Unsupported input shape: {x.shape}")
                
        # 获取基准预测和不确定性
        base_preds, base_uncertainty = BayesianMonteCarlo.predictive_distribution(model, x, num_samples)
        
        # 逐个特征进行扰动分析
        feature_sensitivity = {}
        
        for feat_dim in feature_dims:
            # 创建扰动数据
            if len(x.shape) == 2:
                # 标准表格数据
                x_perturbed = x.clone()
                std_value = torch.std(x[:, feat_dim]) * std_scale
                x_perturbed[:, feat_dim] += torch.randn(batch_size, device=device) * std_value
            elif len(x.shape) == 4:
                # 图像数据
                x_perturbed = x.clone()
                std_value = torch.std(x[:, feat_dim]) * std_scale
                # 对整个通道应用相同的噪声
                channel_noise = torch.randn(batch_size, 1, 1, device=device) * std_value
                x_perturbed[:, feat_dim] += channel_noise.unsqueeze(-1)
            
            # 获取扰动后的预测和不确定性
            perturbed_preds, perturbed_uncertainty = BayesianMonteCarlo.predictive_distribution(
                model, x_perturbed, num_samples
            )
            
            # 计算不确定性变化
            uncertainty_change = torch.mean(torch.abs(perturbed_uncertainty - base_uncertainty))
            
            # 计算预测变化
            if base_preds.shape[1] > 1:
                # 多分类：使用KL散度
                pred_change = torch.mean(F.kl_div(
                    F.log_softmax(perturbed_preds, dim=1), 
                    F.softmax(base_preds, dim=1),
                    reduction='batchmean'
                ))
            else:
                # 二分类或回归：使用均方差
                pred_change = torch.mean((perturbed_preds - base_preds) ** 2)
                
            # 组合不确定性和预测变化
            sensitivity = (uncertainty_change + pred_change) / 2
            
            feature_sensitivity[feat_dim] = sensitivity.item()
            
        # 归一化敏感性分数
        total_sensitivity = sum(feature_sensitivity.values())
        if total_sensitivity > 0:
            for feat in feature_sensitivity:
                feature_sensitivity[feat] /= total_sensitivity
                
        return feature_sensitivity
    
    @staticmethod
    def visualize_uncertainty_distribution(uncertainties, predictions=None, targets=None, bins=20, figsize=(10, 8)):
        """可视化不确定性分布
        
        Args:
            uncertainties: 不确定性评分
            predictions: 预测类别或值（可选）
            targets: 真实标签或值（可选）
            bins: 直方图bins数量
            figsize: 图形大小
            
        Returns:
            matplotlib figure对象
        """
        import matplotlib.pyplot as plt
        import numpy as np
        
        fig = plt.figure(figsize=figsize)
        
        # 转换为numpy数组
        if isinstance(uncertainties, torch.Tensor):
            uncertainties = uncertainties.detach().cpu().numpy()
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.detach().cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.detach().cpu().numpy()
            
        # 创建子图
        if predictions is not None and targets is not None:
            ax1 = fig.add_subplot(2, 2, 1)
            ax2 = fig.add_subplot(2, 2, 2)
            ax3 = fig.add_subplot(2, 2, 3)
            ax4 = fig.add_subplot(2, 2, 4)
        else:
            ax1 = fig.add_subplot(1, 1, 1)
            
        # 绘制不确定性分布
        ax1.hist(uncertainties, bins=bins, alpha=0.7, color='blue')
        ax1.set_title('Uncertainty Distribution')
        ax1.set_xlabel('Uncertainty')
        ax1.set_ylabel('Frequency')
        
        # 如果提供了预测和目标，分析不确定性与准确率的关系
        if predictions is not None and targets is not None:
            # 计算预测是否正确
            if predictions.ndim > 1 and predictions.shape[1] > 1:
                # 对于分类任务，获取预测类别
                preds = np.argmax(predictions, axis=1)
            else:
                preds = predictions
                
            correct = (preds == targets)
            
            # 绘制正确和错误预测的不确定性分布
            ax2.hist(uncertainties[correct], bins=bins, alpha=0.7, color='green', label='Correct')
            ax2.hist(uncertainties[~correct], bins=bins, alpha=0.7, color='red', label='Incorrect')
            ax2.set_title('Uncertainty by Prediction Correctness')
            ax2.set_xlabel('Uncertainty')
            ax2.set_ylabel('Frequency')
            ax2.legend()
            
            # 对不确定性进行分组
            uncertainty_thresholds = np.linspace(np.min(uncertainties), np.max(uncertainties), bins)
            accuracies = []
            bin_sizes = []
            
            for i in range(len(uncertainty_thresholds) - 1):
                mask = (uncertainties >= uncertainty_thresholds[i]) & (uncertainties < uncertainty_thresholds[i+1])
                if np.sum(mask) > 0:
                    accuracies.append(np.mean(correct[mask]))
                    bin_sizes.append(np.sum(mask))
                else:
                    accuracies.append(0)
                    bin_sizes.append(0)
                    
            # 绘制不确定性与准确率的关系
            ax3.plot([(uncertainty_thresholds[i] + uncertainty_thresholds[i+1])/2 for i in range(len(uncertainty_thresholds)-1)], 
                    accuracies, 'o-', color='purple')
            ax3.set_title('Accuracy vs. Uncertainty')
            ax3.set_xlabel('Uncertainty')
            ax3.set_ylabel('Accuracy')
            ax3.set_ylim([-0.05, 1.05])
            
            # 绘制累积图：保留低不确定性样本的性能
            sorted_indices = np.argsort(uncertainties)
            cum_accuracies = [np.mean(correct[sorted_indices[:i+1]]) for i in range(len(sorted_indices))]
            retention_rates = [(i+1)/len(sorted_indices) for i in range(len(sorted_indices))]
            
            ax4.plot(retention_rates, cum_accuracies, color='orange')
            ax4.set_title('Accuracy vs. Retention Rate')
            ax4.set_xlabel('Retention Rate')
            ax4.set_ylabel('Accuracy')
            ax4.set_xlim([-0.05, 1.05])
            ax4.set_ylim([-0.05, 1.05])
            
        plt.tight_layout()
        return fig
    
    @staticmethod
    def calibration_diagram(predictions, targets, n_bins=10, figsize=(10, 5)):
        """生成校准图，评估模型概率校准质量
        
        Args:
            predictions: 预测概率 [n_samples, n_classes] 或 [n_samples]
            targets: 真实标签 [n_samples]
            n_bins: 分箱数量
            figsize: 图形大小
            
        Returns:
            matplotlib figure对象，包含可靠性图和校准直方图
        """
        import matplotlib.pyplot as plt
        import numpy as np
        
        # 转换为numpy数组
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.detach().cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.detach().cpu().numpy()
            
        # 确保预测为概率
        if predictions.ndim > 1 and predictions.shape[1] > 1:
            # 多类分类，获取每个样本的最大概率
            confidences = np.max(predictions, axis=1)
            pred_classes = np.argmax(predictions, axis=1)
            accuracies = (pred_classes == targets)
        else:
            # 二分类或已经提供的是置信度
            confidences = predictions.ravel()
            accuracies = (confidences > 0.5) == targets
            
        # 创建图形
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # 可靠性图（校准曲线）
        bin_edges = np.linspace(0., 1. + 1e-8, n_bins + 1)
        bin_indices = np.digitize(confidences, bin_edges) - 1
        bin_indices = np.clip(bin_indices, 0, n_bins - 1)
        
        bin_confidences = np.zeros(n_bins)
        bin_accuracies = np.zeros(n_bins)
        bin_counts = np.zeros(n_bins)
        
        for i in range(n_bins):
            mask = (bin_indices == i)
            if np.sum(mask) > 0:
                bin_confidences[i] = np.mean(confidences[mask])
                bin_accuracies[i] = np.mean(accuracies[mask])
                bin_counts[i] = np.sum(mask)
            
        # 绘制可靠性图
        ax1.plot([0, 1], [0, 1], 'k--', label='Perfectly Calibrated')
        ax1.plot(bin_confidences, bin_accuracies, 'o-', color='red', label='Model')
        ax1.set_xlabel('Confidence')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Reliability Diagram')
        ax1.legend(loc='lower right')
        ax1.set_xlim([0, 1])
        ax1.set_ylim([0, 1])
        ax1.grid(True)
        
        # 计算期望校准误差 (ECE)
        ece = np.sum(bin_counts * np.abs(bin_confidences - bin_accuracies)) / np.sum(bin_counts)
        
        # 计算最大校准误差 (MCE)
        mce = np.max(np.abs(bin_confidences - bin_accuracies))
        
        # 校准直方图
        width = 1.0 / n_bins
        bin_centers = bin_edges[:-1] + width / 2
        ax2.bar(bin_centers, bin_counts, width=width, alpha=0.3, color='blue', edgecolor='black')
        ax2.set_xlabel('Confidence Bin')
        ax2.set_ylabel('Samples Count')
        ax2.set_title(f'Calibration Histogram\nECE: {ece:.4f}, MCE: {mce:.4f}')
        
        plt.tight_layout()
        return fig, (ece, mce)
    
    @staticmethod
    def optimal_decision_threshold(model, x, targets, criterion='f1', num_samples=20):
        """基于不确定性找到最优决策阈值
        
        Args:
            model: 模型
            x: 输入数据
            targets: 目标标签
            criterion: 优化标准，'f1', 'accuracy', 'precision', 'recall', 或 'balanced'
            num_samples: 采样数量
            
        Returns:
            最优阈值和对应的性能指标
        """
        import numpy as np
        from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
        
        # 获取预测和不确定性
        probs, uncertainties = BayesianMonteCarlo.predictive_distribution(model, x, num_samples)
        
        if isinstance(targets, torch.Tensor):
            targets = targets.cpu().numpy()
        if isinstance(probs, torch.Tensor):
            probs = probs.detach().cpu().numpy()
        if isinstance(uncertainties, torch.Tensor):
            uncertainties = uncertainties.detach().cpu().numpy()
            
        # 为多分类任务进行调整
        if probs.shape[1] > 2:
            # 对于多分类，我们通常不使用不确定性阈值而是直接使用argmax
            return None, None
            
        # 二分类任务：尝试不同的不确定性阈值
        thresholds = np.linspace(np.min(uncertainties), np.max(uncertainties), 50)
        best_score = -float('inf')
        best_threshold = None
        results = []
        
        for threshold in thresholds:
            # 根据不确定性阈值筛选样本
            mask = uncertainties <= threshold
            if np.sum(mask) < 5:  # 确保至少有几个样本
                continue
                
            # 根据筛选后的样本评估性能
            if criterion == 'f1':
                score = f1_score(targets[mask], probs[mask, 1] > 0.5)
            elif criterion == 'accuracy':
                score = accuracy_score(targets[mask], probs[mask, 1] > 0.5)
            elif criterion == 'precision':
                score = precision_score(targets[mask], probs[mask, 1] > 0.5)
            elif criterion == 'recall':
                score = recall_score(targets[mask], probs[mask, 1] > 0.5)
            elif criterion == 'balanced':
                # 平衡准确率和样本覆盖率
                acc = accuracy_score(targets[mask], probs[mask, 1] > 0.5)
                coverage = np.sum(mask) / len(targets)
                score = 2 * acc * coverage / (acc + coverage)  # 调和平均
            else:
                raise ValueError(f"Unknown criterion: {criterion}")
                
            results.append((threshold, score, np.sum(mask) / len(targets)))
            
            if score > best_score:
                best_score = score
                best_threshold = threshold
                
        # 返回最优阈值和对应的性能
        return best_threshold, results
