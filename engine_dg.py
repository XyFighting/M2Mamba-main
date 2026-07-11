# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
"""
Train and eval functions used in main.py
"""
import math
import sys
from typing import Iterable, Optional

import torch

import timm
from timm.data import Mixup
from timm.utils import accuracy, ModelEma

from losses import DistillationLoss
import utils as utils


# def compute_cov_penalty(model, cov_weight=0.01):
#     """
#     Compute covariance penalty from all SS2D modules in the model.
    
#     Args:
#         model: The VMamba model
#         cov_weight: Weight for the covariance penalty
        
#     Returns:
#         Aggregated covariance penalty term
#     """
#     penalty = 0.0
#     penalty_count = 0
    
#     # Collect covariance information from all SS2D modules
#     for module in model.modules():
#         if hasattr(module, 'cov_info') and module.cov_info is not None:
#             C = module.cov_info['C']  # B, K, N, L
#             Bx = module.cov_info['Bx']  # B, K, D, N
            
#             B, K = C.shape[:2]
            
#             # Use reshape instead of view for non-contiguous tensors
#             C_flat = C.reshape(B * K, -1, C.size(-1))  # (B*K), N, L
#             Bx_flat = Bx.reshape(B * K, Bx.size(2), -1)  # (B*K), D, N
            
#             # Center the variables
#             C_mean = C_flat.mean(dim=2, keepdim=True)  # (B*K), N, 1
#             Bx_mean = Bx_flat.mean(dim=1, keepdim=True)  # (B*K), 1, N
            
#             C_centered = C_flat - C_mean  # (B*K), N, L
#             # Fix: Don't transpose Bx_mean, let broadcasting handle the dimension alignment
#             Bx_centered = Bx_flat - Bx_mean  # (B*K), D, N
            
#             # Calculate covariance matrices
#             for i in range(C_centered.size(1)):
#                 # For each state dimension, compute covariance between C and Bx
#                 c_i = C_centered[:, i, :]  # (B*K), L
#                 bx_i = Bx_centered[:, :, i]  # (B*K), D
                
#                 # Compute outer product as covariance approximation
#                 cov_i = torch.bmm(c_i.unsqueeze(2), bx_i.unsqueeze(1))  # (B*K), L, D
                
#                 # Compute Frobenius norm squared (sum of squares of all elements)
#                 penalty += torch.sum(cov_i ** 2) / (B * K)
#                 penalty_count += 1
    
#     # Average the penalty over all modules and apply weight
#     if penalty_count > 0:
#         penalty = cov_weight * penalty / penalty_count
    
#     return 0.0001*penalty


def train_one_epoch(model: torch.nn.Module, criterion: DistillationLoss,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, amp_autocast, max_norm: float = 0,
                    model_ema: Optional[ModelEma] = None, mixup_fn: Optional[Mixup] = None,
                    set_training_mode=True, args=None):
    model.train(set_training_mode)
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 10

    if args.cosub:
        criterion = torch.nn.BCEWithLogitsLoss()
    # cov_penalty_weight = 0.0001

    for (samples, targets), domains in metric_logger.log_every(data_loader, print_freq, header):

        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)

        if args.cosub:
            samples = torch.cat((samples, samples), dim=0)

        if args.bce_loss:
            targets = targets.gt(0.0).type(targets.dtype)

        with amp_autocast():
            # outputs = model(samples, if_random_cls_token_position=args.if_random_cls_token_position,
            #                 if_random_token_rank=args.if_random_token_rank)
            outputs = model(samples)
            # outputs = model(samples)
            if not args.cosub:
                loss = criterion(samples, outputs, targets)
            else:
                outputs = torch.split(outputs, outputs.shape[0] // 2, dim=0)
                loss = 0.25 * criterion(outputs[0], targets)
                loss = loss + 0.25 * criterion(outputs[1], targets)
                loss = loss + 0.25 * criterion(outputs[0], outputs[1].detach().sigmoid())
                loss = loss + 0.25 * criterion(outputs[1], outputs[0].detach().sigmoid())

        if args.if_nan2num:
            with amp_autocast():
                loss = torch.nan_to_num(loss)
        # cov_penalty = compute_cov_penalty(model, cov_penalty_weight)
        
        loss = loss # + cov_penalty
        # metric_logger.update(cov_penalty=cov_penalty.item())
        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            if args.if_continue_inf:
                optimizer.zero_grad()
                continue
            else:
                sys.exit(1)

        optimizer.zero_grad()

        # this attribute is added by timm on one optimizer (adahessian)
        if isinstance(loss_scaler, timm.utils.NativeScaler):
            is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
            loss_scaler(loss, optimizer, clip_grad=max_norm,
                        parameters=model.parameters(), create_graph=is_second_order)
        else:
            loss.backward()
            if max_norm != None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()

        torch.cuda.synchronize()
        if model_ema is not None:
            model_ema.update(model)

        metric_logger.update(loss=loss_value)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(data_loader, model, device, amp_autocast, header='Test:'):
    criterion = torch.nn.CrossEntropyLoss()

    metric_logger = utils.MetricLogger(delimiter="  ")

    # switch to evaluation mode
    model.eval()

    for (images, target, _), _ in metric_logger.log_every(data_loader, 200, header):
        images = images.to(device, non_blocking=True)

        target = target.to(device, non_blocking=True)

        with amp_autocast():
            output = model(images)
            loss = criterion(output, target)

        acc1, acc5 = accuracy(output, target, topk=(1, 5))

        batch_size = images.shape[0]
        metric_logger.update(loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
        metric_logger.meters['acc5'].update(acc5.item(), n=batch_size)
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f} loss {losses.global_avg:.3f}'
          .format(top1=metric_logger.acc1, top5=metric_logger.acc5, losses=metric_logger.loss))

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
