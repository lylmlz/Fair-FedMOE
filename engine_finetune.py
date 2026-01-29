import os
import csv
import time

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from typing import Iterable, Optional
from timm.data import Mixup
from timm.utils import accuracy
from sklearn.metrics import (
    accuracy_score, roc_auc_score
)
from pycm import ConfusionMatrix
import utils.misc as misc
import utils.lr_sched as lr_sched
from fairlearn.metrics import *
from utils.eval_metric import *


def train_one_epoch(
        model: torch.nn.Module,
        criterion: torch.nn.Module,
        data_loader: Iterable,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        epoch: int,
        loss_scaler,
        max_norm: float = 0,
        mixup_fn: Optional[Mixup] = None,
        log_writer=None,
        args=None,
):
    """Train the model for one epoch."""
    model.train(True)

    raw_model = model.module if hasattr(model, 'module') else model
    head_keywords = getattr(raw_model, 'head_keywords', ['attribute_experts'])

    if args.model in ['RETFound_prototype_MoE', 'DINOv3_prototype_MoE']:
        from utils.imbalance_loss import SupConLossWithPrototypes
        contrast_criterion = SupConLossWithPrototypes(model.temperature)

    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))

    print_freq, accum_iter = 20, args.accum_iter
    optimizer.zero_grad(set_to_none=True)

    if log_writer:
        print(f'log_dir: {log_writer.log_dir}')

    for data_iter_step, batch_data in enumerate(metric_logger.log_every(data_loader, print_freq, f'Epoch: [{epoch}]')):
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        if args.fairness:
            samples, targets, attr = batch_data
            samples, targets, attr = samples.to(device, non_blocking=True), targets.to(device, non_blocking=True), attr.to(device, non_blocking=True)
        else:
            samples, targets = batch_data
            samples, targets = samples.to(device, non_blocking=True), targets.to(device, non_blocking=True)

        if mixup_fn:
            samples, targets = mixup_fn(samples, targets)

        with torch.amp.autocast('cuda'):
            if args.model in ['RETFound_prototype_MoE', 'DINOv3_prototype_MoE']:
                outputs, features = model(samples, return_features=True, targets=targets, update_stats=True)
            else:
                outputs = model(samples)

            cls_loss = criterion(outputs, targets)

            if args.model in ['RETFound_prototype_MoE', 'DINOv3_prototype_MoE']:
                contrast_loss = contrast_criterion(features, model.attribute_prototypes, attr, model.attribute_mappings)
                proto_reg_loss = compute_prototype_regularization(model)
                loss = cls_loss + args.contrast_loss_weight * contrast_loss + args.proto_reg_weight * proto_reg_loss
                if (epoch >= args.warmup_epochs and args.task_column == "glaucoma_category") or args.task_column == "final_icdr_binary":
                    sign_loss = torch.tensor(0.0, device=device)
                    if hasattr(model, 'initial_sign_masks') and hasattr(args, 'lambda_sign'):
                        for name, param in model.named_parameters():
                            if name in model.initial_sign_masks:
                                mask = model.initial_sign_masks[name]
                                sign_loss += torch.sum(torch.relu(-mask * param))

                        loss += args.lambda_sign * sign_loss

                    l1_loss = torch.tensor(0.0, device=device)
                    if hasattr(args, 'lambda_l1'):
                        for name, param in model.named_parameters():
                            if any(k in name for k in head_keywords) and 'bias' not in name and param.requires_grad:
                                l1_loss += torch.sum(torch.abs(param))
                        
                        loss += args.lambda_l1 * l1_loss
            else:
                loss = cls_loss

        loss_value = loss.item()
        loss /= accum_iter

        loss_scaler(loss, optimizer, clip_grad=max_norm, parameters=model.parameters(), create_graph=False, update_grad=(data_iter_step + 1) % accum_iter == 0)
        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad(set_to_none=True)

        torch.cuda.synchronize()
        metric_logger.update(cls_loss=cls_loss)
        if args.model in ['RETFound_prototype_MoE', 'DINOv3_prototype_MoE']:
            if (epoch >= args.warmup_epochs and args.task_column == "glaucoma_category") or args.task_column == "final_icdr_binary":
                metric_logger.update(sign_loss=args.lambda_sign * sign_loss.item())
                metric_logger.update(l1_loss=args.lambda_l1 * l1_loss.item())
            metric_logger.update(contrast_loss=args.contrast_loss_weight * contrast_loss)
            metric_logger.update(proto_reg_loss=args.proto_reg_weight * proto_reg_loss)
        metric_logger.update(loss=loss_value)
        min_lr = 10.
        max_lr = 0.
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])
            max_lr = max(max_lr, group["lr"])

        metric_logger.update(lr=max_lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            """ We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('loss/train', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('lr', max_lr, epoch_1000x)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def compute_prototype_regularization(model):
    total_loss = 0.0
    num_attrs = 0

    for attr_name, prototypes in model.attribute_prototypes.items():
        prototypes_norm = torch.nn.functional.normalize(prototypes, dim=1)
        sim_matrix = torch.mm(prototypes_norm, prototypes_norm.T)

        identity = torch.eye(prototypes.size(0), device=prototypes.device)
        diversity_loss = torch.mean((sim_matrix - identity) ** 2)

        total_loss += diversity_loss
        num_attrs += 1

    return total_loss / num_attrs


@torch.no_grad()
def evaluate(data_loader, model, device, args, epoch, mode, num_class, log_writer, fair_attr_dict, federated=False):
    """Evaluate the model."""
    criterion = nn.CrossEntropyLoss()
    metric_logger = misc.MetricLogger(delimiter="  ")
    os.makedirs(os.path.join(args.output_dir, args.task), exist_ok=True)

    model.eval()
    true_onehot, pred_onehot, true_labels, pred_labels, pred_softmax, attrs = [], [], [], [], [], []
    aucs_by_group = {}

    for batch in metric_logger.log_every(data_loader, 10, f'{mode}:'):
        if args.fairness:
            images, target, attr = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True), \
            batch[2].to(device, non_blocking=True)
        else:
            images, target = batch[0].to(device, non_blocking=True), batch[-1].to(device, non_blocking=True)
        target_onehot = F.one_hot(target.to(torch.int64), num_classes=num_class)

        with torch.amp.autocast('cuda'):
            if args.model in ['RETFound_prototype_MoE', 'DINOv3_prototype_MoE']:
                output = model(images, return_features=False)
            else:
                output = model(images)
            loss = criterion(output, target)

        output_ = nn.Softmax(dim=1)(output)
        output_label = output_.argmax(dim=1)
        output_onehot = F.one_hot(output_label.to(torch.int64), num_classes=num_class)

        metric_logger.update(loss=loss.item())
        true_onehot.extend(target_onehot.cpu().numpy())
        pred_onehot.extend(output_onehot.detach().cpu().numpy())
        true_labels.extend(target.cpu().numpy())
        pred_labels.extend(output_label.detach().cpu().numpy())
        pred_softmax.extend(output_.detach().cpu().numpy())
        if args.fairness:
            attrs.extend(attr.cpu().numpy())

    accuracy = accuracy_score(true_labels, pred_labels)
    roc_auc = roc_auc_score(true_onehot, pred_softmax, multi_class='ovr', average='macro')

    es_acc, eod, es_auc = 0, 0, 0

    true_labels = np.array(true_labels)
    pred_labels = np.array(pred_labels)
    pred_softmax = np.array(pred_softmax)
    true_onehot = np.array(true_onehot)
    pred_onehot = np.array(pred_onehot)

    if args.fairness:
        attrs = np.array(attrs)
        if data_loader.dataset.is_single_attribute:
            mask = attrs != -1
            attrs = attrs[mask]
        else:
            mask = (attrs != -1).all(axis=1)
            ori_attrs = attrs = attrs[mask]
            weights = np.power(10, np.arange(attrs.shape[1]))
            group_ids = attrs = np.dot(attrs, weights)
            group_dict = {
                group_id: tuple(int(x) for x in data)
                for group_id, data in zip(group_ids, ori_attrs)
            }

        true_labels = true_labels[mask]
        pred_labels = pred_labels[mask]
        pred_softmax = pred_softmax[mask]
        true_onehot = true_onehot[mask]
        pred_onehot = pred_onehot[mask]

        if num_class == 2:
            eod = equalized_odds_difference(true_labels, pred_labels, sensitive_features=attrs)
            es_acc = equity_scaled_accuracy(pred_softmax, true_labels, attrs)
            pred_probs = pred_softmax[:, 1] if pred_softmax.ndim > 1 else pred_softmax
            _, es_auc, aucs_by_group = equity_scaled_AUC(pred_probs, true_labels, attrs, num_classes=num_class)
            ies_acc = intersect_equity_scaled_accuracy(pred_labels, true_labels, attrs)
            ies_auc, aucs_by_group = intersect_equity_scaled_AUC(pred_probs, true_labels, attrs)
        elif num_class > 2:
            eod = multiclass_equalized_odds(pred_softmax, true_labels, attrs)
            es_acc = equity_scaled_accuracy(pred_softmax, true_labels, attrs)
            _, es_auc, aucs_by_group = equity_scaled_AUC(pred_softmax, true_labels, attrs, num_classes=num_class)

    score = np.nanmean([v for v in [ies_acc, ies_auc] if not math.isnan(v)])
    if log_writer:
        for metric_name, value in zip(
                ['accuracy', 'roc_auc', 'score', 'eod', 'es_acc', 'es_auc', 'ies_acc', 'ies_auc'],
                [accuracy, roc_auc, score, eod, es_acc, es_auc, ies_acc, ies_auc]):
            log_writer.add_scalar(f'perf/{metric_name}', value, epoch)

    print(f'val loss: {metric_logger.meters["loss"].global_avg}')
    print(f'Accuracy: {accuracy:.4f}, ROC AUC: {roc_auc:.4f}, Score: {score:.4f}, eod: {eod:.4f}, es_acc: {es_acc:.4f}, es_auc: {es_auc:.4f}, ies_acc:{ies_acc:.4f}, ies_auc:{ies_auc:.4f}')
    if args.fairness:
        if data_loader.dataset.is_single_attribute:
            aucs_by_group = {
                fair_attr_dict[list(args.attribute_columns.keys())[0]][int(k)]: round(float(v), 4) if not np.isnan(
                    v) else float(v) for k, v in aucs_by_group.items()}
        else:
            aucs_by_group_new = {}
            for key, value in aucs_by_group.items():
                if not np.isnan(value):
                    v = round(float(value), 4)
                else:
                    v = float(value)
                k = None
                for fair_attr in range(len(group_dict[int(key)])):
                    if fair_attr == 0:
                        k = fair_attr_dict[list(args.attribute_columns.keys())[fair_attr]][
                            group_dict[int(key)][fair_attr]]
                    else:
                        k += f' & {fair_attr_dict[list(args.attribute_columns.keys())[fair_attr]][group_dict[int(key)][fair_attr]]}'
                aucs_by_group_new[k] = v
            aucs_by_group = aucs_by_group_new
        print(f'aucs_by_group: {aucs_by_group}')

    metric_logger.synchronize_between_processes()

    results_normal_path = os.path.join(args.output_dir, args.task, f'metrics_normal_{mode}.csv')
    file_normal_exists = os.path.isfile(results_normal_path)
    with open(results_normal_path, 'a', newline='', encoding='utf8') as cfa:
        wf = csv.writer(cfa)
        if not file_normal_exists:
            wf.writerow(['val_loss', 'accuracy', 'roc_auc'])
        wf.writerow(
            [metric_logger.meters["loss"].global_avg, accuracy, roc_auc])

    if args.fairness:
        results_fairness_path = os.path.join(args.output_dir, args.task, f'metrics_fairness_{mode}.csv')
        file_fairness_exists = os.path.isfile(results_fairness_path)
        with open(results_fairness_path, 'a', newline='', encoding='utf8') as cfa:
            wf = csv.writer(cfa)
            if not file_fairness_exists:
                fairness_name_list = ['accuracy', 'roc_auc', 'eod', 'es_acc', 'es_auc', 'ies_acc', 'ies_auc']
                for key in list(aucs_by_group.keys()):
                    fairness_name_list.append(f'{key}_auc')
                wf.writerow(fairness_name_list)
            fairness_value_list = [round(float(accuracy), 4), round(float(roc_auc), 4), round(float(eod), 4), round(float(es_acc), 4), round(float(es_auc), 4) if not np.isnan(es_auc) else float(es_auc), round(float(ies_acc), 4), round(float(ies_auc), 4)]
            for value in list(aucs_by_group.values()):
                fairness_value_list.append(value)
            wf.writerow(fairness_value_list)

    if mode == 'test':
        cm = ConfusionMatrix(actual_vector=true_labels, predict_vector=pred_labels)
        cm.plot(cmap=plt.cm.Blues, number_label=True, normalized=True, plot_lib="matplotlib")
        plt.savefig(os.path.join(args.output_dir, args.task, 'confusion_matrix_test.jpg'), dpi=600, bbox_inches='tight')

    if federated:
        eval_results = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
        eval_results['accuracy'] = accuracy
        eval_results['roc_auc'] = roc_auc
        if args.fairness:
            eval_results['eod'] = eod
            eval_results['es_acc'] = es_acc
            eval_results['es_auc'] = es_auc
            eval_results['ies_acc'] = ies_acc
            eval_results['ies_auc'] = ies_auc
            for group_name, group_val in aucs_by_group.items():
                eval_results[f'{group_name}_auc'] = group_val
        return eval_results, score
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}, score