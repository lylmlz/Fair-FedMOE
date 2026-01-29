import numpy as np
from sklearn.metrics import roc_curve, auc, roc_auc_score, confusion_matrix
from fairlearn.metrics import *
import torch.nn.functional as F
import torch


def equity_scaled_accuracy(output, target, attrs, alpha=1.):
    es_acc = 0
    if len(output.shape) >= 2:
        overall_acc = np.sum(np.argmax(output, axis=1) == target) / target.shape[0]
    else:
        overall_acc = np.sum((output >= 0.5).astype(float) == target) / target.shape[0]
    tmp = 0
    identity_wise_perf = []
    identity_wise_num = []
    for one_attr in np.unique(attrs).astype(int):
        pred_group = output[attrs == one_attr]
        gt_group = target[attrs == one_attr]

        if len(pred_group.shape) >= 2:
            acc = np.sum(np.argmax(pred_group, axis=1) == gt_group) / gt_group.shape[0]
        else:
            acc = np.sum((pred_group >= 0.5).astype(float) == gt_group) / gt_group.shape[0]

        identity_wise_perf.append(acc)
        identity_wise_num.append(gt_group.shape[0])

    for i in range(len(identity_wise_perf)):
        tmp += np.abs(identity_wise_perf[i] - overall_acc)
    es_acc = (overall_acc / (alpha * tmp + 1))

    return es_acc


def intersect_equity_scaled_accuracy(output, target, attrs):
    output = np.array(output)
    target = np.array(target)
    attrs = np.array(attrs)
    
    identity_wise_perf = []
    unique_groups = np.unique(attrs)
    if unique_groups.dtype.kind in {'i', 'f'}:
        unique_groups = unique_groups.astype(int)

    for one_attr in unique_groups:
        mask = (attrs == one_attr)
        pred_group = output[mask]
        gt_group = target[mask]

        if len(pred_group.shape) >= 2:
            acc = np.sum(np.argmax(pred_group, axis=1) == gt_group) / gt_group.shape[0]
        else:
            acc = np.sum((pred_group >= 0.5).astype(float) == gt_group) / gt_group.shape[0]

        identity_wise_perf.append(acc)
    
    acc_values = np.array(identity_wise_perf)
    min_acc = np.min(acc_values)
    max_acc = np.max(acc_values)
    mean_acc = np.mean(acc_values)
    
    std_acc = np.std(acc_values, ddof=0) 
    
    range_acc = max_acc - min_acc

    if range_acc < 1e-9: 
        rnd_val = mean_acc
    else:
        discount_factor = 1 - (2 * std_acc) / range_acc
        discount_factor = np.clip(discount_factor, 0.0, 1.0)
        rnd_val = min_acc + (mean_acc - min_acc) * discount_factor

    return rnd_val


def num_to_onehot(nums, num_to_class):
    nums = nums.astype(int)
    n_values = num_to_class
    onehot_vec = np.eye(n_values)[nums]
    return onehot_vec


def compute_batch_fairness_metrics(pred_probs, targets, attrs, num_class=2):
    pred_probs = pred_probs.detach().cpu().numpy()
    targets = targets.detach().cpu().numpy()
    attrs = attrs.detach().cpu().numpy()

    if attrs.ndim == 1:
        mask = attrs != -1
    else:
        mask = (attrs != -1).all(axis=1)
        weights = np.power(10, np.arange(attrs.shape[1]))
        attrs = np.dot(attrs, weights)

    attrs = attrs[mask]
    targets = targets[mask]
    pred_probs = pred_probs[mask]
    pred_labels = pred_probs.argmax(axis=1)

    if len(targets) < 2:
        return 0.0, 0.0

    if len(np.unique(attrs)) < 2:
        return 0.0, 0.0

    try:
        dpd_value = demographic_parity_difference(targets, pred_labels, sensitive_features=attrs)
    except Exception as e:
        print(f'Error calculating DPD: {e}')
        dpd_value = 0.0

    if len(np.unique(targets)) < 2:
        return float(dpd_value), 0.0

    es_auc_diff = 0.0
    try:
        if num_class == 2:
            overall_auc = roc_auc_score(targets, pred_probs[:, 1])
        else:
            y_onehot = F.one_hot(torch.tensor(targets), num_classes=num_class).numpy()
            overall_auc = roc_auc_score(y_onehot, pred_probs, average='macro', multi_class='ovr')

        group_aucs = []
        for group in np.unique(attrs):
            group_mask = attrs == group
            group_targets = targets[group_mask]
            group_preds = pred_probs[group_mask]

            if len(group_targets) < 2 or len(np.unique(group_targets)) < 2:
                continue

            try:
                if num_class == 2:
                    fpr, tpr, _ = roc_curve(group_targets, group_preds[:, 1])
                    group_auc = auc(fpr, tpr)
                else:
                    group_onehot = F.one_hot(torch.tensor(group_targets), num_classes=num_class).numpy()
                    group_auc = roc_auc_score(group_onehot, group_preds, average='macro', multi_class='ovr')

                group_aucs.append(abs(group_auc - overall_auc))
            except ValueError as e:
                continue

        es_auc_diff = np.mean(group_aucs) if group_aucs else 0.0

    except ValueError as e:
        print(f'Error calculating ES-AUC: {e}')
        es_auc_diff = 0.0
    except Exception as e:
        print(f'Unexpected error calculating ES-AUC: {e}')
        es_auc_diff = 0.0

    return float(dpd_value), float(es_auc_diff)


def equity_scaled_AUC(output, target, attrs, alpha=1., num_classes=2):
    tmp = 0
    identity_wise_perf = {}

    if num_classes == 2:
        overall_auc = roc_auc_score(target, output)
    elif num_classes > 2:
        y_onehot = num_to_onehot(target, num_classes)
        try:
            overall_auc = roc_auc_score(y_onehot, output, average='macro', multi_class='ovr')
        except Exception:
            overall_auc = float('nan')

    for one_attr in np.unique(attrs).astype(int):
        pred_group = output[attrs == one_attr]
        gt_group = target[attrs == one_attr]

        if num_classes == 2:
            group_auc = roc_auc_score(gt_group, pred_group)
        elif num_classes > 2:
            y_onehot = num_to_onehot(gt_group, num_classes)
            class_counts = np.sum(y_onehot, axis=0)
            valid_classes = np.where(class_counts > 0)[0]
            y_filtered = y_onehot[:, valid_classes]
            pred_filtered = pred_group[:, valid_classes]
            try:
                group_auc = roc_auc_score(y_filtered, pred_filtered, average='macro', multi_class='ovr')
            except Exception:
                group_auc = float('nan')

        identity_wise_perf[one_attr] = group_auc

    for i in identity_wise_perf.keys():
        tmp += np.abs(identity_wise_perf[i] - overall_auc)
    es_auc = (overall_auc / (alpha * tmp + 1))

    return overall_auc, es_auc, identity_wise_perf


def intersect_equity_scaled_AUC(output, target, attrs):
    
    output = np.array(output)
    target = np.array(target)
    attrs = np.array(attrs)
    
    identity_wise_perf = {}

    unique_groups = np.unique(attrs)
    if unique_groups.dtype.kind in {'i', 'f'}:
        unique_groups = unique_groups.astype(int)

    for one_attr in unique_groups:
        mask = (attrs == one_attr)
        pred_group = output[mask]
        gt_group = target[mask]

        try:
            if len(np.unique(gt_group)) < 2:
                group_auc = float('nan')
                print(f'attrs {one_attr} is NAN')
            else:
                group_auc = roc_auc_score(gt_group, pred_group)
                    
        except Exception as e:
            group_auc = float('nan')

        identity_wise_perf[one_attr] = group_auc

    auc_values = np.array([v for v in identity_wise_perf.values() if not np.isnan(v)])
    
    if len(auc_values) == 0:
        return 0.0, identity_wise_perf

    min_auc = np.min(auc_values)
    max_auc = np.max(auc_values)
    mean_auc = np.mean(auc_values)
    
    std_auc = np.std(auc_values, ddof=0) 
    
    range_auc = max_auc - min_auc

    if range_auc < 1e-9: 
        rnd_val = mean_auc
    else:
        discount_factor = 1 - (2 * std_auc) / range_auc
        
        discount_factor = np.clip(discount_factor, 0.0, 1.0)
        
        rnd_val = min_auc + (mean_auc - min_auc) * discount_factor

    return rnd_val, identity_wise_perf


def prob_to_label(pred_prob):
    # Find the indices of the highest probabilities for each sample
    max_prob_indices = np.argmax(pred_prob, axis=1)

    # Create one-hot vectors for each sample
    one_hot_vectors = np.zeros_like(pred_prob)
    one_hot_vectors[np.arange(len(max_prob_indices)), max_prob_indices] = 1

    return one_hot_vectors


def numeric_to_one_hot(y, num_classes=None):
    y = np.asarray(y, dtype=np.int32)

    if num_classes is None:
        num_classes = np.max(y) + 1

    one_hot_array = np.zeros((len(y), num_classes))
    one_hot_array[np.arange(len(y)), y] = 1

    return one_hot_array


def multiclass_demographic_parity(pred_prob, y, attrs):
    pred_one_hot = prob_to_label(pred_prob)

    gt_one_hot = numeric_to_one_hot(y)

    scores = []
    for i in range(pred_one_hot.shape[1]):
        tmp_score = demographic_parity_difference(pred_one_hot[:, i],
                                                  gt_one_hot[:, i],
                                                  sensitive_features=attrs)

        scores.append(tmp_score)

    avg_score = np.mean(scores)

    return avg_score


def multiclass_equalized_odds(pred_prob, y, attrs):
    pred_one_hot = prob_to_label(pred_prob)

    gt_one_hot = numeric_to_one_hot(y)

    scores = []
    for i in range(pred_one_hot.shape[1]):
        tmp_score = equalized_odds_difference(pred_one_hot[:, i],
                                              gt_one_hot[:, i],
                                              sensitive_features=attrs)

        scores.append(tmp_score)

    avg_score = np.mean(scores)

    return avg_score


def calculate_sensitivity(y_true, y_pred, class_label=None, average='macro'):
    """
    Calculate Sensitivity
    SEN = TP / (TP + FN)
    """
    classes = np.unique(np.concatenate([y_true, y_pred]))
    cm = confusion_matrix(y_true, y_pred, labels=classes)

    if class_label is not None:
        # Specify Category
        class_idx = np.where(classes == class_label)[0][0]
        TP = cm[class_idx, class_idx]
        FN = np.sum(cm[class_idx, :]) - TP
        return TP / (TP + FN) if (TP + FN) > 0 else 0.0

    # All categories
    sensitivity_values = []
    for i in range(len(classes)):
        TP = cm[i, i]
        FN = np.sum(cm[i, :]) - TP
        sen = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        sensitivity_values.append(sen)

    if average == 'macro':
        return np.mean(sensitivity_values)
    elif average == 'micro':
        total_TP = np.sum([cm[i, i] for i in range(len(classes))])
        total_samples = np.sum(cm)
        return total_TP / total_samples
    elif average == 'weighted':
        class_counts = np.sum(cm, axis=1)
        weights = class_counts / np.sum(class_counts)
        return np.average(sensitivity_values, weights=weights)
    else:  # average=None
        return dict(zip(classes, sensitivity_values))


def calculate_specificity(y_true, y_pred, class_label=None, average='macro'):
    """
    Calculate specificity
    SPE = TN / (TN + FP)
    """
    classes = np.unique(np.concatenate([y_true, y_pred]))
    cm = confusion_matrix(y_true, y_pred, labels=classes)

    if class_label is not None:
        # Specify Category
        class_idx = np.where(classes == class_label)[0][0]
        TP = cm[class_idx, class_idx]
        FN = np.sum(cm[class_idx, :]) - TP
        FP = np.sum(cm[:, class_idx]) - TP
        TN = np.sum(cm) - TP - FN - FP
        return TN / (TN + FP) if (TN + FP) > 0 else 0.0

    # All categories
    specificity_values = []
    for i in range(len(classes)):
        TP = cm[i, i]
        FN = np.sum(cm[i, :]) - TP
        FP = np.sum(cm[:, i]) - TP
        TN = np.sum(cm) - TP - FN - FP
        spe = TN / (TN + FP) if (TN + FP) > 0 else 0.0
        specificity_values.append(spe)

    if average == 'macro':
        return np.mean(specificity_values)
    elif average == 'micro':
        total_TN = 0
        total_negatives = 0
        for i in range(len(classes)):
            TP = cm[i, i]
            FN = np.sum(cm[i, :]) - TP
            FP = np.sum(cm[:, i]) - TP
            TN = np.sum(cm) - TP - FN - FP
            total_TN += TN
            total_negatives += (TN + FP)
        return total_TN / total_negatives if total_negatives > 0 else 0.0
    elif average == 'weighted':
        weights = []
        for i in range(len(classes)):
            TP = cm[i, i]
            FN = np.sum(cm[i, :]) - TP
            FP = np.sum(cm[:, i]) - TP
            TN = np.sum(cm) - TP - FN - FP
            weights.append(TN + FP)
        total_weight = sum(weights)
        if total_weight == 0:
            return 0.0
        weights = np.array(weights) / total_weight
        return np.average(specificity_values, weights=weights)
    else:  # average=None
        return dict(zip(classes, specificity_values))
    

def compute_auc(pred_prob, y, num_classes=2):
    if torch.is_tensor(pred_prob):
        pred_prob = pred_prob.detach().cpu().numpy()
    if torch.is_tensor(y):
        y = y.detach().cpu().numpy()

    # Data validation
    if np.any(np.isnan(pred_prob)) or np.any(np.isinf(pred_prob)):
        print("Warning: pred_prob contains NaN or infinite values")
        return np.nan

    if np.any(np.isnan(y)) or np.any(np.isinf(y)):
        print("Warning: y contains NaN or infinite values")
        return np.nan

    try:
        if num_classes == 2:
            # Handle 2D prediction probabilities
            if pred_prob.ndim > 1 and pred_prob.shape[1] == 2:
                pred_prob = pred_prob[:, 1]

            # Check number of classes
            if len(np.unique(y)) < 2:
                print("Warning: Only one class present in y_true. Cannot compute AUC.")
                return np.nan

            fpr, tpr, thresholds = roc_curve(y, pred_prob)
            auc_val = auc(fpr, tpr)

        elif num_classes > 2:
            # Dimension check
            if pred_prob.ndim == 1:
                print("Error: For multi-class, pred_prob should be 2D")
                return np.nan

            if pred_prob.shape[1] != num_classes:
                print(f"Error: pred_prob has {pred_prob.shape[1]} columns, expected {num_classes}")
                return np.nan

            # Check if all classes are present
            unique_classes = np.unique(y)
            if len(unique_classes) < 2:
                print("Warning: Less than 2 classes present. Cannot compute AUC.")
                return np.nan

            y_onehot = num_to_onehot(y, num_classes)
            auc_val = roc_auc_score(y_onehot, pred_prob, average='macro', multi_class='ovr')

        return auc_val

    except Exception as e:
        print(f"Error computing AUC: {e}")
        return np.nan