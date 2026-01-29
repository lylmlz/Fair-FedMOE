import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, List


class WeightedCrossEntropyLoss(nn.Module):
    """
    Assign different weights to different categories, with the minority class having a larger weight
    """

    def __init__(self, num_classes: int, samples_per_cls: List[int]):
        super().__init__()
        class_counts = np.array(samples_per_cls)
        class_weights = 1.0 / np.clip(class_counts, 1, None)
        self.class_weights = torch.tensor(class_weights, dtype=torch.float32)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(inputs, targets, weight=self.class_weights.to(inputs.device))


class FocalLoss(nn.Module):
    """
    Focus on difficult samples and reduce the weight of easy samples
    """

    def __init__(self, alpha: int = 1, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class ClassBalancedLoss(nn.Module):
    """
    Reweighting based on the number of valid samples, taking into account the effect of data enhancement
    """

    def __init__(self, num_classes: int, samples_per_cls: List[int],
                 beta: float = 0.9999, gamma: float = 2.0, loss_type: str = "focal"):
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.loss_type = loss_type

        effective_num = 1.0 - np.power(beta, samples_per_cls)
        weights = (1.0 - beta) / np.array(effective_num)
        weights = weights / np.sum(weights) * num_classes
        self.register_buffer('weights', torch.tensor(weights, dtype=torch.float32))

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        self.weights = self.weights.to(inputs.device)
        if self.loss_type == "focal":
            ce_loss = F.cross_entropy(inputs, targets, reduction='none')
            pt = torch.exp(-ce_loss)
            focal_loss = (1 - pt) ** self.gamma * ce_loss
            cb_loss = self.weights[targets] * focal_loss
            return cb_loss.mean()
        else:
            return F.cross_entropy(inputs, targets, weight=self.weights.to(inputs.device))


class LDAMLoss(nn.Module):
    """
    Adjust the decision boundary margin based on category frequency
    """

    def __init__(self, cls_num_list: List[int], max_m: float = 0.5, s: float = 30):
        super().__init__()
        self.s = s
        m_list = 1.0 / np.sqrt(np.sqrt(cls_num_list))
        m_list = m_list * (max_m / np.max(m_list))
        self.register_buffer('m_list', torch.tensor(m_list, dtype=torch.float32))

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        self.m_list = self.m_list.to(inputs.device)
        index = torch.zeros_like(inputs, dtype=torch.bool, device=inputs.device)
        index.scatter_(1, targets.unsqueeze(1), True)

        inputs_m = inputs.clone()
        inputs_m[index] -= self.m_list[targets]

        return F.cross_entropy(self.s * inputs_m, targets)


class LabelSmoothingLoss(nn.Module):
    """Label Smoothing Loss"""

    def __init__(self, num_classes: int, smoothing: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(inputs, dim=1)
        smooth_targets = torch.zeros_like(log_probs, device=inputs.device)
        smooth_targets.fill_(self.smoothing / (self.num_classes - 1))
        smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)

        return torch.mean(torch.sum(-smooth_targets * log_probs, dim=1))


def supervised_contrastive_loss(
        features: torch.Tensor,
        prototypes: torch.Tensor,
        sensitive_attrs: torch.Tensor,
        temperature: float = 0.07,
        group_id_mapping: dict = None
):
    """
    Supervised contrastive loss function

    Args:
    features: feature vector (B, D)
    prototypes: prototype vector (num_groups, D)
    sensitive_attrs: sensitive attribute labels (B,) or (B, num_attrs)
    temperature: temperature parameter
    group_id_mapping: mapping of encoded ID to model ID {encoded_id: model_id}

    Returns:
    contrastive loss scalar
    """
    batch_size = features.size(0)

    if isinstance(sensitive_attrs, torch.Tensor):
        attrs_np = sensitive_attrs.cpu().numpy()
    else:
        attrs_np = np.array(sensitive_attrs)

    if attrs_np.ndim == 1:
        group_labels = attrs_np
    else:
        mask = (attrs_np != -1).all(axis=1)
        group_labels = np.full(len(attrs_np), -1)
        if mask.sum() > 0:
            ori_attrs = attrs_np[mask]
            weights = np.power(10, np.arange(ori_attrs.shape[1]))
            group_labels[mask] = np.dot(ori_attrs, weights)

    if group_id_mapping is not None:
        mapped_labels = np.full_like(group_labels, -1)
        for i, enc_id in enumerate(group_labels):
            if enc_id in group_id_mapping:
                mapped_labels[i] = group_id_mapping[enc_id]
        group_labels = mapped_labels

    # Filter invalid samples
    valid_mask = group_labels != -1
    if valid_mask.sum() == 0:
        return torch.tensor(0.0, device=features.device)

    features = features[valid_mask]
    group_labels = torch.tensor(group_labels[valid_mask], device=features.device)
    batch_size = features.size(0)

    # L2 normalization
    features_norm = torch.nn.functional.normalize(features, dim=1)
    prototypes_norm = torch.nn.functional.normalize(prototypes, dim=1)

    # Similarity calculation
    feat_sim = torch.mm(features_norm, features_norm.T)
    feat_proto_sim = torch.mm(features_norm, prototypes_norm.T)

    # Positive and negative sample masks
    pos_mask = (group_labels.unsqueeze(0) == group_labels.unsqueeze(1)).float()
    pos_mask.fill_diagonal_(0)
    num_positives = pos_mask.sum(dim=1) + 1

    losses = []

    for i in range(batch_size):
        group_id = group_labels[i]
        anchor_sim = feat_sim[i] / temperature
        anchor_proto_sim = feat_proto_sim[i, group_id] / temperature

        all_sim = torch.cat([
            anchor_sim[torch.arange(batch_size) != i],
            feat_proto_sim[i] / temperature
        ])

        max_sim = torch.max(all_sim)
        log_denominator = max_sim + torch.log(torch.sum(torch.exp(all_sim - max_sim)))

        sample_loss = 0.0

        if pos_mask[i].sum() > 0:
            pos_indices = pos_mask[i].nonzero(as_tuple=True)[0]
            for pos_idx in pos_indices:
                log_numerator = anchor_sim[pos_idx]
                sample_loss += -(log_numerator - log_denominator)

        log_numerator_proto = anchor_proto_sim
        sample_loss += -(log_numerator_proto - log_denominator)

        losses.append(sample_loss / num_positives[i])

    loss = torch.stack(losses).mean()

    return loss


class SupConLossWithPrototypes(nn.Module):
    """
    Supervised Contrastive Loss with Prototype support
    Based on: https://arxiv.org/pdf/2004.11362.pdf
    """

    def __init__(self, temperature=0.07, base_temperature=0.07):
        super(SupConLossWithPrototypes, self).__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features, prototypes_dict, sensitive_attrs, mappings_dict, attr_weights=None):
        """
        Args:
            features: feature vectors [B, D]
            prototypes_dict: prototype vectors [num_groups, D]
            sensitive_attrs: sensitive attribute labels [B,] or [B, num_attrs]
            mappings_dict: mapping dict {encoded_id: model_id}
        Returns:
            A loss scalar.
        """
        device = features.device

        if not isinstance(sensitive_attrs, torch.Tensor):
            sensitive_attrs = torch.tensor(sensitive_attrs, device=device)
        else:
            sensitive_attrs = sensitive_attrs.to(device)

        if sensitive_attrs.ndim == 1:
            sensitive_attrs = sensitive_attrs.unsqueeze(1)

        attr_names = list(prototypes_dict.keys())

        losses = []
        loss_weights = []

        features_norm = F.normalize(features, dim=1)

        for attr_idx, attr_name in enumerate(attr_names):
            if attr_idx >= sensitive_attrs.size(1):
                continue

            attr_values = sensitive_attrs[:, attr_idx]
            prototypes = prototypes_dict[attr_name]
            mapping = mappings_dict.get(attr_name, None) if mappings_dict else None

            loss = self._compute_contrastive_loss(
                features_norm, prototypes, attr_values, mapping, device, attr_name
            )

            if loss is not None:
                losses.append(loss)
                weight = attr_weights.get(attr_name, 1.0) if attr_weights else 1.0
                loss_weights.append(weight)

        if len(losses) == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        losses_tensor = torch.stack(losses)
        weights_tensor = torch.tensor(loss_weights, device=device)
        final_loss = (losses_tensor * weights_tensor).sum() / (weights_tensor.sum() + 1e-8)

        return final_loss

    def _compute_contrastive_loss(self, features_norm, prototypes, group_labels, group_id_mapping, device, attr_name):
        """
        Features are already normalized here.
        """
        prototypes = prototypes.to(device)
        prototypes_norm = F.normalize(prototypes, dim=1)

        if group_id_mapping is not None:
            group_labels = self._vectorized_mapping(group_labels, group_id_mapping, device)

        valid_mask = group_labels != -1
        if valid_mask.sum() == 0:
            return None

        features_sub = features_norm[valid_mask]
        group_labels_sub = group_labels[valid_mask]
        batch_size = features_sub.size(0)

        # Construct Contrast features: [Features | Prototypes]
        contrast_feature = torch.cat([features_sub, prototypes_norm], dim=0)

        # Dot product
        anchor_dot_contrast = torch.matmul(features_sub, contrast_feature.T) / self.temperature

        # Stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # Mask creation
        # 1. Sample-Sample positives
        labels_mask = (group_labels_sub.unsqueeze(1) == group_labels_sub.unsqueeze(0)).float()

        # 2. Sample-Prototype positives
        num_prototypes = prototypes.size(0)
        # Optimization: Ensure group_labels are within range for one_hot
        if group_labels_sub.max() >= num_prototypes:
             # Fallback or error handling if labels exceed prototypes
             # For safety, clamp or mask out invalid
             proto_mask = torch.zeros(batch_size, num_prototypes, device=device)
        else:
            proto_mask = F.one_hot(group_labels_sub.long(), num_classes=num_prototypes).float()

        mask = torch.cat([labels_mask, proto_mask], dim=1)

        # Mask out self-contrast for samples part
        logits_mask = torch.ones_like(mask)
        logits_mask[:, :batch_size].fill_diagonal_(0)
        mask = mask * logits_mask

        # Loss calculation
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)

        mask_pos_pairs = mask.sum(1)
        # Avoid division by zero
        valid_rows = mask_pos_pairs > 0
        
        if valid_rows.sum() == 0:
            return None
            
        mean_log_prob_pos = (mask[valid_rows] * log_prob[valid_rows]).sum(1) / mask_pos_pairs[valid_rows]

        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos.mean()

        return loss

    def _vectorized_mapping(self, labels, mapping_dict, device):
        """
        向量化的 label mapping

        Args:
            labels: [B,] torch.Tensor
            mapping_dict: {encoded_id: model_id}
            device: torch device
        Returns:
            mapped_labels: [B,] torch.Tensor
        """
        if not mapping_dict:
            return labels
        max_key = max(mapping_dict.keys())
        max_val = max(labels.max().item(), max_key) + 1
        lookup = torch.full((max_val,), -1, dtype=torch.long, device=device)
        
        keys = torch.tensor(list(mapping_dict.keys()), device=device)
        vals = torch.tensor(list(mapping_dict.values()), device=device)
        lookup.index_copy_(0, keys, vals)
        
        return lookup[labels.long()]