# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Partly revised by YZ @UCL&Moorfields
# --------------------------------------------------------

from functools import partial

import timm.models.vision_transformer
import torch
import torch.nn as nn
from timm.layers import trunc_normal_
import numpy as np
from sklearn.cluster import KMeans


class FairViT_MoE(timm.models.vision_transformer.VisionTransformer):
    """ Vision Transformer with support for global average pooling"""
    def __init__(self, global_pool=False, num_groups=None, temperature=0.07, top_k=2, reduced_dim=256, task_column='', **kwargs):
        super(FairViT_MoE, self).__init__(**kwargs)

        self.global_pool_flag = global_pool
        if self.global_pool_flag:
            norm_layer = kwargs['norm_layer']
            embed_dim = kwargs['embed_dim']
            self.fc_norm = norm_layer(embed_dim)
            del self.norm  # remove the original norm

        self.num_groups = num_groups
        self.temperature = temperature
        self.top_k = top_k
        self.feature_dim = kwargs['embed_dim']
        self.reduced_dim = reduced_dim
        self.num_classes = kwargs['num_classes']
        self.task_column = task_column

        self.proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, reduced_dim)
        )

        for layer in self.proj:
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=0.02)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

        del self.head

        self.attribute_prototypes = nn.ParameterDict()
        self.attribute_experts = nn.ModuleDict()
        self.attribute_mappings = {}
        self.inverse_attribute_mappings = {}

        # Learnable prototype parameters (num_groups, feature_dim)
        for attr_name, num_group in self.num_groups.items():
            self.attribute_prototypes[attr_name] = nn.Parameter(
                torch.zeros(num_group, self.reduced_dim)
            )
            self.attribute_experts[attr_name] = nn.ModuleList([
                nn.Linear(self.reduced_dim, self.num_classes)
                for _ in range(num_group)
            ])
            self.attribute_mappings[attr_name] = {}
            self.inverse_attribute_mappings[attr_name] = {}

            # Initialize expert head
            for expert in self.attribute_experts[attr_name]:
                nn.init.trunc_normal_(expert.weight, std=0.02)
                if expert.bias is not None:
                    nn.init.zeros_(expert.bias)

        print(f"Multi-attribute MoE enabled: {self.num_groups}, Top-{top_k} routing")

        self.expert_stats = {}
        for attr_key, attr_value in num_groups.items():
            # Changed to register_buffer to avoid device mismatch issues
            self.register_buffer(f'{attr_key}_usage_count', torch.zeros(attr_value))
            self.register_buffer(f'{attr_key}_correct_count', torch.zeros(attr_value))

    def no_weight_decay(self):
        no_decay = {'cls_token', 'pos_embed'}
        return no_decay

    def initialize_prototypes(self, dataloader):
        attribute_features = {attr_name: {} for attr_name in self.num_groups.keys()}
        print("Initializing multi-attribute prototypes...")
        self.eval()

        with torch.no_grad():
            for batch_data in dataloader:
                images = batch_data[0].cuda()
                sensitive_attrs = batch_data[2].cuda() if len(batch_data) > 2 else None

                if sensitive_attrs is None:
                    continue

                features = self.get_last_layer_features(images)
                attrs_np = sensitive_attrs.cpu().numpy() if isinstance(sensitive_attrs, torch.Tensor) else np.array(sensitive_attrs)

                if attrs_np.ndim == 1:
                    attrs_np = attrs_np.reshape(-1, 1)

                attr_names = list(self.num_groups.keys())

                for i, attr_name in enumerate(attr_names):
                    if i >= attrs_np.shape[1]:
                        continue

                    attr_values = attrs_np[:, i]
                    valid_indices = np.where(attr_values != -1)[0]

                    if len(valid_indices) > 0:
                        valid_feats = features[valid_indices].cpu()
                        valid_vals = attr_values[valid_indices]

                        for feat, val in zip(valid_feats, valid_vals):
                            val = int(val)
                            if val not in attribute_features[attr_name]:
                                attribute_features[attr_name][val] = []
                            attribute_features[attr_name][val].append(feat)

        print("=" * 70)

        for attr_name in self.num_groups.keys():
            print(f"Attribute: {attr_name}")

            values = sorted(attribute_features[attr_name].keys())
            if len(values) == 0:
                raise ValueError(f"No valid groups found for attribute {attr_name}!")

            if len(values) > self.num_groups[attr_name]:
                print(f"Warning: Found {len(values)} groups but model expects {self.num_groups[attr_name]}")
                values = values[:self.num_groups[attr_name]]

            self.attribute_mappings[attr_name] = {val: idx for idx, val in enumerate(values)}
            self.inverse_attribute_mappings[attr_name] = {idx: val for val, idx in self.attribute_mappings[attr_name].items()}

            prototypes = []
            for model_idx, val in enumerate(values):
                if model_idx >= self.num_groups[attr_name]:
                    print(f"  Skipping value {val} (exceeds num_groups)")
                    break

                features_list = attribute_features[attr_name][val]
                n_samples = len(features_list)

                if n_samples == 0:
                    prototype = torch.randn(self.reduced_dim) * 0.02
                elif n_samples == 1:
                    prototype = features_list[0]
                else:
                    features_matrix = torch.stack(features_list).numpy()
                    kmeans = KMeans(n_clusters=1, init='k-means++', n_init=10, max_iter=300, random_state=42)
                    kmeans.fit(features_matrix)
                    prototype = torch.from_numpy(kmeans.cluster_centers_[0]).float()

                prototypes.append(prototype)
                print(f"Group {model_idx} (Value={val}):     Samples: {n_samples}")

            while len(prototypes) < self.num_groups[attr_name]:
                prototypes.append(torch.randn(self.reduced_dim) * 0.02)

            self.attribute_prototypes[attr_name].data = torch.stack(prototypes).cuda()

        print("=" * 70)
        print("Prototype initialization completed!")

    def get_last_layer_features(self, x, attn_mask=None):
        """
        Extract features from the last transformer layer

        Args:
            x (torch.Tensor): Input tensor of shape (B, C, H, W)
            attn_mask (torch.Tensor, optional): Attention mask

        Returns:
            torch.Tensor: Feature tensor from the last layer
                - If global_pool=True: shape (B, embed_dim)
                - If global_pool=False: shape (B, embed_dim) - cls token features
        """
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        if attn_mask is not None:
            for blk in self.blocks:
                x = blk(x, attn_mask=attn_mask)
        else:
            for blk in self.blocks:
                x = blk(x)

        if self.global_pool_flag:
            x = x[:, 1:, :].mean(dim=1)  # (B, embed_dim)
            outcome = self.fc_norm(x)
        else:
            x = self.norm(x)
            outcome = x[:, 0]  # (B, embed_dim)

        outcome = self.proj(outcome)

        return outcome

    def get_classification(self, features, targets=None, update_stats=False):
        """Get classification logits from features"""
        if 'final_icdr_binary' in self.task_column:
            features_norm = torch.nn.functional.normalize(features, dim=1)
        else:
            features_norm = torch.nn.functional.normalize(features, p=2, dim=1)

        all_logits = []
        all_fusion_weights = []
        all_indices = {} if update_stats else None
        
        for attr_name, num_groups  in self.num_groups.items():
            prototypes = self.attribute_prototypes[attr_name]
            if 'final_icdr_binary' in self.task_column:
                prototypes_norm = torch.nn.functional.normalize(prototypes, dim=1)
            else:
                prototypes_norm = torch.nn.functional.normalize(prototypes, p=2, dim=1)
            
            similarities = torch.mm(features_norm, prototypes_norm.T)
            
            if 'final_icdr_binary' not in self.task_column:
                noise = torch.randn_like(similarities) * 0.1
                similarities = similarities + noise

            k = min(self.top_k, num_groups)
            topk_sims, topk_indices = torch.topk(similarities, k=k, dim=1)

            top_k_weights = torch.nn.functional.softmax(topk_sims / self.temperature, dim=1)

            experts = self.attribute_experts[attr_name]
            expert_weights = torch.stack([e.weight for e in experts], dim=0) 
            expert_biases = torch.stack([e.bias for e in experts], dim=0) if experts[0].bias is not None else None
            
            expert_outputs_all = torch.einsum('bi,goi->bgo', features, expert_weights)
            if expert_biases is not None:
                expert_outputs_all += expert_biases.unsqueeze(0)

            indices_expanded = topk_indices.unsqueeze(-1).expand(-1, -1, self.num_classes)
            selected_expert_outputs = torch.gather(expert_outputs_all, 1, indices_expanded)
            weights_expanded = top_k_weights.unsqueeze(-1)

            attr_logits = (selected_expert_outputs * weights_expanded).sum(dim=1)
            all_logits.append(attr_logits)

            dist_score = (topk_sims * top_k_weights).sum(dim=1)
            dist_score = torch.nn.functional.relu(dist_score)

            attr_probs = torch.nn.functional.softmax(attr_logits, dim=1)
            entropy = -torch.sum(attr_probs * torch.log(attr_probs + 1e-9), dim=1)
            conf_score = torch.exp(-entropy)

            raw_fusion_weight = dist_score * conf_score
            all_fusion_weights.append(raw_fusion_weight)

            if update_stats:
                 all_indices[attr_name] = topk_indices
                 

        # Weighted fusion expert prediction
        if len(all_logits) > 0:
            stacked_logits = torch.stack(all_logits, dim=0)
            stacked_weights = torch.stack(all_fusion_weights, dim=0)
            norm_weights = stacked_weights / (stacked_weights.sum(dim=0, keepdim=True) + 1e-9)
            norm_weights = norm_weights.unsqueeze(-1)
            final_logits = (stacked_logits * norm_weights).sum(dim=0)
        else:
            raise ValueError("No attribute groups defined for MoE.")

        if update_stats and targets is not None:
            self.update_expert_stats(all_indices, final_logits, targets)

        return final_logits
    
    def update_expert_stats(self, indices_dict, final_logits, targets):
        """Update expert statistics (Vectorized)"""
        predictions = final_logits.argmax(dim=1)
        correct_mask = (predictions == targets) # (B,)

        for attr_name, top_k_indices in indices_dict.items():
            # top_k_indices: (B, k)
            flat_indices = top_k_indices.flatten()
            
            # Update usage count
            # Using scatter_add_ or bincount is faster than loops
            # We use index_add_ for atomic updates
            ones = torch.ones_like(flat_indices, dtype=torch.float)
            # self.expert_stats buffers are on the correct device
            self.get_buffer(f'{attr_name}_usage_count').index_add_(0, flat_indices, ones)
            
            # Update correct count
            # Expand correct mask to (B, k)
            correct_mask_expanded = correct_mask.unsqueeze(1).expand_as(top_k_indices).flatten().float()
            # Only add where prediction was correct
            self.get_buffer(f'{attr_name}_correct_count').index_add_(0, flat_indices, correct_mask_expanded)

    def forward(self, x, attn_mask=None, return_features=False, targets=None, update_stats=False):
        """
        Forward pass through the entire model

        Args:
            x (torch.Tensor): Input tensor of shape (B, C, H, W)
            attn_mask (torch.Tensor, optional): Attention mask

        Returns:
            torch.Tensor: Classification logits of shape (B, num_classes)
        """
        features = self.get_last_layer_features(x, attn_mask)
        logits = self.get_classification(features, targets, update_stats)

        if return_features:
            return logits, features
        else:
            return logits


class VisionTransformer(timm.models.vision_transformer.VisionTransformer):
    """ Vision Transformer with support for global average pooling
    """
    def __init__(self, global_pool=False, **kwargs):
        super(VisionTransformer, self).__init__(**kwargs)

        self.global_pool_flag = global_pool
        if self.global_pool_flag:
            norm_layer = kwargs['norm_layer']
            embed_dim = kwargs['embed_dim']
            self.fc_norm = norm_layer(embed_dim)

            del self.norm  # remove the original norm

    def forward_features(self, x, attn_mask=None):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)

        if self.global_pool:
            x = x[:, 1:, :].mean(dim=1, keepdim=True)  # global pool without cls token
            outcome = self.fc_norm(x)
        else:
            x = self.norm(x)
            outcome = x[:, 0]

        return outcome


def RETFound_mae(**kwargs):
    model = VisionTransformer(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def RETFound_prototype_MoE(**kwargs):
    reduced_dim = 512
    model = FairViT_MoE(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), reduced_dim=reduced_dim,**kwargs)
    return model


def Dinov3(args, **kwargs):
    model_arch = getattr(args, 'model_arch', 'vit_large_patch16_dinov3')
    timm_models = [m for m in timm.list_models() if 'dinov3' in m.lower()]
    if timm_models:
        matching = [m for m in timm_models if model_arch.replace('dinov3_', '') in m]
        if matching:
            print(f"using timm model: {matching[0]}")
            model = timm.create_model(
                matching[0],
                pretrained=False,
                **kwargs
            )

            if hasattr(model, 'head') and isinstance(model.head, nn.Linear):
                trunc_normal_(model.head.weight, std=2e-5)
                if model.head.bias is not None:
                    nn.init.zeros_(model.head.bias)
            return model


def vit_base_patch16(num_classes=1000, drop_path_rate=0.1, args=None):
    model = VisionTransformer(
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        num_classes=num_classes,
        drop_path_rate=drop_path_rate,
        global_pool=getattr(args, 'global_pool', True)  # safe fallback
    )
    return model


def convert_dinov3_checkpoint(state_dict):
    new_state_dict = {}
    
    qkv_weights = {}
    qkv_biases = {}
    
    for k, v in state_dict.items():
        new_key = k
        
        if new_key.startswith('embeddings.'):
            new_key = new_key.replace('embeddings.cls_token', 'cls_token')
            new_key = new_key.replace('embeddings.mask_token', 'mask_token')
            new_key = new_key.replace('embeddings.patch_embeddings.weight', 'patch_embed.proj.weight')
            new_key = new_key.replace('embeddings.patch_embeddings.bias', 'patch_embed.proj.bias')
            new_key = new_key.replace('embeddings.register_tokens', 'register_tokens')
            
            if 'mask_token' in new_key and v.dim() == 3:
                v = v.squeeze(0)
            
            new_state_dict[new_key] = v
            continue
        
        # layer -> blocks
        if new_key.startswith('layer.'):
            new_key = new_key.replace('layer.', 'blocks.')
            
            if '.attention.q_proj.' in new_key or '.attention.k_proj.' in new_key or '.attention.v_proj.' in new_key:
                parts = new_key.split('.')
                block_idx = int(parts[1])
                
                if '.attention.q_proj.weight' in new_key:
                    if block_idx not in qkv_weights:
                        qkv_weights[block_idx] = {}
                    qkv_weights[block_idx]['q'] = v
                elif '.attention.k_proj.weight' in new_key:
                    if block_idx not in qkv_weights:
                        qkv_weights[block_idx] = {}
                    qkv_weights[block_idx]['k'] = v
                elif '.attention.v_proj.weight' in new_key:
                    if block_idx not in qkv_weights:
                        qkv_weights[block_idx] = {}
                    qkv_weights[block_idx]['v'] = v
                elif '.attention.q_proj.bias' in new_key:
                    if block_idx not in qkv_biases:
                        qkv_biases[block_idx] = {}
                    qkv_biases[block_idx]['q'] = v
                elif '.attention.v_proj.bias' in new_key:
                    if block_idx not in qkv_biases:
                        qkv_biases[block_idx] = {}
                    qkv_biases[block_idx]['v'] = v
                continue
            
            # attention.o_proj -> attn.proj
            new_key = new_key.replace('.attention.o_proj.', '.attn.proj.')
            
            new_key = new_key.replace('.mlp.up_proj.', '.mlp.fc1.')
            new_key = new_key.replace('.mlp.down_proj.', '.mlp.fc2.')
            
            new_key = new_key.replace('.layer_scale1.lambda1', '.ls1.gamma')
            new_key = new_key.replace('.layer_scale2.lambda1', '.ls2.gamma')
            
            new_state_dict[new_key] = v
            continue
        
        new_state_dict[new_key] = v
    
    for block_idx in qkv_weights:
        if 'q' in qkv_weights[block_idx] and 'k' in qkv_weights[block_idx] and 'v' in qkv_weights[block_idx]:
            q = qkv_weights[block_idx]['q']
            k = qkv_weights[block_idx]['k']
            v = qkv_weights[block_idx]['v']
            qkv = torch.cat([q, k, v], dim=0)
            new_state_dict[f'blocks.{block_idx}.attn.qkv.weight'] = qkv
    
    for block_idx in qkv_biases:
        if 'q' in qkv_biases[block_idx] and 'v' in qkv_biases[block_idx]:
            q_bias = qkv_biases[block_idx]['q']
            k_bias = torch.zeros_like(q_bias)
            v_bias = qkv_biases[block_idx]['v']
            qkv_bias = torch.cat([q_bias, k_bias, v_bias], dim=0)
            new_state_dict[f'blocks.{block_idx}.attn.qkv.bias'] = qkv_bias
    
    return new_state_dict


class FairDINOv3_MoE(nn.Module):
    def __init__(self, num_classes=2, num_groups=None, temperature=0.07, top_k=2, 
                 reduced_dim=256, task_column='', global_pool=True,
                 dinov3_repo_path="./dinov3",
                 dinov3_pretrained_path=None,
                 **kwargs):
        super(FairDINOv3_MoE, self).__init__()
        
        self.backbone = torch.hub.load(
            repo_or_dir=dinov3_repo_path,
            model="dinov3_vitl16",
            source='local',
            pretrained=False,
            trust_repo=True,
        )

        if dinov3_pretrained_path:
            checkpoint = torch.load(dinov3_pretrained_path, map_location='cpu', weights_only=False)
            if 'model' in checkpoint:
                state_dict = checkpoint['model']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
            
            state_dict = {k.replace('backbone.', ''): v for k, v in state_dict.items()}
            
            state_dict = convert_dinov3_checkpoint(state_dict)
            
            msg = self.backbone.load_state_dict(state_dict, strict=False)
            print(f"[FairDINOv3_MoE] Loaded backbone weights: {msg}")
        
        self.embed_dim = getattr(self.backbone, "embed_dim", None) or \
                         getattr(self.backbone, "num_features", None) or 1024
        if hasattr(self.backbone, 'head'):
            del self.backbone.head
        
        self.global_pool_flag = global_pool
        self.num_groups = num_groups
        self.temperature = temperature
        self.top_k = top_k
        self.feature_dim = self.embed_dim
        self.reduced_dim = reduced_dim
        self.num_classes = num_classes
        self.task_column = task_column
        
        if self.global_pool_flag:
            self.fc_norm = nn.LayerNorm(self.embed_dim, eps=1e-6)
        self.proj = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, reduced_dim)
        )
        
        for layer in self.proj:
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=0.02)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
        
        self.attribute_prototypes = nn.ParameterDict()
        self.attribute_experts = nn.ModuleDict()
        self.attribute_mappings = {}
        self.inverse_attribute_mappings = {}
        
        for attr_name, num_group in self.num_groups.items():
            self.attribute_prototypes[attr_name] = nn.Parameter(
                torch.zeros(num_group, self.reduced_dim)
            )
            self.attribute_experts[attr_name] = nn.ModuleList([
                nn.Linear(self.reduced_dim, self.num_classes)
                for _ in range(num_group)
            ])
            self.attribute_mappings[attr_name] = {}
            self.inverse_attribute_mappings[attr_name] = {}
            
            for expert in self.attribute_experts[attr_name]:
                nn.init.trunc_normal_(expert.weight, std=0.02)
                if expert.bias is not None:
                    nn.init.zeros_(expert.bias)
        
        print(f"Multi-attribute MoE enabled: {self.num_groups}, Top-{top_k} routing")
        
        for attr_key, attr_value in num_groups.items():
            self.register_buffer(f'{attr_key}_usage_count', torch.zeros(attr_value))
            self.register_buffer(f'{attr_key}_correct_count', torch.zeros(attr_value))

        self.blocks = self.backbone.blocks
    
    def no_weight_decay(self):
        no_decay = {'backbone.cls_token', 'backbone.pos_embed', 'backbone.mask_token'}
        if hasattr(self.backbone, 'no_weight_decay'):
            backbone_no_decay = self.backbone.no_weight_decay()
            no_decay.update([f'backbone.{k}' for k in backbone_no_decay])
        return no_decay
    
    def initialize_prototypes(self, dataloader):
        attribute_features = {attr_name: {} for attr_name in self.num_groups.keys()}
        print("Initializing multi-attribute prototypes...")
        self.eval()
        
        with torch.no_grad():
            for batch_data in dataloader:
                images = batch_data[0].cuda()
                sensitive_attrs = batch_data[2].cuda() if len(batch_data) > 2 else None
                
                if sensitive_attrs is None:
                    continue
                
                features = self.get_last_layer_features(images)
                attrs_np = sensitive_attrs.cpu().numpy() if isinstance(sensitive_attrs, torch.Tensor) else np.array(sensitive_attrs)
                
                if attrs_np.ndim == 1:
                    attrs_np = attrs_np.reshape(-1, 1)
                
                attr_names = list(self.num_groups.keys())
                
                for i, attr_name in enumerate(attr_names):
                    if i >= attrs_np.shape[1]:
                        continue
                    
                    attr_values = attrs_np[:, i]
                    valid_indices = np.where(attr_values != -1)[0]
                    
                    if len(valid_indices) > 0:
                        valid_feats = features[valid_indices].cpu()
                        valid_vals = attr_values[valid_indices]
                        
                        for feat, val in zip(valid_feats, valid_vals):
                            val = int(val)
                            if val not in attribute_features[attr_name]:
                                attribute_features[attr_name][val] = []
                            attribute_features[attr_name][val].append(feat)
        
        print("=" * 70)
        
        for attr_name in self.num_groups.keys():
            print(f"Attribute: {attr_name}")
            
            values = sorted(attribute_features[attr_name].keys())
            if len(values) == 0:
                raise ValueError(f"No valid groups found for attribute {attr_name}!")
            
            if len(values) > self.num_groups[attr_name]:
                print(f"Warning: Found {len(values)} groups but model expects {self.num_groups[attr_name]}")
                values = values[:self.num_groups[attr_name]]
            
            self.attribute_mappings[attr_name] = {val: idx for idx, val in enumerate(values)}
            self.inverse_attribute_mappings[attr_name] = {idx: val for val, idx in self.attribute_mappings[attr_name].items()}
            
            prototypes = []
            for model_idx, val in enumerate(values):
                if model_idx >= self.num_groups[attr_name]:
                    print(f"  Skipping value {val} (exceeds num_groups)")
                    break
                
                features_list = attribute_features[attr_name][val]
                n_samples = len(features_list)
                
                if n_samples == 0:
                    prototype = torch.randn(self.reduced_dim) * 0.02
                elif n_samples == 1:
                    prototype = features_list[0]
                else:
                    features_matrix = torch.stack(features_list).numpy()
                    kmeans = KMeans(n_clusters=1, init='k-means++', n_init=10, max_iter=300, random_state=42)
                    kmeans.fit(features_matrix)
                    prototype = torch.from_numpy(kmeans.cluster_centers_[0]).float()
                
                prototypes.append(prototype)
                print(f"Group {model_idx} (Value={val}):     Samples: {n_samples}")
            
            while len(prototypes) < self.num_groups[attr_name]:
                prototypes.append(torch.randn(self.reduced_dim) * 0.02)
            
            self.attribute_prototypes[attr_name].data = torch.stack(prototypes).cuda()
        
        print("=" * 70)
        print("Prototype initialization completed!")
    
    def get_last_layer_features(self, x, attn_mask=None):
        outputs = self.backbone.forward_features(x)

        if isinstance(outputs, dict):
            if 'x_norm_clstoken' in outputs:
                features = outputs['x_norm_clstoken']
            elif 'x_norm_patchtokens' in outputs:
                features = outputs['x_norm_patchtokens']
                if self.global_pool_flag:
                    features = features.mean(dim=1)
                else:
                    features = features[:, 0]
            elif 'last_hidden_state' in outputs:
                features = outputs['last_hidden_state']
            elif 'x' in outputs:
                features = outputs['x']
            else:
                print(f"[DEBUG] DINOv3 output keys: {outputs.keys()}")
                for k, v in outputs.items():
                    if isinstance(v, torch.Tensor):
                        features = v
                        break
        else:
            features = outputs
        
        if features.dim() == 3:
            if self.global_pool_flag:
                features = features[:, 1:, :].mean(dim=1)
                features = self.fc_norm(features)
            else:
                features = features[:, 0]
        
        outcome = self.proj(features)
        return outcome
    
    def get_classification(self, features, targets=None, update_stats=False):
        if 'final_icdr_binary' in self.task_column:
            features_norm = torch.nn.functional.normalize(features, dim=1)
        else:
            features_norm = torch.nn.functional.normalize(features, p=2, dim=1)
        
        all_logits = []
        all_fusion_weights = []
        all_indices = {} if update_stats else None
        
        for attr_name, num_groups in self.num_groups.items():
            prototypes = self.attribute_prototypes[attr_name]
            if 'final_icdr_binary' in self.task_column:
                prototypes_norm = torch.nn.functional.normalize(prototypes, dim=1)
            else:
                prototypes_norm = torch.nn.functional.normalize(prototypes, p=2, dim=1)
            
            similarities = torch.mm(features_norm, prototypes_norm.T)
            
            if 'final_icdr_binary' not in self.task_column:
                noise = torch.randn_like(similarities) * 0.1
                similarities = similarities + noise
            
            k = min(self.top_k, num_groups)
            topk_sims, topk_indices = torch.topk(similarities, k=k, dim=1)
            
            top_k_weights = torch.nn.functional.softmax(topk_sims / self.temperature, dim=1)
            
            experts = self.attribute_experts[attr_name]
            expert_weights = torch.stack([e.weight for e in experts], dim=0)
            expert_biases = torch.stack([e.bias for e in experts], dim=0) if experts[0].bias is not None else None
            
            expert_outputs_all = torch.einsum('bi,goi->bgo', features, expert_weights)
            if expert_biases is not None:
                expert_outputs_all += expert_biases.unsqueeze(0)
            
            indices_expanded = topk_indices.unsqueeze(-1).expand(-1, -1, self.num_classes)
            selected_expert_outputs = torch.gather(expert_outputs_all, 1, indices_expanded)
            weights_expanded = top_k_weights.unsqueeze(-1)
            
            attr_logits = (selected_expert_outputs * weights_expanded).sum(dim=1)
            all_logits.append(attr_logits)
            
            dist_score = (topk_sims * top_k_weights).sum(dim=1)
            dist_score = torch.nn.functional.relu(dist_score)
            
            attr_probs = torch.nn.functional.softmax(attr_logits, dim=1)
            entropy = -torch.sum(attr_probs * torch.log(attr_probs + 1e-9), dim=1)
            conf_score = torch.exp(-entropy)
            
            raw_fusion_weight = dist_score * conf_score
            all_fusion_weights.append(raw_fusion_weight)
            
            if update_stats:
                all_indices[attr_name] = topk_indices
        
        if len(all_logits) > 0:
            stacked_logits = torch.stack(all_logits, dim=0)
            stacked_weights = torch.stack(all_fusion_weights, dim=0)
            norm_weights = stacked_weights / (stacked_weights.sum(dim=0, keepdim=True) + 1e-9)
            norm_weights = norm_weights.unsqueeze(-1)
            final_logits = (stacked_logits * norm_weights).sum(dim=0)
        else:
            raise ValueError("No attribute groups defined for MoE.")
        
        if update_stats and targets is not None:
            self.update_expert_stats(all_indices, final_logits, targets)
        
        return final_logits
    
    def update_expert_stats(self, indices_dict, final_logits, targets):
        predictions = final_logits.argmax(dim=1)
        correct_mask = (predictions == targets)
        
        for attr_name, top_k_indices in indices_dict.items():
            flat_indices = top_k_indices.flatten()
            ones = torch.ones_like(flat_indices, dtype=torch.float)
            self.get_buffer(f'{attr_name}_usage_count').index_add_(0, flat_indices, ones)
            
            correct_mask_expanded = correct_mask.unsqueeze(1).expand_as(top_k_indices).flatten().float()
            self.get_buffer(f'{attr_name}_correct_count').index_add_(0, flat_indices, correct_mask_expanded)
    
    def forward(self, x, attn_mask=None, return_features=False, targets=None, update_stats=False):
        features = self.get_last_layer_features(x, attn_mask)
        logits = self.get_classification(features, targets, update_stats)
        
        if return_features:
            return logits, features
        else:
            return logits


def DINOv3_prototype_MoE(**kwargs):
    reduced_dim = 512
    model = FairDINOv3_MoE(
        reduced_dim=reduced_dim,
        dinov3_repo_path="./dinov3",
        **kwargs
    )
    return model