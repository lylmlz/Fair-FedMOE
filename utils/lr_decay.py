# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Partly revised by YZ @UCL&Moorfields
# --------------------------------------------------------

import json


def multi_param_groups_lrd(model, weight_decay=0.05, no_weight_decay_list=[], layer_decay=.75,
                     prototype_lr_scale=200.0, expert_lr_scale=100.0):
    """
    Parameter groups for layer-wise lr decay with special handling for prototypes and experts
    """
    param_group_names = {}
    param_groups = {}

    if hasattr(model, 'blocks'):
        num_layers = len(model.blocks) + 1
    else:
        num_layers = len(model.layer1) + len(model.layer2) + len(model.layer3) + len(model.layer4) + 1

    layer_scales = list(layer_decay ** (num_layers - i) for i in range(num_layers + 1))

    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue

        if 'prototypes' in n or 'attribute_prototypes' in n:
            group_name = "prototypes"
            if group_name not in param_groups:
                param_group_names[group_name] = {
                    "lr_scale": prototype_lr_scale,
                    "weight_decay": 0.0,
                    "params": [],
                }
                param_groups[group_name] = {
                    "lr_scale": prototype_lr_scale,
                    "weight_decay": 0.0,
                    "params": [],
                }
            param_group_names[group_name]["params"].append(n)
            param_groups[group_name]["params"].append(p)
            continue

        if 'expert_heads' in n or 'attribute_experts' in n:
            group_name = "experts"
            if group_name not in param_groups:
                param_group_names[group_name] = {
                    "lr_scale": expert_lr_scale,
                    "weight_decay": weight_decay,
                    "params": [],
                }
                param_groups[group_name] = {
                    "lr_scale": expert_lr_scale,
                    "weight_decay": weight_decay,
                    "params": [],
                }
            param_group_names[group_name]["params"].append(n)
            param_groups[group_name]["params"].append(p)
            continue

        if p.ndim == 1 or n in no_weight_decay_list:
            g_decay = "no_decay"
            this_decay = 0.
        else:
            g_decay = "decay"
            this_decay = weight_decay

        layer_id = get_layer_id_for_vit(n, num_layers)
        group_name = "layer_%d_%s" % (layer_id, g_decay)

        if group_name not in param_group_names:
            this_scale = layer_scales[layer_id]
            param_group_names[group_name] = {
                "lr_scale": this_scale,
                "weight_decay": this_decay,
                "params": [],
            }
            param_groups[group_name] = {
                "lr_scale": this_scale,
                "weight_decay": this_decay,
                "params": [],
            }

        param_group_names[group_name]["params"].append(n)
        param_groups[group_name]["params"].append(p)

    return list(param_groups.values())


def param_groups_lrd(model, weight_decay=0.05, no_weight_decay_list=[], layer_decay=.75):
    """
    Parameter groups for layer-wise lr decay
    Following BEiT: https://github.com/microsoft/unilm/blob/master/beit/optim_factory.py#L58
    """
    param_group_names = {}
    param_groups = {}

    if hasattr(model, 'blocks'):
        num_layers = len(model.blocks) + 1
    else:
        # use the number of layers in the ResNet model as a default value
        num_layers = len(model.layer1) + len(model.layer2) + len(model.layer3) + len(model.layer4) + 1

    layer_scales = list(layer_decay ** (num_layers - i) for i in range(num_layers + 1))

    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue

        # no decay: all 1D parameters and model specific ones
        if p.ndim == 1 or n in no_weight_decay_list:
            g_decay = "no_decay"
            this_decay = 0.
        else:
            g_decay = "decay"
            this_decay = weight_decay
            
        layer_id = get_layer_id_for_vit(n, num_layers)
        group_name = "layer_%d_%s" % (layer_id, g_decay)

        if group_name not in param_group_names:
            this_scale = layer_scales[layer_id]

            param_group_names[group_name] = {
                "lr_scale": this_scale,
                "weight_decay": this_decay,
                "params": [],
            }
            param_groups[group_name] = {
                "lr_scale": this_scale,
                "weight_decay": this_decay,
                "params": [],
            }

        param_group_names[group_name]["params"].append(n)
        param_groups[group_name]["params"].append(p)

    # print("parameter groups: \n%s" % json.dumps(param_group_names, indent=2))

    return list(param_groups.values())


def get_layer_id_for_vit(name, num_layers):
    """
    Assign a parameter with its layer id
    Following BEiT: https://github.com/microsoft/unilm/blob/master/beit/optim_factory.py#L33
    """
    if name in ['cls_token', 'pos_embed']:
        return 0
    elif 'cls_token' in name or 'pos_embed' in name:
        return 0
    elif name.startswith('patch_embed') or '.patch_embed' in name:
        return 0
    elif name.startswith('blocks.'):
        return int(name.split('.')[1]) + 1
    elif '.blocks.' in name:
        parts = name.split('.blocks.')
        if len(parts) > 1:
            block_num = parts[1].split('.')[0]
            if block_num.isdigit():
                return int(block_num) + 1
        return num_layers
    else:
        return num_layers