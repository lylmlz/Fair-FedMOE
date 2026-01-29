import argparse
import datetime
import json

import numpy as np
import os
import time
import copy
from pathlib import Path
import random
import torch
import torch.backends.cudnn as cudnn
import torch.multiprocessing as mp
import torch.nn.functional as FW
from torch.utils.tensorboard import SummaryWriter
from timm.layers import trunc_normal_
from timm.data.mixup import Mixup
import warnings
import faulthandler
import shutil

import utils.models_vit as models
import utils.lr_decay as lrd
import utils.misc as misc
from utils.datasets import build_dataset
from utils.pos_embed import interpolate_pos_embed
from utils.misc import NativeScalerWithGradNormCount as NativeScaler
from engine_finetune import train_one_epoch, evaluate
from utils.imbalance_loss import *
os.environ["CUDA_VISIBLE_DEVICES"] = "3, 4, 5"

faulthandler.enable()
warnings.simplefilter(action='ignore', category=FutureWarning)


CLIENT_CONFIGS = [
    {
        "data_path": "./data/BRSET",
        "label_file_path": "./data/BRSET/dataset_multilabel_split.csv",
        "task_column": "final_icdr_binary",
        "attribute_columns": {'age': 'age_category', 'gender': 'sex_category'},
        "gpu_id": 0
    },
    {
        "data_path": "./data/mBRSET",
        "label_file_path": "./data/mBRSET/dataset_multilabel_split.csv",
        "task_column": "final_icdr_binary",
        "attribute_columns": {'age': 'age_category', 'gender': 'sex_category'},
        "gpu_id": 1
    },
    {
        "data_path": "./data/ODIR-5K",
        "label_file_path": "./data/ODIR-5K/dataset_multilabel_split.csv",
        "task_column": "final_icdr_binary",
        "attribute_columns": {'age': 'age_category', 'gender': 'sex_category'},
        "gpu_id": 2
    }
]

target_keys = ['accuracy', 'roc_auc', 'eod', 'es_acc', 'es_auc', 'ies_acc', 'ies_auc']

fixed_group_keys = [
    'age＜50 & female_auc', '50≤age＜70 & female_auc', 'age≥70 & female_auc',
    'age＜50 & male_auc', '50≤age＜70 & male_auc', 'age≥70 & male_auc'
]


fair_attr_dict = {
    'gender': {0: 'female', 1: 'male'},
    'age': {0: 'age＜50', 1: '50≤age＜70', 2: 'age≥70'},
    'race': {0: 'black', 1: 'white', 2: 'asian'},
    'ethnicity': {0: 'hispanic', 1: 'non-hispanic'},
    'language': {0: 'english', 1: 'spanish', 2: 'other'},
}


def set_reproducibility(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    cudnn.deterministic = False
    cudnn.benchmark = True


def get_args_parser():
    parser = argparse.ArgumentParser('MAE fine-tuning for image classification', add_help=False)
    parser.add_argument('--batch_size', default=64, type=int, help='Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus')
    parser.add_argument('--epochs', default=50, type=int)
    parser.add_argument('--accum_iter', default=1, type=int, help='Accumulate gradient iterations (for increasing the effective batch size under memory constraints)')

    # Model parameters
    parser.add_argument('--input_size', default=224, type=int, help='images input size')
    parser.add_argument('--drop_path', type=float, default=0.2, metavar='PCT', help='Drop path rate (default: 0.1)')

    # Optimizer parameters
    parser.add_argument('--clip_grad', type=float, default=None, metavar='NORM', help='Clip gradient norm (default: None, no clipping)')
    parser.add_argument('--weight_decay', type=float, default=0.05, help='weight decay (default: 0.05)')
    parser.add_argument('--lr', type=float, default=None, metavar='LR', help='learning rate (absolute lr)')
    parser.add_argument('--blr', type=float, default=5e-3, metavar='LR', help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--layer_decay', type=float, default=0.65, help='layer-wise lr decay from ELECTRA/BEiT')
    parser.add_argument('--min_lr', type=float, default=1e-6, metavar='LR', help='lower lr bound for cyclic schedulers that hit 0')
    parser.add_argument('--warmup_epochs', type=int, default=10, metavar='N', help='epochs to warmup LR')

    # Augmentation parameters
    parser.add_argument('--color_jitter', type=float, default=None, metavar='PCT', help='Color jitter factor (enabled only when not using Auto/RandAug)')
    parser.add_argument('--aa', type=str, default='rand-m9-mstd0.5-inc1', metavar='NAME', help='Use AutoAugment policy. "v0" or "original". " + "(default: rand-m9-mstd0.5-inc1)'),
    parser.add_argument('--smoothing', type=float, default=0.1, help='Label smoothing (default: 0.1)')

    # * Random Erase params
    parser.add_argument('--reprob', type=float, default=0.25, metavar='PCT', help='Random erase prob (default: 0.25)')
    parser.add_argument('--remode', type=str, default='pixel', help='Random erase mode (default: "pixel")')
    parser.add_argument('--recount', type=int, default=1, help='Random erase count (default: 1)')
    parser.add_argument('--resplit', action='store_true', default=False, help='Do not random erase first (clean) augmentation split')

    # * Mixup params
    parser.add_argument('--mixup', type=float, default=0, help='mixup alpha, mixup enabled if > 0.')
    parser.add_argument('--cutmix', type=float, default=0, help='cutmix alpha, cutmix enabled if > 0.')
    parser.add_argument('--cutmix_minmax', type=float, nargs='+', default=None, help='cutmix min/max ratio, overrides alpha and enables cutmix if set (default: None)')
    parser.add_argument('--mixup_prob', type=float, default=1.0, help='Probability of performing mixup or cutmix when either/both is enabled')
    parser.add_argument('--mixup_switch_prob', type=float, default=0.5, help='Probability of switching to cutmix when both mixup and cutmix enabled')
    parser.add_argument('--mixup_mode', type=str, default='batch', help='How to apply mixup/cutmix params. Per "batch", "pair", or "elem"')

    # * Finetuning params
    parser.add_argument('--global_pool', action='store_true')
    parser.set_defaults(global_pool=True)
    parser.add_argument('--cls_token', action='store_false', dest='global_pool', help='Use class token instead of global pool for classification')

    # Dataset parameters
    parser.add_argument('--output_dir', default='./output_dir', help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default='./output_logs', help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda', help='device to use for training / testing')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N', help='start epoch')
    parser.add_argument('--dist_eval', action='store_true', default=False, help='Enabling distributed evaluation (recommended during training for faster monitor')
    parser.add_argument('--num_workers', default=12, type=int)
    parser.add_argument('--pin_mem', action='store_true', help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.set_defaults(pin_mem=True)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int, help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')

    # fine-tuning parameters
    parser.add_argument('--savemodel', action='store_true', default=True, help='Save model')
    parser.add_argument('--norm', default='IMAGENET', type=str, help='Normalization method')
    parser.add_argument('--enhance', action='store_true', default=False, help='Use enhanced data')

    # ======================================================================= Additional parameters =======================================================================
    parser.add_argument('--model', default='RETFound_prototype_MoE', type=str, metavar='MODEL', help='Name of model to train', choices=['RETFound_mae', 'RETFound_prototype_MoE', 'DINOv3_prototype_MoE'])
    parser.add_argument('--finetune', default='./checkpoints/RETFound_mae_natureCFP.pth', type=str, help='finetune from checkpoint')
    parser.add_argument('--loss_type', default=None, type=str, help='Type of loss function used', choices=['weightedCELoss', 'focalLoss', 'cbLoss', 'ldamLoss', 'lsLoss'])
    parser.add_argument('--task', default=None, type=str, help='task name')
    parser.add_argument('--only_classify', default=False, type=bool, help='Train only the classification head')
    parser.add_argument('--nb_classes', default=2, type=int, help='number of the classification types')
    parser.add_argument('--data_path', default='', type=str, help='Dataset Path')
    parser.add_argument('--label_file_path', default='', type=str, help='Storage path for metadata information such as tags')
    parser.add_argument('--img_path_column', default='file', type=str, help='The column where the image path is located')
    parser.add_argument('--absolute_path', default=False, action='store_true', help='Is the image storage path an absolute path')
    parser.add_argument('--task_column', default='final_icdr_binary', type=str, help='The column where the classification task type is located')
    parser.add_argument('--split_column', default='split', type=str, help='The column where the data partition is located')
    
    parser.add_argument('--temperature', default=0.1, type=float, help='Controls the sharpness of the probability distribution')
    parser.add_argument('--top_k', default=1, type=int, help='Expert selection number')
    parser.add_argument('--contrast_loss_weight', default=0.01, type=float, help='Weight for contrastive loss') # 0.05
    parser.add_argument('--proto_reg_weight', default=0.01, type=float, help='Weight for prototype regularization')
    parser.add_argument('--lambda_sign', default=1e-4, type=float, help='')
    parser.add_argument('--lambda_l1', default=1e-4, type=float, help='')

    # ======================================================================= Fairness parameters =======================================================================
    parser.add_argument('--fairness', action='store_true', default=True, help='Whether to conduct a fairness assessment')
    parser.add_argument('--attribute_columns', default={'age': 'age_category', 'gender':'Patient Sex'}, type=json.loads, help='The column where the fairness attribute is located')  # {'gender':'Patient Sex'} {'age':'Patient Age'} {'age': 'age_category', 'gender': 'sex_category'}
    
    # ======================================================================= Federated parameters =======================================================================
    parser.add_argument('--comm_rounds', default=1, type=int, help='Number of communication rounds')
    parser.add_argument('--local_epochs', default=50, type=int, help='Local training epochs')

    # ======================================================================= Model Validation =======================================================================
    parser.add_argument('--eval', action='store_true', default=False, help='Perform evaluation only')
    parser.add_argument('--out_eval', action='store_true', default=False, help='Perform external evaluation only')
    parser.add_argument('--resume', default=None, help='resume from checkpoint')
    return parser


def compute_pairwise_similarity_weights(client_prototypes_list, client_data_counts, temperature=0.1):
    num_clients = len(client_prototypes_list)
    data_counts = torch.tensor(client_data_counts, dtype=torch.float32)
    fedavg_weights = data_counts / data_counts.sum()
    alpha = 0.7

    stacked_protos = torch.stack(client_prototypes_list) 
    if stacked_protos.dim() > 2:
        stacked_protos = stacked_protos.view(num_clients, -1)
         
    # Normalize for cosine similarity: dot product of normalized vectors
    norm_protos = F.normalize(stacked_protos, p=2, dim=1)
    
    # Compute Cosine Similarity Matrix: (N, N)
    sim_matrix_logits = torch.mm(norm_protos, norm_protos.t())
    
    # Replace diagonal (self-similarity) or NaN if needed, though F.normalize handles div by zero usually
    sim_matrix_logits = torch.nan_to_num(sim_matrix_logits, nan=0.0)

    # Apply Softmax row-wise (dim=0 or dim=1 depends on how you want to weigh neighbors for each client)
    similarity_weights_matrix = F.softmax(sim_matrix_logits / temperature, dim=1)

    weights_matrix = alpha * similarity_weights_matrix + (1 - alpha) * fedavg_weights.unsqueeze(0)
        
    return weights_matrix


def OPFL_aggregation(global_init_state, local_states, weights_matrix):
    num_clients = len(local_states)
    personalized_models = []
    
    all_keys = list(global_init_state.keys())
    head_keywords = ['attribute_experts']
    ignore_keywords = ['age_usage_count', 'age_correct_count', 'gender_usage_count', 'gender_correct_count']
    
    head_keys = [k for k in all_keys if any(x in k for x in head_keywords)]
    backbone_keys = [k for k in all_keys if k not in head_keys+ignore_keywords]
    
    print(f">>> Aggregation Info: {len(backbone_keys)} backbone layers, {len(head_keys)} head/expert layers.")

    client_deltas = {}
    for key in backbone_keys:
        global_param = global_init_state[key].float().cpu()
        deltas = []
        for i in range(num_clients):
            local_param = local_states[i][key].float().cpu()
            deltas.append(local_param - global_param)
        client_deltas[key] = (global_param, deltas)

    for i in range(num_clients):
        new_state_dict = {}
        client_weights = weights_matrix[i].cpu()

        # --- Backbone Aggregation ---
        for key in backbone_keys:
            param_init, deltas_list = client_deltas[key]
            delta_i = deltas_list[i]
            sign_i = torch.sign(delta_i)

            weighted_delta_sum = torch.zeros_like(param_init)
            total_valid_weight = torch.zeros_like(param_init) + 1e-8
            
            # 优化：这里仍然需要循环，但避免了重复的减法运算
            for j in range(num_clients):
                w_ij = client_weights[j].item()
                delta_j = deltas_list[j]
                
                # Check sign consistency
                mask = (torch.sign(delta_j) == sign_i).float()
                
                if w_ij > 0: 
                    weighted_delta_sum += w_ij * mask * delta_j
                    total_valid_weight += w_ij * mask
            
            final_delta = weighted_delta_sum / total_valid_weight
            new_state_dict[key] = param_init + final_delta
        
        # --- Heads/Experts Aggregation (Sparsity check) ---
        target_state = local_states[i]
        sparsity_threshold = 1e-4
        
        for key in head_keys:
            target_param = target_state[key].float().cpu()
            target_mask = (torch.abs(target_param) > sparsity_threshold).float()

            weighted_param_sum = torch.zeros_like(target_param)
            total_weight_map = torch.zeros_like(target_param) + 1e-8
            
            for j in range(num_clients):
                w_ij = client_weights[j].item()
                if key in local_states[j]:
                    param_j = local_states[j][key].float().cpu()
                    # Vectorized overlap check
                    valid_mask = target_mask * (torch.abs(param_j) > sparsity_threshold).float()
                    
                    if w_ij > 0:
                        weighted_param_sum += w_ij * valid_mask * param_j
                        total_weight_map += w_ij * valid_mask
            
            updated_locs = (total_weight_map > 1e-8).float()
            aggregated_values = weighted_param_sum / total_weight_map
            new_state_dict[key] = (aggregated_values * updated_locs) + (target_param * (1 - updated_locs))

        # --- Ignore Keys ---
        for key in ignore_keywords:
            if key in target_state:
                new_state_dict[key] = target_state[key].float().cpu()
            elif key in global_init_state:
                new_state_dict[key] = global_init_state[key].float().cpu()

        personalized_models.append(new_state_dict)

    return personalized_models


def create_model_instance(args):
    
    num_groups = {}
    for attr_key in args.attribute_columns.keys():
        if attr_key in fair_attr_dict:
            num_groups[attr_key] = len(fair_attr_dict[attr_key])

    if args.model == 'RETFound_mae':
        model = models.__dict__[args.model](
            img_size=args.input_size,
            num_classes=args.nb_classes,
            drop_path_rate=args.drop_path,
            global_pool=args.global_pool
        )
    elif args.model == 'DINOv3_prototype_MoE':
        model = models.__dict__[args.model](
                num_classes=args.nb_classes,
                num_groups=num_groups,
                temperature=args.temperature,
                top_k=args.top_k,
                task_column=args.task_column,
                global_pool=args.global_pool,
                dinov3_pretrained_path=args.finetune
            )
    elif args.model == 'RETFound_prototype_MoE':
        model = models.__dict__[args.model](
            img_size=args.input_size,
            num_classes=args.nb_classes,
            drop_path_rate=args.drop_path,
            global_pool=args.global_pool,
            num_groups=num_groups,
            temperature=args.temperature,
            top_k=args.top_k,
            task_column=args.task_column
        )
    else:
        model = models.VisionTransformer(num_classes=args.nb_classes, global_pool=args.global_pool)

    return model


def client_process_worker(client_idx, conf, global_state_dict, args, gpu_id, result_queue, round_idx, save_root):
    
    try:
       
        if gpu_id >= torch.cuda.device_count():
            print(f"  [Warning] Assigned GPU {gpu_id} not available. Fallback to GPU 0.")
            gpu_id = 0

        torch.cuda.set_device(gpu_id)
        device = torch.device(f'cuda:{gpu_id}')
        local_args = copy.deepcopy(args)

        
        seed = local_args.seed + misc.get_rank()
        set_reproducibility(seed)

        print(f"  [Worker {client_idx}] Started on {device} | Data: {conf['data_path'].split('/')[-1]}")
        
        
        local_args.gpu = f'cuda:{gpu_id}'
        local_args.data_path = conf['data_path']
        local_args.label_file_path = conf['label_file_path']
        local_args.task_column = conf['task_column']
        local_args.attribute_columns = conf['attribute_columns']
        local_args.task = f"Client_{client_idx+1}_{conf['data_path'].split('/')[-1]}"

        
        model = create_model_instance(local_args)
        client_save_dir = os.path.join(save_root, local_args.task)

        model.load_state_dict({k: v.cpu() for k, v in global_state_dict.items()})

        dataset_train, dataset_val, dataset_test, samples_per_cls = build_dataset(args=local_args)

        if local_args.output_dir:
            os.makedirs(client_save_dir, exist_ok=True)
            with open(os.path.join(client_save_dir, "log.txt"), "w") as f:
                f.write(json.dumps(local_args.__dict__, indent=4))

        loader_args = {
            "batch_size": local_args.batch_size,
            "pin_memory": local_args.pin_mem,
            "prefetch_factor": 4,
            "persistent_workers": True if local_args.num_workers > 0 else False,
        }

        if True:
            num_tasks = misc.get_world_size()
            global_rank = misc.get_rank()
            if not local_args.eval:
                sampler_train = torch.utils.data.DistributedSampler(
                    dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
                )
                if local_args.dist_eval:
                    if len(dataset_val) % num_tasks != 0:
                        print(
                            'Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                            'This will slightly alter validation results as extra duplicate entries are added to achieve '
                            'equal num of samples per-process.')
                    sampler_val = torch.utils.data.DistributedSampler(
                        dataset_val, num_replicas=num_tasks, rank=global_rank,
                        shuffle=True)  # shuffle=True to reduce monitor bias
                else:
                    sampler_val = torch.utils.data.SequentialSampler(dataset_val)
            
            if local_args.dist_eval:
                if len(dataset_test) % num_tasks != 0:
                    print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                        'This will slightly alter validation results as extra duplicate entries are added to achieve '
                        'equal num of samples per-process.')
                sampler_test = torch.utils.data.DistributedSampler(
                    dataset_test, num_replicas=num_tasks, rank=global_rank,
                    shuffle=True)  # shuffle=True to reduce monitor bias
            else:
                sampler_test = torch.utils.data.SequentialSampler(dataset_test)

        if 'BRSET' in local_args.data_path:
            train_loader = torch.utils.data.DataLoader(dataset_train, sampler=sampler_train, num_workers=12, drop_last=True, **loader_args)
            val_loader = torch.utils.data.DataLoader(dataset_val, sampler=sampler_val, num_workers=8, shuffle=False, drop_last=False, **loader_args)
            test_loader = torch.utils.data.DataLoader(dataset_test, sampler=sampler_test, batch_size=local_args.batch_size, pin_memory=local_args.pin_mem, num_workers=8, shuffle=False, drop_last=False)
        else:
            train_loader = torch.utils.data.DataLoader(dataset_train, sampler=sampler_train, num_workers=local_args.num_workers, drop_last=True, **loader_args)
            val_loader = torch.utils.data.DataLoader(dataset_val, sampler=sampler_val, num_workers=max(2, local_args.num_workers // 2), shuffle=False, drop_last=False, **loader_args)
            test_loader = torch.utils.data.DataLoader(dataset_test, sampler=sampler_test, num_workers=max(2, local_args.num_workers // 2), shuffle=False, drop_last=False, **loader_args)

        mixup_fn = None
        if local_args.mixup > 0 or local_args.cutmix > 0. or local_args.cutmix_minmax is not None:
            print("Mixup is activated!")
            mixup_fn = Mixup(
                mixup_alpha=local_args.mixup, cutmix_alpha=local_args.cutmix, cutmix_minmax=local_args.cutmix_minmax,
                prob=local_args.mixup_prob, switch_prob=local_args.mixup_switch_prob, mode=local_args.mixup_mode,
                label_smoothing=local_args.smoothing, num_classes=local_args.nb_classes)

        model.to(device)
        model_without_ddp = model

        
        head_keywords = ['attribute_experts', 'age_usage_count', 'age_correct_count', 'gender_usage_count', 'gender_correct_count', 'attribute_prototypes.age', 'attribute_prototypes.gender']
        initial_sign_masks = {}
        for name, param in model.named_parameters():
            if param.requires_grad and not any(k in name for k in head_keywords):
                initial_sign_masks[name] = param.detach().sign().to(device)

        model.initial_sign_masks = initial_sign_masks
        model.head_keywords = ['attribute_experts']
        
        save_dir = Path(save_root) / local_args.task
        save_dir.mkdir(parents=True, exist_ok=True)
        mapping_path = save_dir / "attribute_mappings.pth"

        
        if local_args.model in ['RETFound_prototype_MoE', 'DINOv3_prototype_MoE']:
            if round_idx == 0:
                print(f"  [Worker {client_idx}] Initializing prototypes...")
                with torch.no_grad():
                    model.initialize_prototypes(train_loader)
                torch.cuda.empty_cache()
                print(f"Saving attribute mappings to {mapping_path}")
                torch.save(model.attribute_mappings, mapping_path)
            elif mapping_path.exists():
                print(f"Loading attribute mappings from {mapping_path}")
                model.attribute_mappings = torch.load(mapping_path)
                model.inverse_attribute_mappings = {}
                for attr, mapping in model.attribute_mappings.items():
                    model.inverse_attribute_mappings[attr] = {v: k for k, v in mapping.items()}
            else:
                print("Warning: Mapping file not found! Re-initializing prototypes (Caution: May cause expert mismatch).")
                model.initialize_prototypes(train_loader)
                torch.save(model.attribute_mappings, mapping_path)

        
        n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print('number of model params (M): %.2f' % (n_parameters / 1.e6))

        eff_batch_size = local_args.batch_size * local_args.accum_iter * misc.get_world_size()
        
        if local_args.lr is None:  # only base_lr is specified
            local_args.lr = local_args.blr * eff_batch_size / 256

        print(f"Learning Rate calculated: base_lr={local_args.blr}, batch_size={eff_batch_size} -> lr={local_args.lr}")

        if local_args.distributed:
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_args.gpu])
            model_without_ddp = model.module

        no_weight_decay = model_without_ddp.no_weight_decay() if hasattr(model_without_ddp, 'no_weight_decay') else []
        param_groups = lrd.param_groups_lrd(model_without_ddp, local_args.weight_decay,
                                        no_weight_decay_list=no_weight_decay,
                                        layer_decay=local_args.layer_decay)
        optimizer = torch.optim.AdamW(param_groups, lr=local_args.lr)
        loss_scaler = NativeScaler()

        criterion = None
        if local_args.loss_type is None:
            criterion = torch.nn.CrossEntropyLoss()
        elif local_args.loss_type == 'weightedCELoss':
            criterion = WeightedCrossEntropyLoss(num_classes=local_args.nb_classes, samples_per_cls=samples_per_cls)
        elif local_args.loss_type == 'focalLoss':
            criterion = FocalLoss()
        elif local_args.loss_type == 'cbLoss':
            criterion = ClassBalancedLoss(num_classes=local_args.nb_classes, samples_per_cls=samples_per_cls)
        elif local_args.loss_type == 'ldamLoss':
            criterion = LDAMLoss(cls_num_list=samples_per_cls)
        elif local_args.loss_type == 'lsLoss':
            criterion = LabelSmoothingLoss(num_classes=local_args.nb_classes)
        else:
            raise ValueError(f"Unsupported loss type: {local_args.loss_type}")
        
        misc.load_model(args=local_args, model_without_ddp=model_without_ddp, optimizer=optimizer, loss_scaler=loss_scaler)

        if local_args.only_classify:
            for name, param in model.named_parameters():
                param.requires_grad = ('head' in name or 'attribute_experts' in name)

        print(f"Start training for {local_args.local_epochs} epochs")
        start_time = time.time()
        max_score = 0.0
        best_val_state_dict = {k: v.cpu() for k, v in model_without_ddp.state_dict().items()}
        best_epoch = 0
        for epoch in range(local_args.local_epochs):
            train_loader.sampler.set_epoch(epoch)
            
            train_stats = train_one_epoch(
                model, criterion, train_loader,
                optimizer, device, epoch, loss_scaler,
                local_args.clip_grad, mixup_fn,
                log_writer=None,
                args=local_args
            )

            local_args.output_dir =save_root

            val_stats, val_score = evaluate(
                val_loader, model, device, local_args, epoch, mode='val',
                num_class=local_args.nb_classes, log_writer=None, fair_attr_dict=fair_attr_dict
            )

            if max_score <= val_score:
                max_score = val_score
                best_epoch = epoch
                best_val_state_dict = copy.deepcopy({k: v.cpu() for k, v in model_without_ddp.state_dict().items()})
            print("Best epoch = %d, Best score = %.4f" % (best_epoch, max_score))

        print(f"[Worker {client_idx}] Training finished. Comparing Last Epoch vs Best Val Model on Test Set...")
        
        last_model_stats, last_model_score = evaluate(
            test_loader, model, device, local_args, -1, mode='test',
            num_class=local_args.nb_classes, log_writer=None, fair_attr_dict=fair_attr_dict, federated=True
        )
        last_state_dict = {k: v.cpu() for k, v in model_without_ddp.state_dict().items()}

        model_without_ddp.load_state_dict(best_val_state_dict)
        best_val_test_stats, best_val_test_score = evaluate(
            test_loader, model, device, local_args, -1, mode='test',
            num_class=local_args.nb_classes, log_writer=None, fair_attr_dict=fair_attr_dict, federated=True
        )

        if last_model_score >= best_val_test_score:
            final_stats = last_model_stats
            final_state_dict = last_state_dict
            selected_type = "Last Epoch"
        else:
            final_stats = best_val_test_stats
            final_state_dict = best_val_state_dict
            selected_type = "Best Val"
    
        print(f"  [Client {client_idx+1}] Selected: {selected_type} model. (Last: {last_model_score:.4f} vs BestVal: {best_val_test_score:.4f})")

        attribute_mapping_path = os.path.join(local_args.output_dir, local_args.task, 'attribute_mappings.pth')
        
        try:
            if os.path.exists(attribute_mapping_path):
                os.remove(attribute_mapping_path)
                print(f"Removed intermediate file: {attribute_mapping_path}")
        except OSError as e:
            print(f"Error while deleting files: {e}")

        Path(client_save_dir).mkdir(parents=True, exist_ok=True)
        final_model_path = os.path.join(client_save_dir, f"client{client_idx + 1}_model.pth")
        torch.save({'model': final_state_dict, 'args': local_args, 'test_metrics': final_stats}, final_model_path)

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print(f"  [Worker {client_idx}] Finished. Saved to {final_model_path}, Training time {total_time_str}")

        result_queue.put((client_idx, final_model_path, len(dataset_train), final_stats))
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"  [Worker {client_idx}] Error: {e}")
        result_queue.put(None)


def write_to_csv(stats_dict, round_num, client_name, stage_name, csv_filepath):
    other_group_keys = set()
    for k in stats_dict.keys():
        is_group_metric = (k.endswith('_auc') or k.endswith('_acc'))
        is_not_core = (k not in target_keys) and (k != 'roc_auc')
        if is_group_metric and is_not_core and (k not in fixed_group_keys):
            other_group_keys.add(k)
    final_group_keys = fixed_group_keys + sorted(list(other_group_keys))
    file_exists = os.path.isfile(csv_filepath)
    with open(csv_filepath, 'a') as f:
        if not file_exists:
            core_headers = [k.upper().replace('_', '-') for k in target_keys]
            header_cols = ["Round", "Client", "Stage"] + core_headers + final_group_keys
            f.write(",".join(header_cols) + "\n")

        row_values = [str(round_num), client_name, stage_name]
        for key in target_keys:
            val = stats_dict.get(key, "")
            row_values.append(f"{val:.4f}" if isinstance(val, (float, int)) else str(val))
        for group_key in final_group_keys:
            val = stats_dict.get(group_key, "")
            row_values.append(f"{val:.4f}" if isinstance(val, (float, int)) else str(val))
        
        f.write(",".join(row_values) + "\n")


def main(args):
    mp.set_start_method('spawn', force=True)

    misc.init_distributed_mode(args)
    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))

    num_gpus = torch.cuda.device_count()
    device = torch.device('cuda:0' if num_gpus > 0 else 'cpu')
    seed = args.seed + misc.get_rank()
    set_reproducibility(seed)

    base_output_dir = args.output_dir if args.output_dir else "./output_dir"
    base_dir = f"FairFedMoE_{args.model}_DR_seed{args.seed}_intersectional"
    experiment_dir = os.path.join(base_output_dir, base_dir)
    os.makedirs(experiment_dir, exist_ok=True)
    print(f"Experiment results will be saved to: {experiment_dir}")

    print(f"Creating global model: {args.model}")
    global_model = create_model_instance(args)

    if args.finetune and args.model != 'DINOv3_prototype_MoE':
        checkpoint = torch.load(args.finetune, map_location='cpu', weights_only=False)
        print("Load pre-trained checkpoint from: %s" % args.finetune)

        if args.model not in ['RETFound_mae', 'RETFound_prototype_MoE']:
            checkpoint_model = checkpoint['teacher']
        else:
            checkpoint_model = checkpoint['model']

        checkpoint_model = {k.replace("backbone.", ""): v for k, v in checkpoint_model.items()}
        checkpoint_model = {k.replace("mlp.w12.", "mlp.fc1."): v for k, v in checkpoint_model.items()}
        checkpoint_model = {k.replace("mlp.w3.", "mlp.fc2."): v for k, v in checkpoint_model.items()}

        state_dict = global_model.state_dict()
        for k in ['head.weight', 'head.bias']:
            if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]

        interpolate_pos_embed(global_model, checkpoint_model)
        global_model.load_state_dict(checkpoint_model, strict=False)
        if args.model == 'RETFound_mae':
            trunc_normal_(global_model.head.weight, std=2e-5)

    global_init_state = copy.deepcopy(global_model.state_dict())

    
    client_test_loaders = []
    client_names = []

    print("Preparing Test Datasets for Evaluation...")
    global_rank = misc.get_rank()
    for idx, conf in enumerate(CLIENT_CONFIGS):
        client_name = f"Client_{idx + 1}_{conf['data_path'].split('/')[-1]}"
        client_names.append(client_name)

        args.data_path = conf['data_path']
        args.label_file_path = conf['label_file_path']
        args.task_column = conf['task_column']
        args.attribute_columns = conf['attribute_columns']

        _, _, dataset_test, _ = build_dataset(args=args)

        loader_test = torch.utils.data.DataLoader(
            dataset_test, sampler=torch.utils.data.SequentialSampler(dataset_test), batch_size=args.batch_size,
            num_workers=max(2, args.num_workers // 2), pin_memory=args.pin_mem, drop_last=False,
        )
        client_test_loaders.append(loader_test)

    if global_rank == 0 and args.log_dir is not None and not args.eval:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=os.path.join(args.log_dir, base_dir))
    else:
        log_writer = None

    history_stats = {name: [] for name in client_names}
    print(f"Start Federated Learning for {args.comm_rounds} rounds (Parallel Mode)")
    start_time = time.time()
    print("args:", args)

    for round_idx in range(args.comm_rounds):
        print(f"--- Round {round_idx} ---")

        current_global_dict = {k: v.cpu() for k, v in global_model.state_dict().items()}
        result_queue = mp.Queue()
        processes = []

        print(f"Launching {len(CLIENT_CONFIGS)} training processes...")
        for client_idx, conf in enumerate(CLIENT_CONFIGS):
            gpu_id = conf.get("gpu_id", client_idx % num_gpus if num_gpus > 0 else 0)

            p = mp.Process(
                target=client_process_worker,
                args=(client_idx, conf, current_global_dict, args, gpu_id, result_queue, round_idx, experiment_dir)
            )
            p.start()
            processes.append(p)

        local_weights_map = {}
        sample_counts_map = {}
        local_metrics_map = {}
        finished_count = 0

        while finished_count < len(CLIENT_CONFIGS):
            res = result_queue.get()
            if res is None:
                print("Error detected in one of the workers. Aborting.")
                return

            c_idx, w_path, s_count, metrics = res

            w_dict = torch.load(w_path, map_location='cpu', weights_only=False)['model']

            local_weights_map[c_idx] = w_dict
            sample_counts_map[c_idx] = s_count
            local_metrics_map[c_idx] = metrics
            finished_count += 1

        for p in processes:
            p.join()

        print(">>> Evaluating Local Models (Before Aggregation)...")
        csv_path = os.path.join(experiment_dir, "fl_results.csv")
        for c_idx in range(len(CLIENT_CONFIGS)):
            write_to_csv(local_metrics_map[c_idx], round_idx, client_names[c_idx], "Before_Agg", csv_path)

        local_weights = [local_weights_map[i] for i in range(len(CLIENT_CONFIGS))]
        sample_counts = [sample_counts_map[i] for i in range(len(CLIENT_CONFIGS))]
        
        print(">>> Extracting Prototypes & Computing Weights...")
        print("sample_counts: ", sample_counts)
        client_prototypes = []
        proto_prefix = "attribute_prototypes"
        sorted_attr_names = sorted(list(CLIENT_CONFIGS[0]['attribute_columns'].keys()))
        print(f"Detected attributes for prototypes: {sorted_attr_names}")

        for state in local_weights:
            parts = [state[f"{proto_prefix}.{name}"].cpu() for name in sorted_attr_names]
            client_prototypes.append(torch.cat(parts, dim=0))

        print(f"Extracted combined prototype shape for Client 0: {client_prototypes[0].shape}")

        weights_matrix = compute_pairwise_similarity_weights(client_prototypes, sample_counts, temperature=0.1)

        torch.set_printoptions(sci_mode=False, precision=4, linewidth=200)
        print(weights_matrix)
        torch.set_printoptions(profile="default") 

        print(">>> Generating Personalized Models with Sign-based Backbone & Overlap Heads...")
        personalized_states = OPFL_aggregation(global_init_state, local_weights, weights_matrix)
        
        print(">>> Evaluating Personalized Model on Local Test Sets...")
        for client_idx in range(len(CLIENT_CONFIGS)):
            global_model.load_state_dict(personalized_states[client_idx])
            global_model.to(device)
            global_model.eval()

            client_name = client_names[client_idx]
            args.task = f"{base_dir}/{client_name}"
            os.makedirs(f"{experiment_dir}/{client_name}", exist_ok=True)
            with torch.no_grad():
                test_stats, _ = evaluate(
                    client_test_loaders[client_idx], global_model, device, args,
                    epoch=round_idx, mode='test', num_class=args.nb_classes,
                    log_writer=None, fair_attr_dict=fair_attr_dict, federated=True
                )

            history_stats[client_name].append(test_stats)

            torch.save(personalized_states[client_idx], f"{experiment_dir}/{client_name}_personalized_model.pth")
            print(f"Final {client_name} Personalized Model saved to {experiment_dir}/{client_name}_personalized_model.pth")

            write_to_csv(test_stats, round_idx, client_name, "After_Agg", csv_path)

            if log_writer:
                log_writer.add_scalar(f'FL/{client_name}_acc', test_stats['accuracy'], round_idx)
                log_writer.add_scalar(f'FL/{client_name}_auc', test_stats['roc_auc'], round_idx)

    total_time = time.time() - start_time
    print('FL Training time {}'.format(str(datetime.timedelta(seconds=int(total_time)))))

    print("" + "=" * 120)
    print(f"{'FINAL RESULTS SUMMARY (Last Round)':^120}")
    print("=" * 120)

    core_metrics = ['accuracy', 'roc_auc', 'eod', 'es_acc', 'es_auc', 'ies_acc', 'ies_auc']
    header = f"{'Client':<10} | " + " | ".join([f"{m:<9}" for m in core_metrics]) + " | Group AUCs..."
    print(header)
    print("-" * 120)

    for name in client_names:
        if not history_stats[name]:
            continue
        last_stats = history_stats[name][-1]

        metric_values = []
        for m in core_metrics:
            val = last_stats.get(m, 0.0)
            if isinstance(val, (float, np.floating)):
                metric_values.append(f"{val:.4f}")
            else:
                metric_values.append("N/A")

        group_auc_strs = []

        for k in fixed_group_keys:
            if k in last_stats:
                v = last_stats[k]
                group_name_short = k.replace('_auc', '').replace('age', '').replace('female', 'F').replace('male', 'M').replace(' ', '')
                if isinstance(v, (float, np.floating)):
                    group_auc_strs.append(f"{group_name_short}:{v:.4f}")

        group_auc_display = " | ".join(group_auc_strs)
        print(f"{name:<10} | " + " | ".join([f"{v:<9}" for v in metric_values]) + f" | {group_auc_display}")

    print("=" * 120)
    if log_writer is not None:
        log_writer.close()


def clear_cache():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("--- Cache cleared ---")


if __name__ == '__main__':
    for seed in [42, 123, 31415]:
        print(f"========== Start Experiment (Seed: {seed}) ==========")
        args = get_args_parser()
        args = args.parse_args()
        if args.output_dir:
            Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        args.epochs = args.local_epochs
        args.seed = seed
        main(args)
        clear_cache()
        print(f"========== End Experiment (Seed: {seed}) ==========")