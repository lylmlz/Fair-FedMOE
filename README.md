# Fair-FedMOE: Group-Fair One-Shot Federated Learning via Prototype-Guided Experts for Medical Imaging Analysis

<p align="center">
  <img src="assets/framework.png" width="90%">
</p>

> **Fair-FedMOE: Group-Fair One-Shot Federated Learning via Prototype-Guided Experts for Medical Imaging Analysis**
>
> Under review at ICML 2026

## 📋 Abstract
Group fairness can ensure equitable performance across different demographic subgroups for medical image analysis. However, the current fine-tuned foundation models (FMs) exhibit significant subgroup disparity. One-shot federated learning (OFL) can potentially mitigate this by leveraging cross-institutional data diversity within a single communication round. But heterogeneous distributions across medical institutions may cause OFL local models to diverge severely, resulting in parameter conflicts that amplify disparity upon aggregation. To address these challenges, we propose Fair-FedMOE, a group-fair OFL framework for medical FMs. During local training, Fairness-aware Expert Routing routes samples to group-specific experts via learnable prototypes, enabling subgroup-specialized learning to capture group-specific features without inter-group interference. During model aggregation, Prototype-guided Differential Aggregation computes personalized weights based on prototype similarity and applies differentiated aggregation strategies to filter conflicting updates. We propose RES-AUC, a Rawlsian justice-inspired metric that evaluates fairness based on worst-group performance and remains stable as the number of sensitive groups increases. Comprehensive experiments on diverse retinal datasets covering different modalities and diseases, using retinal-specific and general-purpose FMs, show consistent fairness gains without sacrificing accuracy.

## 📁 Project Structure

```
Fair-FedMOE/
├── dr_main_pfedMA_RETFound_intersectional.py    # DR detection with RETFound
├── dr_main_pfedMA_DINOV3_intersectional.py      # DR detection with DINOv3
├── glaucoma_main_pfedMA_RETFound_intersectional.py  # Glaucoma detection with RETFound
├── glaucoma_main_pfedMA_DINOV3_intersectional.py    # Glaucoma detection with DINOv3
├── engine_finetune.py                           # Training and evaluation engine
├── utils/
│   ├── models_vit.py      # FairViT_MoE model architecture
│   ├── datasets.py        # Dataset loading utilities
│   ├── eval_metric.py     # Evaluation metrics including RES-AUC
│   ├── imbalance_loss.py  # Imbalanced learning loss functions
│   ├── lr_decay.py        # Layer-wise learning rate decay
│   ├── lr_sched.py        # Learning rate scheduler
│   ├── misc.py            # Miscellaneous utilities
│   └── pos_embed.py       # Position embedding interpolation
├── checkpoints/           # Pre-trained model checkpoints
├── data/                  # Dataset directory
└── README.md
```

## 🔧 Installation

### Requirements

```bash
# Create conda environment
conda create -n fairfedmoe python=3.10 -y
conda activate fairfedmoe

# Install PyTorch (adjust CUDA version as needed)
pip install torch==2.6.0 torchvision==0.21.0

# Install dependencies
pip install timm==1.0.21
pip install fairlearn==0.13.0
pip install scikit-learn==1.4.2
pip install pandas==2.3.3
pip install tensorboard==2.17.1
pip install opencv-python==4.9.0.80
pip install Pillow==10.2.0
```

### Pre-trained Models

Download the pre-trained foundation models:

| Model | Download Link |
|-------|---------------|
| RETFound-CFP | [RETFound_mae_natureCFP.pth](https://github.com/rmaphoh/RETFound_MAE) |
| DINOv3-ViT-L/16 | [dinov3_vitl16_pretrain.pth](https://github.com/facebookresearch/dinov3) |

Place the downloaded checkpoints in the `./checkpoints/` directory.

## 📊 Datasets

We evaluate Fair-FedMOE on two clinical tasks:

### Diabetic Retinopathy (DR) Detection (3 Clients)

| Dataset | Imaging Device | Samples | Download |
|---------|---------------|---------|----------|
| BRSET | Nikon/Canon Fundus | 10,809 | [Link](https://physionet.org/content/brazilian-ophthalmological/1.0.0/) |
| mBRSET | Smartphone Camera | 4,884 | [Link](https://physionet.org/content/mbrset/1.0/) |
| ODIR-5K | Canon/Zeiss/Kowa Fundus | 6,392 | [Link](https://odir2019.grand-challenge.org/) |

### Glaucoma Detection (2 Clients)

| Dataset | Imaging Device | Samples | Download |
|---------|---------------|---------|----------|
| Harvard-FairVLMed | SLO | 10,000 | [Link](https://github.com/Harvard-AI-and-Robotics-Lab/FairCLIP) |
| FairFedMed-Oph | SLO | 15,165 | [Link](https://github.com/Harvard-Ophthalmology-AI-Lab/FairFedMed) |

### Data Preparation

Organize your data as follows:

```
data/
├── BRSET/
│   ├── fundus_photos/
│   └── dataset_multilabel_split.csv
├── mBRSET/
│   ├── images/
│   └── dataset_multilabel_split.csv
├── ODIR-5K/
│   ├── preprocessed_images/
│   └── dataset_multilabel_split.csv
├── Harvard-FairVLMed/
│   ├── Training/
│   ├── Validation/
│   ├── Test/
│   └── dataset_multilabel_split.csv
└── FairFedMed-Oph/
    ├── images/
    └── dataset_multilabel_split.csv
```

## 🚀 Training

### DR Detection with RETFound

```bash
python dr_main_pfedMA_RETFound_intersectional.py \
    --model RETFound_prototype_MoE \
    --finetune ./checkpoints/RETFound_mae_natureCFP.pth \
    --batch_size 64 \
    --epochs 50 \
    --blr 5e-3 \
    --layer_decay 0.65 \
    --warmup_epochs 10 \
    --nb_classes 2 \
    --temperature 0.1 \
    --contrast_loss_weight 0.1 \
    --lambda_sign 1e-4 \
    --lambda_l1 1e-4 \
    --output_dir ./output_dir/dr_retfound \
    --seed 42
```

### DR Detection with DINOv3

```bash
python dr_main_pfedMA_DINOV3_intersectional.py \
    --model DINOv3_prototype_MoE \
    --finetune ./checkpoints/dinov3_vitl16_pretrain.pth \
    --batch_size 64 \
    --epochs 50 \
    --blr 1e-3 \
    --layer_decay 0.85 \
    --warmup_epochs 10 \
    --nb_classes 2 \
    --temperature 0.1 \
    --contrast_loss_weight 0.1 \
    --lambda_sign 1e-4 \
    --lambda_l1 1e-4 \
    --output_dir ./output_dir/dr_dinov3 \
    --seed 42
```

### Glaucoma Detection with RETFound

```bash
python glaucoma_main_pfedMA_RETFound_intersectional.py \
    --model RETFound_prototype_MoE \
    --finetune ./checkpoints/RETFound_mae_natureCFP.pth \
    --batch_size 64 \
    --epochs 50 \
    --blr 5e-3 \
    --layer_decay 0.65 \
    --warmup_epochs 10 \
    --nb_classes 2 \
    --temperature 0.1 \
    --contrast_loss_weight 0.1 \
    --lambda_sign 1e-4 \
    --lambda_l1 1e-4 \
    --output_dir ./output_dir/glaucoma_retfound \
    --seed 42
```

### Glaucoma Detection with DINOv3

```bash
python glaucoma_main_pfedMA_DINOV3_intersectional.py \
    --model RETFound_prototype_MoE \
    --finetune ./checkpoints/dinov3_vitl16_pretrain.pth \
    --batch_size 64 \
    --epochs 50 \
    --blr 1e-3 \
    --layer_decay 0.85 \
    --warmup_epochs 10 \
    --nb_classes 2 \
    --temperature 0.1 \
    --contrast_loss_weight 0.1 \
    --lambda_sign 1e-4 \
    --lambda_l1 1e-4 \
    --output_dir ./output_dir/glaucoma_retfound \
    --seed 42


## 🙏 Acknowledgements

This codebase builds upon the following excellent works:
- [RETFound](https://github.com/rmaphoh/RETFound_MAE) - Retinal foundation model
- [DINOv3](https://github.com/facebookresearch/dinov3) - Self-supervised vision transformer
- [FairFedMed](https://github.com/Harvard-Ophthalmology-AI-Lab/FairFedMed) - Fairness in federated medical imaging
- [timm](https://github.com/huggingface/pytorch-image-models) - PyTorch Image Models

## 📧 Contact

For questions or issues, please open an issue on GitHub or contact the authors.

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
