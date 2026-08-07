# SAM2D-3D Medical Segmentation

This repository contains the training and evaluation pipeline for nnU-Net-style renal segmentation data.

## Contents

- `preprocessed data/`: nnU-Net-style `.npz` cases, each with `data[0]` as image and `data[1]` as label.
- `splits_final.pkl`: original 5-fold split file.
- `processed/splits/renal_nnunet_5fold/`: converted JSON fold splits used by the training scripts.
- `mobilesam_models/mobile_sam.pt`: MobileSAM checkpoint.
- `src/`, `scripts/`, `configs/`: model, data loading, training, inference, and evaluation code.

Labels use `-1`, `0`, and `1`. The training code treats `label > 0` as foreground and ignores `label == -1` in the loss and metrics.

## nnU-Net-Style Training Details

The default nnU-Net config follows the common nnU-Net training protocol:

- 5-fold split is converted from `splits_final.pkl`.
- One epoch uses `num_iterations_per_epoch=250` instead of one pass over cases.
- Training-time validation uses `num_val_iterations_per_epoch=50` patch iterations.
- Foreground patch oversampling uses `oversample_foreground_percent=0.33`.
- Optimizer is SGD with momentum `0.99`, Nesterov, weight decay `3e-5`.
- Learning rate uses polynomial decay with power `0.9`.
- Segmentation loss is Dice + BCE/CE with ignore-mask support.
- Deep supervision uses normalized nnU-Net-style weights.
- Augmentation includes mirroring, 90-degree rotation, spatial scaling, low-resolution simulation, Gaussian blur, brightness multiplication, contrast, gamma/inverted gamma, intensity shift/scale, and Gaussian noise.

## Prepare Splits

```bash
python scripts/convert_splits_final.py --splits splits_final.pkl --output-dir processed/splits/renal_nnunet_5fold
```

## Train

Single GPU, fold 0:

```bash
CUDA_VISIBLE_DEVICES=6 python scripts/train.py --config configs/renal_sam2d3d_nnunet.json --fold 0
```

Five folds can be run in separate terminal windows by changing `CUDA_VISIBLE_DEVICES` and `--fold`.

## Model Version V2

The baseline model uses `model_version=v1`. The V2 model is implemented in `network_v2.py` and is enabled by the V2 configs:

```bash
CUDA_VISIBLE_DEVICES=6 python scripts/train.py --config configs/renal_sam2d3d_nnunet_v2.json --fold 0
```

V2 follows the same design principle: MobileSAM 2D prior extraction, 3D prior fusion, transformer-based context modeling, and deep supervision. The internal modules include residual 3D blocks, spatial-channel prior fusion, shallow prior fusion, decoder attention gates, and multi-scale transformer context.

## Test

```bash
CUDA_VISIBLE_DEVICES=6 python scripts/infer.py --config configs/renal_sam2d3d_nnunet.json --fold 0 --checkpoint runs/renal_sam2d3d_nnunet/fold_0/best.pt --split test --overlap 0.5
python scripts/evaluate_predictions.py --config configs/renal_sam2d3d_nnunet.json --fold 0 --split test
```

## Summarize CV

```bash
python scripts/summarize_cv_metrics.py --config configs/renal_sam2d3d_nnunet.json --num-folds 5 --split test
```
