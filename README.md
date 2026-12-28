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

## Paper-Reproduction Configuration

`configs/paper_sam2d3d_pfn.json` implements the training protocol reported in the manuscript:

- v1 SAM2D-3D prior-fusion network;
- frozen MobileSAM TinyViT image encoder with 1024 x 1024 slice input;
- 32 x 128 x 128 training and inference patches in D x H x W order;
- batch size 2, AdamW, 300 epochs, and cosine learning-rate scheduling;
- Dice + BCE segmentation loss;
- cross-slice consistency (weight 0.5);
- supervised contrastive learning with fold-specific foreground-proportion decile bins (weight 0.1, temperature 0.07);
- labelled perturbation consistency with Gaussian noise standard deviation 0.1 (weight 0.3);
- random rotations up to 15 degrees per axis and elastic deformation.

Download the official MobileSAM checkpoint and place it at `mobilesam_models/mobile_sam.pt`. The private MRI data are not distributed. Prepare the data in the nnU-Net-style format documented above, then run:

```bash
python scripts/train.py --config configs/paper_sam2d3d_pfn.json --fold 0
```

Repeat with `--fold 1` through `--fold 4` for five-fold cross-validation. The fully resolved configuration, including the fold-specific contrastive decile edges, is saved as `resolved_config.json` in each run directory.

> The 1024 x 1024 MobileSAM branch can be memory intensive. The paper configuration intentionally preserves the reported input size; reducing it changes the experimental protocol.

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

### Reporting units and standard deviations

For Table 3, first evaluate each validation split with `--fold 0` through
`--fold 4` and `--split val`. Then run:

```bash
python scripts/summarize_cv_metrics.py --config configs/paper_sam2d3d_pfn.json --num-folds 5 --split val --unit fold --ddof 1
```

CV defaults to equal weighting of fold means and sample SD (denominator
K-1 for K valid folds). Use `--unit case` to pool case rows instead, checking
that the selected splits contain each patient once. The earlier pooled
population convention is available with `--unit case --ddof 0`.
Single-split evaluation always uses cases and defaults to sample SD.
Both scripts accept `--ddof 0` for population SD. Confirm the reporting
unit and denominator against the original run records for each experiment.

JSON reports unit, ddof and valid_n per metric. CV also reports per_fold
summaries. A missing predicted surface with a nonempty reference yields
NaN for HD95 and ASD in CSV. Undefined distances (including legacy infinity)
are excluded only from distance summaries. Zero overlap scores are retained.
Undefined summary values are JSON null. Preserve the JSON before rerunning
the same split with different settings, as the filename is unchanged.

## Exact manuscript alignment

See [MANUSCRIPT_ALIGNMENT.md](MANUSCRIPT_ALIGNMENT.md). The aligned architecture requires retraining; legacy checkpoints are not compatible.

