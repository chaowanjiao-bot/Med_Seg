# Manuscript-code alignment

The primary reproducibility entry point is `configs/paper_sam2d3d_pfn.json`.

Implemented from the manuscript:
- frozen MobileSAM TinyViT image encoder, 1024 x 1024 input, per-slice min-max normalization;
- one gated PFM at the compressed 3D feature resolution using the stated residual injection equation;
- adaptive 4 x 8 x 8 (D x H x W, i.e. 8 x 8 x 4 in manuscript order) token grid;
- four Transformer layers, eight heads, 256-dimensional embeddings and learnable 3D positional encoding;
- residual 3D decoder, decoder attention at both skip stages, and multi-scale context aggregation;
- explicit deep-supervision weights, sliding-window overlap 0.5 and threshold 0.5;
- physical-space HD95 and ASD evaluation.

Ablations are under `configs/ablations/`. `configs/kits23_sam2d3d_pfn.json` is the KiTS23 experiment configuration. `configs/mri_heldout_template.json` must be populated with the real 14 held-out MRI IDs before final evaluation; IDs are intentionally not invented.

Run tests with `python -m unittest discover -s tests -v`. Profile a patch with `python scripts/profile_model.py --config configs/paper_sam2d3d_pfn.json`. Full-volume inference time and FLOPs must be measured using the same sliding-window setup as the manuscript.

Important: this architecture differs from checkpoints produced by the previous repository version. Retrain all folds and regenerate every reported numerical result before claiming reproduction.
