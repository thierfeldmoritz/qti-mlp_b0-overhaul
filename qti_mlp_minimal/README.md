# QTI MLP Minimal

Minimal training and inference interface for the legacy QTI MLP architecture.

The original scripts normalize signal input with a masked, subject-wise z-score
over spatial voxels and diffusion encodings. This minimal interface defaults to
voxel-wise `S/b0` normalization instead:

1. negative signal values are clipped to zero
2. channel 0 is treated as the reordered/averaged b0 image
3. every voxel signal vector is divided by its own channel-0 value
4. voxels with invalid or zero channel-0 values are excluded from training

Legacy input z-score is available only by explicitly setting
`input_norm: "legacy_zscore"` and `legacy_input_zscore: true` in the config.
The old `input_norm: "s0"` spelling is accepted as a compatibility alias.

## Cross-validation training

Smoke test:

```powershell
.\.venv\Scripts\python.exe -m qti_mlp_minimal.train_cv --config qti_mlp_minimal\configs\qtipm_pipe8_sub_min_pp_cv18_s0.json --folds 1 --epochs 1 --run-name-suffix _smoke
```

Full 18-fold run:

```powershell
.\.venv\Scripts\python.exe -m qti_mlp_minimal.train_cv --config qti_mlp_minimal\configs\qtipm_pipe8_sub_min_pp_cv18_s0.json
```

Model artifacts are written below `E:\projects\qti-mlp\results\qti_mlp_minimal`.
Future prediction maps should be written below `E:\projects\qti-mlp\fit\qti_mlp_minimal`.

Corrected full-ground-truth GPU runs:

```powershell
.\qti_mlp_minimal\launch_full_gt_cv_training.ps1
```

First-run MLP-only performance evaluation:

```powershell
.\.venv\Scripts\python.exe -m qti_mlp_minimal.eval_run --config qti_mlp_minimal\configs\eval_first_run_sub_min_pp_mlp_only.json
```

Corrected full-GT performance evaluations:

```powershell
.\.venv\Scripts\python.exe -m qti_mlp_minimal.eval_run --config qti_mlp_minimal\configs\eval_full_gt_sub_min_pp_fit_vs_mlp.json
.\.venv\Scripts\python.exe -m qti_mlp_minimal.eval_run --config qti_mlp_minimal\configs\eval_full_gt_sub_min_mc_fit_vs_mlp.json
```
