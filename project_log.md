# Project Log

## 2026-05-08 15:43 +02:00 - Add local agent instructions

- Goal: Document local working rules for the legacy QTI MLP publication codebase.
- Changes made: Added `AGENTS.md` with project context, protected-core rules, expected upper-layer edit scope, change logging requirements, data safety rules, and working style guidance.
- Files changed: `AGENTS.md` lines 1-44; `project_log.md` lines 1-9.
- What was checked: Confirmed no existing `AGENTS.md` or `project_log.md` was present before creation.
- Next steps or risks: Future edits should append to this log with exact changed line ranges.

## 2026-05-08 16:53 +02:00 - Install equivalence-test dependencies

- Goal: Prepare the repo-local Python environment for old-vs-minimal QTI MLP prediction equivalence tests.
- Changes made: Installed packages into `.venv` with `.\.venv\Scripts\python.exe -m pip install torch numpy scipy pandas nibabel`.
- Files changed: `project_log.md` lines 10-17.
- What was checked: Verified imports and versions: torch 2.11.0+cpu, nibabel 5.4.2, numpy 2.4.4, scipy 1.17.1, pandas 3.0.2.
- Next steps or risks: No Python 3.12 fallback was needed; future tests should run with `.venv\Scripts\python.exe`.

## 2026-05-08 17:07 +02:00 - Add and run 17P inference wrapper

- Goal: Run QTI MLP 17P ensemble inference on `sub-124_ses-20260427_run-01_pp.nii.gz` without modifying source data.
- Changes made: Added `qti_mlp_protocol.py` for reference-protocol reordering with averaged b0 volumes; added `qti_mlp_infer.py` for old-core 17P ensemble inference and z-score reversal; installed matplotlib because the legacy core imports it.
- Files changed: `qti_mlp_protocol.py` lines 1-95; `qti_mlp_infer.py` lines 1-100; `project_log.md` lines 18-25.
- What was checked: Ran inference with 18 models; wrote reordered 54-volume NIfTI, reorder report, five invariant prediction NIfTIs, and `dps_pred.mat`.
- Next steps or risks: This run used no mask, so every voxel was predicted; inspect maps/QC before using values quantitatively.

## 2026-05-08 17:56 +02:00 - Save reordered XPS for MLP inference

- Goal: Make protocol reordering manually verifiable with a derived reordered `xps.mat`, not only a CSV report.
- Changes made: Updated `qti_mlp_protocol.py` to build and save a 54-row reordered XPS alongside the reordered NIfTI; updated `qti_mlp_infer.py` to report the XPS output path; changed the CSV report to include source and reference b/b_delta values as readable decimal text.
- Files changed: `qti_mlp_protocol.py` lines 1-158; `qti_mlp_infer.py` lines 1-102; `project_log.md` lines 26-33.
- What was checked: Reran 17P inference to `E:\projects\ir-qti\results\qti_mlp\sub-124_ses-20260427\run-01\mlp_17p_pp_nomask_with_xps`; verified reordered XPS fields `n`, `b`, `b_delta`, `b_eta`, `bt`, `u`, and `s_ind`, with `n=54`, one b0 row, and reference-order `b`/`b_delta`.
- Next steps or risks: The previous output folder report CSV appeared locked by another process, so the updated run was written to a fresh `_with_xps` output folder.

## 2026-05-11 11:45 +02:00 - Run 17P inference for three IR-QTI scans

- Goal: Run the same QTI MLP 17P ensemble inference workflow on `sub-115_ses-20260331`, `sub-119_ses-20260415`, and `sub-124_ses-20260323`.
- Changes made: No code changes; ran `qti_mlp_infer.py` for each scan with the associated `_pp_xps.mat`, reference XPS `E:\projects\qti-mlp-qc\preproc\xps_sub_min_pp.mat`, and 17P model root `C:\Users\o998e\phd\docs\qti_mlp_models\BENCHMARK_ABSTRACT`.
- Files changed: `project_log.md` lines 34-41.
- What was checked: For all three runs, source NIfTI shape was `(110, 110, 1, 56)`, reordered shape was `(110, 110, 1, 54)`, b0 sources were `[0, 16, 39]` with max b0-average difference `0.0`, reordered XPS had `n=54` and reference-matching `b`/`b_delta`, and five finite prediction maps were written.
- Next steps or risks: Runs were maskless, so every voxel including background was predicted.

## 2026-05-11 11:51 +02:00 - Run 17P inference for sub-142

- Goal: Run the same QTI MLP 17P ensemble inference workflow on `sub-142_ses-20260415`.
- Changes made: No code changes; ran `qti_mlp_infer.py` with `E:\projects\qti-ml\preproc\sub-142_ses-20260415\run-01\sub-142_ses-20260415_run-01_pp.nii.gz`, its associated `_pp_xps.mat`, reference XPS `E:\projects\qti-mlp-qc\preproc\xps_sub_min_pp.mat`, and the 17P model root.
- Files changed: `project_log.md` lines 42-49.
- What was checked: Source NIfTI shape was `(88, 88, 24, 56)`, reordered shape was `(88, 88, 24, 54)`, b0 sources were `[0, 16, 39]` with max b0-average difference `0.0`, reordered XPS had `n=54` and reference-matching `b`/`b_delta`, and five finite prediction maps were written.
- Next steps or risks: Run was maskless, so every voxel including background was predicted.

## 2026-05-11 15:09 +02:00 - Run 17P inference for QTI MLP QC P2 cases

- Goal: Run QTI MLP 17P ensemble inference on the two `QTI_MLP_P2` QC inputs.
- Changes made: No code changes; ran `qti_mlp_infer.py` on `og_NII_dn_db_dg_tp_mc_b0_avg_sub_min_pp.nii.gz` and `og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz` using the case-local `xps_sub_min_pp.mat` and shared QC reference XPS.
- Files changed: `project_log.md` lines 50-57.
- What was checked: Both source and reordered NIfTIs were `(88, 88, 24, 54)` with max reorder difference `0.0`; reordered XPS had `n=54` and reference-matching `b`/`b_delta`; five finite prediction maps were written for each QC input.
- Next steps or risks: Runs were maskless, so every voxel including background was predicted.

## 2026-05-11 15:28 +02:00 - Rerun last QC case with 16P P1 ensemble

- Goal: Refit the last QTI MLP QC case using only the 16P `ts__vs_P1` model variants and their matching z-score CSV files.
- Changes made: Updated `qti_mlp_infer.py` to accept `--model-glob` and `--ensemble-label`, validate matching z-score files, and name outputs after the selected ensemble; ran inference on `og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz` with the three `QTI_MLP_16P_bm_ABSTRACT_sub_min_case_m_ens_f18_ts__vs_P1_20231031_{09h,10h,11h}_ep100_LR1e-03_bs512_outnorm_sched_92` models.
- Files changed: `qti_mlp_infer.py` lines 1-109; `project_log.md` lines 58-65.
- What was checked: Found exactly three 16P model files and their z-score CSVs; source and reordered NIfTIs were `(88, 88, 24, 54)` with max reorder difference `0.0`; reordered XPS had `n=54` and reference-matching `b`/`b_delta`; five finite `16P_vs_P1_20231031_09h_10h_11h_ensemble` prediction maps and `dps_pred.mat` were written.
- Next steps or risks: Run was maskless, so every voxel including background was predicted.

## 2026-05-11 15:31 +02:00 - Rerun QC case with 18-model 16P rolling ensemble

- Goal: Correct the previous QC rerun by using the full 18-model 16P rolling `ts_Px_vs_Py` ensemble rooted at `QTI_MLP_16P_bm_ABSTRACT_sub_min_case_m_ens_f18_ts_P1_vs_P10_20231028_18h_ep100_LR1e-03_bs512_outnorm_sched_92`.
- Changes made: Updated `qti_mlp_infer.py` to parse both normal comma CSV z-score files and the one legacy LaTeX-style z-score file; ran inference on `og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz` with model glob `QTI_MLP_16P_bm_ABSTRACT_sub_min_case_m_ens_f18_ts_P*_vs_P*_20231028_*_ep100_LR1e-03_bs512_outnorm_sched_92`.
- Files changed: `qti_mlp_infer.py` lines 1-125; `project_log.md` lines 66-73.
- What was checked: Found 18 model files and parsed all 18 z-score files to shape `(2, 5)`; source and reordered NIfTIs were `(88, 88, 24, 54)` with max reorder difference `0.0`; reordered XPS had `n=54` and reference-matching `b`/`b_delta`; five finite `16P_20231028_rolling_Px_ensemble` prediction maps and `dps_pred.mat` were written.
- Next steps or risks: Run was maskless, so every voxel including background was predicted.

## 2026-05-11 15:38 +02:00 - Run QC case with one 16P sub_min_pp model

- Goal: Run QTI MLP inference on the last QC case with only `QTI_MLP_16P_bm_ABSTRACT_sub_min_pp_case_m_ens_f18_ts_P2_vs_P11P3P12P4_20231029_08h_ep100_LR1e-03_bs512_outnorm_sched_92`.
- Changes made: No code changes; ran `qti_mlp_infer.py` with an exact one-model glob and ensemble label `single_16P_sub_min_pp_P2_vs_P11P3P12P4_20231029_08h`.
- Files changed: `project_log.md` lines 74-81.
- What was checked: Found exactly one model file and matching z-score CSV; source and reordered NIfTIs were `(88, 88, 24, 54)` with max reorder difference `0.0`; reordered XPS had `n=54` and reference-matching `b`/`b_delta`; five finite single-model prediction maps and `dps_pred.mat` were written.
- Next steps or risks: Run was maskless, so every voxel including background was predicted.

## 2026-05-11 15:51 +02:00 - Run QC case with Abstract_High_Res model

- Goal: Run QTI MLP inference on the last QC case with the single model in `C:\Users\o998e\phd\docs\qti_mlp_models\Abstract_High_Res`.
- Changes made: Updated `qti_mlp_infer.py` to load the Abstract_High_Res checkpoint layout with linear layers at indices `0`, `2`, `5`, `8`, and `10`; ran `qti_mlp_infer.py` with ensemble label `single_abstract_high_res_16P_vs_P1_20231031_13h_ep125`.
- Files changed: `qti_mlp_infer.py` lines 1-160; `project_log.md` lines 82-89.
- What was checked: Found exactly one Abstract_High_Res model and matching z-score CSV; source and reordered NIfTIs were `(88, 88, 24, 54)` with max reorder difference `0.0`; reordered XPS had `n=54` and reference-matching `b`/`b_delta`; five finite prediction maps and `dps_pred.mat` were written.
- Next steps or risks: Run was maskless, so every voxel including background was predicted.

## 2026-05-11 16:02 +02:00 - Run QC case with 2025_ISMRM model

- Goal: Run QTI MLP inference on the last QC case with the single model in `C:\Users\o998e\phd\docs\qti_mlp_models\2025_ISMRM`.
- Changes made: No code changes; ran `qti_mlp_infer.py` with model `QTI_MLP_16P_bm_ABSTRACT_sub_min_case_m_ens_f18_ts_P2_vs_P11_20231029_12h_ep100_LR1e-03_bs512_outnorm_sched_92` and ensemble label `single_2025_ISMRM_16P_P2_vs_P11_20231029_12h`.
- Files changed: `project_log.md` lines 90-97.
- What was checked: Found exactly one 2025_ISMRM model and matching z-score CSV; source and reordered NIfTIs were `(88, 88, 24, 54)` with max reorder difference `0.0`; reordered XPS had `n=54` and reference-matching `b`/`b_delta`; five finite prediction maps and `dps_pred.mat` were written.
- Next steps or risks: Run was maskless, so every voxel including background was predicted.

## 2026-05-11 16:28 +02:00 - Rerun 2025_ISMRM QC inference with manual mask

- Goal: Test whether manual-mask input normalization changes the 2025_ISMRM QC inference, especially C_MD bias.
- Changes made: No code changes; reran `qti_mlp_infer.py` on `og_NII_sub_min_dn_db_dg_tp_mc_b0_avg.nii.gz` with `E:\projects\qti-mlp-qc\preproc\QTI_MLP_P2\manual_mask.nii.gz`, the 2025_ISMRM model, and ensemble label `single_2025_ISMRM_16P_P2_vs_P11_20231029_12h_masked`.
- Files changed: `project_log.md` lines 98-105.
- What was checked: Manual mask had 59,867 of 185,856 voxels; source and reordered NIfTIs were `(88, 88, 24, 54)` with max reorder difference `0.0`; reordered XPS had `n=54` and reference-matching `b`/`b_delta`; five finite masked prediction maps and `dps_pred.mat` were written.
- Next steps or risks: Inside-mask C_MD mean changed from 0.1590 in the maskless run to 0.1165 in the masked run, confirming that input-normalization mask choice materially affects global C_MD.

## 2026-05-11 16:41 +02:00 - Rerun IR-QTI patient inference with masks

- Goal: Rerun the previously processed IR-QTI patient `sub-*` cases with their same-folder `*_pp_mask.nii.gz` masks using the 2025_ISMRM model.
- Changes made: Updated `qti_mlp_infer.py` to load mask files in the interface layer instead of relying on the legacy core mask reader, so 2D single-slice and 3D masks are converted to the core's `(file, slice, x, y)` tensor layout; reran `sub-115_ses-20260331`, `sub-119_ses-20260415`, `sub-124_ses-20260323`, and `sub-124_ses-20260427` with model `QTI_MLP_16P_bm_ABSTRACT_sub_min_case_m_ens_f18_ts_P2_vs_P11_20231029_12h_ep100_LR1e-03_bs512_outnorm_sched_92`.
- Files changed: `qti_mlp_infer.py` lines 23-44; `project_log.md` lines 106-113.
- What was checked: Each output folder contains reordered NIfTI, reordered XPS, reorder report, five prediction maps, and `dps_pred.mat`; each report has 54 reference volumes with b0 averaged from source indices `0,16,39`; mask voxel counts were 3,520, 3,839, 3,564, and 3,303 respectively, and all inside-mask C_MD values were finite.
- Next steps or risks: `sub-142_ses-20260415` was not rerun because no same-folder `*_pp_mask.nii.gz` was found; the folder only contained `sub-142_ses-20260415_run-01_raw_ones_mask.nii.gz`.

## 2026-05-11 16:42 +02:00 - Save masked patient inference to corrected IR-QTI qti-mlp folder

- Goal: Write the masked IR-QTI patient inference outputs to `E:\projects\ir-qti\results\qti-mlp` rather than the earlier `qti_mlp` folder.
- Changes made: No code changes; reran the same four masked 2025_ISMRM inferences for `sub-115_ses-20260331`, `sub-119_ses-20260415`, `sub-124_ses-20260323`, and `sub-124_ses-20260427` into the hyphenated `qti-mlp` results folder.
- Files changed: `project_log.md` lines 114-120.
- What was checked: Each corrected output folder contains one reordered NIfTI, one reordered XPS, one reorder report, five prediction NIfTIs, and one `dps_pred.mat`.
- Next steps or risks: Earlier outputs in `E:\projects\ir-qti\results\qti_mlp` were left untouched.

## 2026-05-12 14:45 +02:00 - Create QTI+ PP mask for sub-142

- Goal: Create a same-folder `*_pp_mask.nii.gz` for `sub-142_ses-20260415` so it can be used by the QTI MLP inference wrapper.
- Changes made: No code changes; reproduced the QTI+ `simple_mask` approach from `C:\Users\o998e\phd\code\qtiplus\helper functions\simple_mask.m`: sum PP volumes, apply two 5x5x5 median-filter passes, run per-slice Otsu thresholding, and fill holes slice by slice.
- Files changed: `project_log.md` lines 122-128; wrote derived mask `E:\projects\qti-ml\preproc\sub-142_ses-20260415\run-01\sub-142_ses-20260415_run-01_pp_mask.nii.gz`.
- What was checked: Read-back mask shape is `(88, 88, 24)`, dtype `uint8`, values are binary `[0, 1]`, and the mask contains 55,297 voxels.
- Next steps or risks: This is an automatically generated QTI+ style mask, not a manually edited mask.

## 2026-05-12 15:00 +02:00 - Run masked sub-142 inference with 2025_ISMRM model

- Goal: Run QTI MLP inference for `sub-142_ses-20260415` using the last network configuration and the newly available PP mask.
- Changes made: No code changes; ran `qti_mlp_infer.py` with model `QTI_MLP_16P_bm_ABSTRACT_sub_min_case_m_ens_f18_ts_P2_vs_P11_20231029_12h_ep100_LR1e-03_bs512_outnorm_sched_92`, reference XPS `E:\projects\qti-mlp-qc\preproc\xps_sub_min_pp.mat`, and output folder `E:\projects\qti-ml\results\qti-mlp\sub-142_ses-20260415\run-01\mlp_2025_ISMRM_pp_masked_with_xps`.
- Files changed: `project_log.md` lines 130-136.
- What was checked: Reorder report has 54 reference volumes, source indices span 1-55 for non-b0 volumes, and b0 was averaged from source indices `0,16,39`; output contains five prediction NIfTIs and one `dps_pred.mat`; current PP mask read-back is binary `(88, 88, 24)` with 63,593 voxels, and all inside-mask C_MD values are finite with mean `0.13827878215787204`.
- Next steps or risks: The PP mask file timestamp changed after the initial mask creation entry, so the inference log records the mask count actually used/read at verification time.

## 2026-05-12 16:10 +02:00 - Create MLP versus QTI+ QC HTML report

- Goal: Create an HTML report over the recently fitted MLP subjects, comparing MLP maps to QTI+ pipe 8 fits on preprocessed data, with WLLS used for `sub-142_ses-20260415`.
- Changes made: Added `make_mlp_qc_report.py`, which loads the five MLP invariants, matching reference maps, and subject masks; renders MLP, reference, and `MLP - reference` panels with a diverging difference map; and writes an HTML report with per-map mean, bias, and MAE.
- Files changed: `make_mlp_qc_report.py` lines 1-218; `project_log.md` lines 138-144.
- What was checked: Report rendered to `E:\projects\ir-qti\results\qti-mlp\reports\mlp_vs_qtiplus_pipe8_20260512\index.html` with 25 PNG panels for five subjects and five invariants; reference directories were `input-pp\method-qtiplus\qtiplus-pipe-8` for the four IR-QTI cases and `input-pp\method-wlls\wlls` for sub-142.
- Next steps or risks: The sub-142 WLLS `C_MD` and `C_c` values are on a very different numeric scale from the MLP maps, so the report preserves the large differences rather than rescaling them away.

## 2026-05-12 16:16 +02:00 - Regenerate MLP QC report with grayscale scalar maps

- Goal: Repeat the MLP versus reference HTML report with grayscale scalar maps and fixed display windows.
- Changes made: Updated `make_mlp_qc_report.py` to use grayscale for the MLP/reference panels, fixed scalar windows to `0..1` for MD/FA/uFA/C_c and `0..0.4` for C_MD, and wrote the regenerated report to a separate `_grayscale` folder.
- Files changed: `make_mlp_qc_report.py` lines 15-20, 136-145, 175-180, and 204-205; `project_log.md` lines 146-152.
- What was checked: Report rendered to `E:\projects\ir-qti\results\qti-mlp\reports\mlp_vs_qtiplus_pipe8_20260512_grayscale\index.html` with 25 PNG panels.
- Next steps or risks: Difference panels still use a zero-centered diverging colormap so positive and negative differences remain visually distinct.

## 2026-05-12 16:52 +02:00 - Correct MD map selection in grayscale QC report

- Goal: Fix the grayscale QC report after MD panels incorrectly used the C_MD MLP map because the filename glob matched both `*_MD_pred.nii.gz` and `*_C_MD_pred.nii.gz`.
- Changes made: Updated `make_mlp_qc_report.py` to exclude `_C_MD_pred.nii.gz` when resolving the MLP MD map and set the MD display window to `0..3.5`; regenerated the grayscale report in place.
- Files changed: `make_mlp_qc_report.py` lines 15-20 and 76-82; `project_log.md` lines 154-160.
- What was checked: Verified the MD resolver now selects `*_MD_pred.nii.gz` and the C_MD resolver selects `*_C_MD_pred.nii.gz` for all five cases; MD means are now distinct from C_MD means and close to reference MD means; the grayscale report still contains 25 PNG panels.
- Next steps or risks: Previous grayscale report generated before this entry had incorrect MD panels and should be ignored.

## 2026-05-19 18:49 +02:00 - Add minimal QTI MLP package and start S0-normalized CV training

- Goal: Create a minimal QTI MLP interface with default voxel-wise `S/S0` input normalization and launch the first 18-fold CV training run on `E:\projects\qti-mlp\preproc`.
- Changes made: Added `qti_mlp_minimal` with the legacy MLP architecture, `data_utils.py` loaders, CV training CLI, inference CLI, protocol wrapper, README, and `qtipm_pipe8_sub_min_pp_cv18_s0.json`; default input normalization is `s0`, while legacy input z-score requires explicit `input_norm: "legacy_zscore"` and `legacy_input_zscore: true`.
- Files changed: `qti_mlp_minimal/__init__.py` lines 1-2; `qti_mlp_minimal/core.py` lines 1-29; `qti_mlp_minimal/data_utils.py` lines 1-117; `qti_mlp_minimal/train_cv.py` lines 1-186; `qti_mlp_minimal/train.py` lines 1-5; `qti_mlp_minimal/infer.py` lines 1-56; `qti_mlp_minimal/protocol.py` lines 1-3; `qti_mlp_minimal/README.md` lines 1-32; `qti_mlp_minimal/configs/qtipm_pipe8_sub_min_pp_cv18_s0.json` lines 1-55; `project_log.md` lines 162-168.
- What was checked: `compileall` passed; all 18 configured NIfTI/dps/mask/xps paths exist; fold 0 resolves to test `P1`, validation `P10`, and 16 train subjects; `S/S0` normalization gives channel 0 min/max `1.0/1.0` on valid P1 voxels; a one-fold one-epoch smoke run completed and wrote checkpoint, `2 x 5` z-score CSV, metadata JSON, resolved config, and loss CSV under `E:\projects\qti-mlp\results\qti_mlp_minimal\QTI_MLP_16P_qtipm_pipe8_sub_min_pp_s0_cv18_smoke`.
- Next steps or risks: Full 18-fold 100-epoch training was started as a background process at `E:\projects\qti-mlp\results\qti_mlp_minimal\QTI_MLP_16P_qtipm_pipe8_sub_min_pp_s0_cv18`; stdout/stderr are redirected to `train_stdout.log` and `train_stderr.log`, but stdout is currently buffered, so progress may only appear after flush or fold completion.

## 2026-05-20 12:19 +02:00 - Add loss reporting and averaged minimal inference

- Goal: Make the completed minimal CV run easier to inspect and add averaged prediction support for the 18-fold model ensemble.
- Changes made: Added `qti_mlp_minimal/report_losses.py` to summarize fold loss CSVs and render a loss curve PNG; updated `qti_mlp_minimal/infer.py` so `--model-dir` plus `--model-glob` can load multiple `.pt` checkpoints, reverse each checkpoint's label z-score CSV, and average predictions before writing maps.
- Files changed: `qti_mlp_minimal/report_losses.py` lines 1-66; `qti_mlp_minimal/infer.py` lines 1-78; `project_log.md` lines 170-176.
- What was checked: `compileall` passed; `python -m qti_mlp_minimal.infer --help` shows `--model`, `--model-dir`, and `--model-glob`; the full run has 18 checkpoints and 18 z-score CSVs; `loss_summary.csv` and `loss_curves.png` were written to `E:\projects\qti-mlp\results\qti_mlp_minimal\QTI_MLP_16P_qtipm_pipe8_sub_min_pp_s0_cv18`.
- Next steps or risks: Averaged inference has not yet been run on a case in this entry; use the same `s0` input normalization that the new models were trained with.

## 2026-05-20 12:26 +02:00 - Run minimal MLP test and patient ensemble inference

- Goal: Run inference for all 18 CV held-out test subjects with their respective fold model, and run IR-QTI patient inference with the averaged newly trained 18-model ensemble.
- Changes made: Updated `qti_mlp_minimal/infer.py` to optionally reorder an input NIfTI with `--xps` and `--ref-xps` before prediction, writing reordered NIfTI/XPS/report at the output root and maps under `prediction`; ran single-fold test-subject inference to `E:\projects\qti-mlp\fit\qti_mlp_minimal\cv18_s0_test_subjects`; ran 18-model averaged patient inference to each `E:\projects\ir-qti\results\qti-mlp\sub-*\run-01\mlp_minimal_cv18_s0_ensemble_with_xps`.
- Files changed: `qti_mlp_minimal/infer.py` lines 1-95; `project_log.md` lines 178-184.
- What was checked: All 18 test subjects have five prediction NIfTIs and `dps_pred.mat`; all four IR-QTI patient outputs have a 54-row reorder report, b0 averaged from source indices `0,16,39`, five prediction NIfTIs, and `dps_pred.mat`; patient inference used `E:\projects\qti-mlp\preproc\P1\xps_sub_min_pp.mat` as the reference protocol.
- Next steps or risks: Test-subject and patient outputs use the new `s0` normalization and are not directly compatible with legacy z-score-input checkpoints.

## 2026-05-20 12:35 +02:00 - Create minimal MLP patient QC report

- Goal: Repeat the HTML documentation for the newly fitted IR-QTI patient maps from the minimal CV18 S0 ensemble, comparing against QTI+ pipe 8 fit maps.
- Changes made: Added `qti_mlp_minimal/report_patient_qc.py`, which resolves exact `MD_pred.nii.gz`, `FA_pred.nii.gz`, `uFA_pred.nii.gz`, `C_c_pred.nii.gz`, and `C_MD_pred.nii.gz` maps from the minimal ensemble outputs, compares them to `dtd_covariance_*` QTI+ pipe 8 maps, applies the corresponding PP masks, and renders grayscale scalar panels plus zero-centered diverging difference maps.
- Files changed: `qti_mlp_minimal/report_patient_qc.py` lines 1-213; `project_log.md` lines 186-192.
- What was checked: Report rendered to `E:\projects\ir-qti\results\qti-mlp\reports\minimal_cv18_s0_vs_qtiplus_pipe8_patients_20260520\index.html`; the asset folder contains 20 PNG panels for four subjects and five invariants; display windows are MD `0..3.5`, FA/uFA/C_c `0..1`, and C_MD `0..0.4`.
- Next steps or risks: The report is hard-coded to the four current run-01 IR-QTI patient cases; add CLI arguments if we need to reuse it across more cohorts.

## 2026-05-20 12:56 +02:00 - Add sub-147 minimal MLP fit and QC display

- Goal: Fit the new IR-QTI `sub-147_ses-20260418` run-01 case with the minimal CV18 S0 ensemble and regenerate the patient QC report.
- Changes made: Ran masked inference with `qti_mlp_minimal.infer` using the run-01 PP NIfTI, run-01 PP XPS, P1 reference XPS, run-01 PP mask, and all 18 minimal CV18 checkpoints; updated `qti_mlp_minimal/report_patient_qc.py` to include sub-147 and display that multislice case at z-index `8`.
- Files changed: `qti_mlp_minimal/report_patient_qc.py` lines 24-222; `project_log.md` lines 194-200.
- What was checked: Sub-147 output contains five prediction NIfTIs and `dps_pred.mat`; reorder report has 54 rows and averaged b0 from source indices `0,16,39`; regenerated report at `E:\projects\ir-qti\results\qti-mlp\reports\minimal_cv18_s0_vs_qtiplus_pipe8_patients_20260520\index.html` now has 25 PNG panels and includes the note that sub-147 uses z-index `8`.
- Next steps or risks: Only run-01 was fitted, matching the previous patient convention; run-02 remains available but was not processed in this entry.

## 2026-05-20 15:30 +02:00 - Launch full-protocol GPU CV retraining

- Goal: Retrain corrected minimal QTI MLP CV runs using full-protocol QTI+ pipe 8 targets and preferred `b0` input-normalization naming.
- Changes made: Installed CUDA-enabled PyTorch `2.11.0+cu128` in `.venv`; updated the minimal input-normalization spelling so `b0` is preferred and `s0` remains accepted as a compatibility alias; added two full-ground-truth configs for PP and MC/non-PP inputs; added a PowerShell launcher that runs the two full 18-fold GPU trainings sequentially in the background.
- Files changed: `qti_mlp_minimal/data_utils.py` lines 38-46; `qti_mlp_minimal/infer.py` line 41; `qti_mlp_minimal/configs/qtipm_pipe8_full_gt_sub_min_pp_cv18_b0.json` lines 1-55; `qti_mlp_minimal/configs/qtipm_pipe8_full_gt_sub_min_mc_cv18_b0.json` lines 1-55; `qti_mlp_minimal/launch_full_gt_cv_training.ps1` lines 1-25; `qti_mlp_minimal/README.md` lines 5-33; `project_log.md` lines 202-208.
- What was checked: `.venv` now reports CUDA available with `NVIDIA RTX A6000`; `compileall` passed; all 18 subject paths validate for both configs; P1 `b0` normalization gives channel-0 min/max `1.0/1.0`; one-fold one-epoch GPU smoke tests completed for both configs; background launcher started as PowerShell PID `38364`, with Python training PID `44988`, and A6000 utilization was nonzero after launch.
- Next steps or risks: The full trainings are running asynchronously; logs are written under `E:\projects\qti-mlp\results\qti_mlp_minimal\QTI_MLP_16P_qtipm_pipe8_full_gt_sub_min_pp_b0_cv18` first, then the MC/non-PP run will start after the PP run finishes.

## 2026-05-20 16:06 +02:00 - Add first-run MLP-only performance evaluation

- Goal: Evaluate the already available first-run MLP predictions against their actual sub-min-PP QTI+ pipe 8 training target, without plotting a zero-error shortened-fit comparison.
- Changes made: Installed `cmasher` and `scikit-image`; added minimal evaluation helpers and a CLI inside `qti_mlp_minimal`; added an MLP-only eval config for `qtipm_pipe_8_sub_min_pp` GT versus `cv18_s0_test_subjects` predictions; added README usage.
- Files changed: `qti_mlp_minimal/eval_utils.py` lines 1-233; `qti_mlp_minimal/eval_run.py` lines 1-36; `qti_mlp_minimal/configs/eval_first_run_sub_min_pp_mlp_only.json` lines 1-17; `qti_mlp_minimal/README.md` lines 35-45; `project_log.md` lines 210-216.
- What was checked: `compileall` passed; `cmasher` and `skimage` import; all 18 GT/MLP/mask paths validate; exact `MD_pred.nii.gz` and `C_MD_pred.nii.gz` resolution was checked; evaluation wrote `metrics_slices_long.csv` with 5,400 rows, `metrics_subject_means.csv` with 270 rows, `map_matrix_P2.pdf/png`, and `metric_boxplots.pdf/png` under `E:\projects\qti-mlp\results\qti_mlp_minimal\eval\first_run_sub_min_pp_mlp_only`; independent P1/MD nRMSE and pSNR matched the reported values.
- Next steps or risks: This evaluation is intentionally MLP-only because the shortened fit equals the target for the first run; add a separate full-protocol `fit_vs_mlp` config after corrected model inference is available.

## 2026-05-20 16:14 +02:00 - Restyle first-run evaluation figures

- Goal: Make the first-run evaluation figures closer to the old paper-style output, with annotated boxplot values and a dark, tightly tiled map matrix.
- Changes made: Updated `qti_mlp_minimal/eval_utils.py` so map matrices use a black background, white row/column labels, narrower panels, and negative subplot spacing; metric boxplots now annotate mean values above each box.
- Files changed: `qti_mlp_minimal/eval_utils.py` lines 165-196 and 230-244; `project_log.md` lines 218-224.
- What was checked: `compileall` passed; regenerated `map_matrix_P2.pdf/png` and `metric_boxplots.pdf/png` under `E:\projects\qti-mlp\results\qti_mlp_minimal\eval\first_run_sub_min_pp_mlp_only`.
- Next steps or risks: The boxplot annotations currently report means; switch to medians if exact legacy median annotation is preferred.

## 2026-05-20 16:41 +02:00 - Tighten map matrix and improve boxplot labels

- Goal: Reduce remaining map-matrix gaps and make boxplot value annotations need less manual adjustment.
- Changes made: Increased negative subplot spacing for the map matrix; changed metric annotation placement to use a simple box/whisker heuristic, placing labels inside large boxes or above/below whiskers depending on available axis space.
- Files changed: `qti_mlp_minimal/eval_utils.py` lines 165-172 and 230-256; `project_log.md` lines 226-232.
- What was checked: `compileall` passed; regenerated `map_matrix_P2.pdf/png` and `metric_boxplots.pdf/png` under `E:\projects\qti-mlp\results\qti_mlp_minimal\eval\first_run_sub_min_pp_mlp_only`.
- Next steps or risks: Annotation placement is heuristic and may still need per-figure tweaks for publication panels with unusually compressed metric ranges.

## 2026-05-20 16:44 +02:00 - Adjust matrix spacing and annotation collision avoidance

- Goal: Keep map columns tighter while preventing vertical map overlap/cropping, and reduce annotation collisions with boxplot markers and outliers.
- Changes made: Set map matrix spacing to stronger horizontal overlap but restored positive vertical spacing; updated boxplot annotation placement to pad the y-axis, avoid the mean/median marker positions for large boxes, and place compact-distribution labels beyond the full observed value range including outliers.
- Files changed: `qti_mlp_minimal/eval_utils.py` lines 165-172 and 230-262; `project_log.md` lines 234-240.
- What was checked: `compileall` passed; regenerated `map_matrix_P2.pdf/png` and `metric_boxplots.pdf/png` under `E:\projects\qti-mlp\results\qti_mlp_minimal\eval\first_run_sub_min_pp_mlp_only`.
- Next steps or risks: The annotation logic now avoids obvious marker/outlier collisions, but dense publication figures may still need final manual review.

## 2026-05-20 16:46 +02:00 - Further tighten horizontal map spacing

- Goal: Make the map-matrix columns visibly tighter without changing the corrected vertical spacing.
- Changes made: Reduced per-column figure width and increased negative horizontal subplot spacing in `qti_mlp_minimal/eval_utils.py`.
- Files changed: `qti_mlp_minimal/eval_utils.py` lines 168 and 171; `project_log.md` lines 242-247.
- What was checked: `compileall` passed; regenerated `map_matrix_P2.pdf/png` under `E:\projects\qti-mlp\results\qti_mlp_minimal\eval\first_run_sub_min_pp_mlp_only`.
- Next steps or risks: If this is still not tight enough, the next step is manual axes placement rather than relying on Matplotlib subplot spacing.

## 2026-05-20 16:49 +02:00 - Reverse map matrix overlap order

- Goal: Keep tight horizontal map spacing while preventing right-side panels from visually cutting off neighboring brains.
- Changes made: Slightly relaxed horizontal spacing and set per-column axes z-order so leftward panels draw above rightward panels.
- Files changed: `qti_mlp_minimal/eval_utils.py` lines 171 and 193-196; `project_log.md` lines 249-254.
- What was checked: `compileall` passed; regenerated `map_matrix_P2.pdf/png` under `E:\projects\qti-mlp\results\qti_mlp_minimal\eval\first_run_sub_min_pp_mlp_only`.
- Next steps or risks: If the reversed overlap cuts the opposite side in another subject, use manual axes placement with transparent margins around the map data.

## 2026-05-20 16:51 +02:00 - Final horizontal map spacing nudge

- Goal: Make the current map matrix a little narrower while preserving the corrected overlap order.
- Changes made: Adjusted horizontal subplot spacing in `qti_mlp_minimal/eval_utils.py` from `-0.50` to `-0.56`.
- Files changed: `qti_mlp_minimal/eval_utils.py` line 171; `project_log.md` lines 256-261.
- What was checked: `compileall` passed; regenerated `map_matrix_P2.pdf/png` under `E:\projects\qti-mlp\results\qti_mlp_minimal\eval\first_run_sub_min_pp_mlp_only`.
- Next steps or risks: Keep this spacing as the current default for future generated map matrices unless another subject exposes a crop issue.

## 2026-05-21 09:32 +02:00 - Run corrected full-GT inference and evaluations

- Goal: Run held-out inference for both corrected full-protocol ground-truth CV model sets and create full `GT`, `Fit`, `MLP`, `Fit - GT`, and `MLP - GT` performance evaluations.
- Changes made: Ran fold-matched inference for all 18 test subjects from `QTI_MLP_16P_qtipm_pipe8_full_gt_sub_min_pp_b0_cv18` into `E:\projects\qti-mlp\fit\qti_mlp_minimal\cv18_full_gt_sub_min_pp_b0_test_subjects`; ran fold-matched inference for all 18 test subjects from `QTI_MLP_16P_qtipm_pipe8_full_gt_sub_min_mc_b0_cv18` into `E:\projects\qti-mlp\fit\qti_mlp_minimal\cv18_full_gt_sub_min_mc_b0_test_subjects`; added PP and MC `fit_vs_mlp` evaluation configs and README commands; ran both evaluations.
- Files changed: `qti_mlp_minimal/configs/eval_full_gt_sub_min_pp_fit_vs_mlp.json` lines 1-18; `qti_mlp_minimal/configs/eval_full_gt_sub_min_mc_fit_vs_mlp.json` lines 1-18; `qti_mlp_minimal/README.md` lines 47-52; `project_log.md` lines 263-269.
- What was checked: Both corrected run folders contain 18 checkpoints; inference outputs contain 18 subject folders per run with five prediction NIfTIs and `dps_pred.mat`; both eval configs passed path validation; both evaluations wrote `metrics_slices_long.csv` with 10,800 rows, `metrics_subject_means.csv` with 540 rows, `map_matrix_P2.pdf/png`, and `metric_boxplots.pdf/png`. Mean metrics across subjects/invariants: PP Fit nRMSE `0.1829`, pSNR `27.0239`, SSIM `0.9734`; PP MLP nRMSE `0.1241`, pSNR `30.3495`, SSIM `0.9858`; MC Fit nRMSE `0.2002`, pSNR `26.0751`, SSIM `0.9680`; MC MLP nRMSE `0.1405`, pSNR `28.9349`, SSIM `0.9811`.
- Next steps or risks: These are held-out single-fold predictions, not ensemble averages; review generated P2 matrix plots before using them as final paper panels.

## 2026-05-21 10:45 +02:00 - Increase evaluation figure export resolution

- Goal: Export the minimal performance evaluation figures at publication-usable resolution and add SVG output.
- Changes made: Updated `qti_mlp_minimal/eval_utils.py` to upsample displayed map arrays by `8x`, save map matrices and metric boxplots at `600` dpi, and write `.svg` alongside `.pdf` and `.png`; added a small `.gitignore` for Python cache/venv files; regenerated the PP and MC full-GT evaluation figures.
- Files changed: `.gitignore` lines 1-4; `qti_mlp_minimal/eval_utils.py` lines 29-30, 73-76, 188-199, 210-217, and 290-297; `project_log.md` lines 271-277.
- What was checked: `compileall` passed; regenerated PP and MC `map_matrix_P2.pdf/png/svg` and `metric_boxplots.pdf/png/svg`; generated map PNGs are `2741 x 3245` pixels and SVG files exist in both full-GT evaluation output folders.
- Next steps or risks: SVG files still embed the upsampled raster map panels, but avoid the original `88 x 88` embedded image resolution.

## 2026-05-21 10:48 +02:00 - Run full-GT ensemble patient inference and QC

- Goal: Run ensemble-average inference on IR-QTI patient cases with the newly trained full-GT PP and MC minimal MLP ensembles and compare the predictions to the short-protocol QTI+ pipe-8 fits.
- Changes made: Added a reusable IR-QTI patient QC report generator; ran the PP ensemble on the five patient PP NIfTIs using PP XPS reordering; ran the MC ensemble on the five patient raw NIfTIs using MC XPS reordering; generated separate HTML reports for PP-trained and MC-trained ensembles.
- Files changed: `qti_mlp_minimal/report_ir_qti_patient_qc.py` lines 1-197; `project_log.md` lines 279-285.
- What was checked: `compileall` passed; each of the five cases has five prediction NIfTIs and `dps_pred.mat` for both `mlp_full_gt_pp_b0_ensemble_with_xps` and `mlp_full_gt_mc_b0_ensemble_with_xps`; both report asset folders contain 25 PNG panels; report entry points are `E:\projects\ir-qti\results\qti-mlp\reports\full_gt_pp_b0_ensemble_vs_qtiplus_pipe8_patients_20260521\index.html` and `E:\projects\ir-qti\results\qti-mlp\reports\full_gt_mc_b0_ensemble_vs_qtiplus_pipe8_patients_20260521\index.html`.
- Next steps or risks: The MC report uses the raw patient series as input but still compares to the available PP short-protocol QTI+ pipe-8 fit, because no matching raw QTI+ pipe-8 reference was available for all cases.

## 2026-05-21 11:04 +02:00 - Correct MC ensemble patient input to PP

- Goal: Repeat the MC full-GT ensemble patient inference using the same PP patient NIfTI inputs as the PP ensemble, matching the intended patient inference protocol.
- Changes made: Reran the MC full-GT ensemble on the five patient `_pp.nii.gz` inputs with `_pp_xps.mat`, PP masks, and MC training reference XPS; wrote outputs under a new `mlp_full_gt_mc_b0_ensemble_ppinput_with_xps` tag; regenerated the MC patient QC report against short-protocol QTI+ pipe-8 NIfTI maps.
- Files changed: `project_log.md` lines 287-293.
- What was checked: Each corrected MC-on-PP case has five prediction NIfTIs and `dps_pred.mat`; the corrected report asset folder contains 25 PNG panels; sub-147 reorder report shows b0 averaging from source indices `0,16,39`; report entry point is `E:\projects\ir-qti\results\qti-mlp\reports\full_gt_mc_b0_ensemble_ppinput_vs_qtiplus_pipe8_patients_20260521\index.html`.
- Next steps or risks: The earlier `mlp_full_gt_mc_b0_ensemble_with_xps` raw-input outputs remain on disk for traceability but should not be used for the intended PP-input patient comparison.

## 2026-05-21 11:27 +02:00 - Add explicit first-run MLP-only target comparisons

- Goal: Clarify and repeat the first-run MLP-only evaluation against both candidate QTI+ targets: full pipe-8 and sub-min-PP pipe-8.
- Changes made: Added separate MLP-only eval configs for `qtipm_pipe_8` and `qtipm_pipe_8_sub_min_pp` NIfTI map exports; ran both evaluations into new folders under `E:\projects\qti-mlp\results\qti_mlp_minimal\eval`.
- Files changed: `qti_mlp_minimal/configs/eval_first_run_full_pipe8_mlp_only.json` lines 1-17; `qti_mlp_minimal/configs/eval_first_run_sub_min_pp_mlp_only_rerun.json` lines 1-17; `project_log.md` lines 295-301.
- What was checked: `compileall` passed; both evals wrote `metrics_slices_long.csv` with 5,400 rows, `metrics_subject_means.csv` with 270 rows, and PDF/PNG/SVG map and boxplot figures. Mean MLP metrics were full pipe-8: nRMSE `0.1736`, pSNR `27.2717`, SSIM `0.9745`; sub-min-PP pipe-8: nRMSE `0.0658`, pSNR `37.6726`, SSIM `0.9962`.
- Next steps or risks: These evals read the NIfTI map exports under `0_nii_pdf_maps/dps1`, not the `.mat` files directly; the sub-min-PP result is the expected close-to-training-target comparison for the first model set.
