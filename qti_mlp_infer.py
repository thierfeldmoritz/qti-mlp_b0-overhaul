import argparse
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import scipy.io as sio
import torch

from QTI_MLP import QTI_Dataset, QTI_MLP, rev_zscore
from qti_mlp_protocol import reorder_nii_to_reference


INVAR_KEYS = ["MD", "FA", "uFA", "C_c", "C_MD"]


def _model_paths(model_root, model_glob):
    paths = sorted(Path(model_root).glob(model_glob))
    return [path for path in paths if path.suffix.lower() != ".csv"]


def _prepare_dataset(nii_path, mask_path):
    ds_pred = QTI_Dataset([str(nii_path)], scalar_invars_path=None,
                          mask_path=None,
                          slice_ind=None, invar_keys=INVAR_KEYS, zscore_output=True)
    if mask_path is not None:
        ds_pred.mask = _load_mask(mask_path)
    ds_pred.thresh_neg_vals()
    ds_pred.apply_masked_tensor()
    ds_pred.zscore_norm_input()
    output_shape = [ds_pred.X.size(i) for i in range(len(ds_pred.X.size()) - 1)]
    ds_pred.flatten_slice_dim()
    return ds_pred, output_shape


def _load_mask(mask_path):
    data = np.asarray(nib.load(mask_path).get_fdata(), dtype=bool)
    data = np.squeeze(data)
    if data.ndim == 2:
        data = data[:, :, None]
    if data.ndim != 3:
        raise ValueError(f"mask must be 2D or 3D after squeeze, got shape {data.shape}")
    return torch.permute(torch.from_numpy(data[None, ...]), (0, 3, 1, 2))


def _predict_one(model_path, ds_pred, output_shape, device):
    model = _load_model(model_path, ds_pred.X.size(-1), len(INVAR_KEYS), device)
    model.to(device)
    model.eval()

    with torch.no_grad():
        pred = model(ds_pred.X.to(device))

    zscore_path = Path(str(model_path) + "_zscore.csv")
    zs = torch.tensor(_read_zscore(zscore_path), dtype=torch.float32, device=device)
    pred = rev_zscore(pred, zs)
    pred = torch.nan_to_num(pred, nan=0.0)
    pred_shape = output_shape + [pred.size(-1)]
    return torch.permute(torch.reshape(pred, pred_shape), (0, 2, 3, 1, 4)).cpu().numpy()


def _load_model(model_path, n_scans, n_invars, device):
    state_dict = torch.load(model_path, map_location=device)
    model = QTI_MLP(n_scans, n_invars, layer_norm=False, final_sigmoid=False, bias=True)
    try:
        model.load_state_dict(state_dict)
        return model
    except RuntimeError:
        pass

    if set(state_dict) == {
        "layers.0.weight", "layers.0.bias",
        "layers.2.weight", "layers.2.bias",
        "layers.5.weight", "layers.5.bias",
        "layers.8.weight", "layers.8.bias",
        "layers.10.weight", "layers.10.bias",
    }:
        model = torch.nn.Sequential(
            torch.nn.Linear(n_scans, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.0),
            torch.nn.Linear(256, 128),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.0),
            torch.nn.Linear(128, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, n_invars),
        )
        model.load_state_dict({key.replace("layers.", ""): value for key, value in state_dict.items()})
        return model

    model.load_state_dict(state_dict)
    return model


def _read_zscore(zscore_path):
    try:
        values = pd.read_csv(zscore_path).values.astype(float)
    except ValueError:
        values = []
        for line in Path(zscore_path).read_text().splitlines()[1:]:
            numbers = re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", line)
            if numbers:
                values.append([float(number) for number in numbers])
        values = np.asarray(values, dtype=np.float32)
    if values.shape != (2, len(INVAR_KEYS)):
        raise ValueError(f"Invalid z-score shape {values.shape} in {zscore_path}")
    return values


def run_inference(args):
    out_dir = Path(args.out_dir)
    stem = Path(args.nii).name.replace(".nii.gz", "").replace(".nii", "")
    reordered_nii = out_dir / f"{stem}_mlp_reforder.nii.gz"
    reordered_xps = out_dir / f"{stem}_mlp_reforder_xps.mat"
    report_csv = out_dir / f"{stem}_mlp_reforder_report.csv"
    reorder_nii_to_reference(args.nii, args.xps, args.ref_xps, reordered_nii, reordered_xps, report_csv)

    ds_pred, output_shape = _prepare_dataset(reordered_nii, args.mask)
    model_paths = _model_paths(args.model_root, args.model_glob)
    if not model_paths:
        raise ValueError(f"No models found in {args.model_root} for glob {args.model_glob}")
    missing_zscores = [str(path) + "_zscore.csv" for path in model_paths
                       if not Path(str(path) + "_zscore.csv").exists()]
    if missing_zscores:
        raise ValueError(f"Missing z-score files: {missing_zscores}")

    device = torch.device(args.device)
    predictions = [_predict_one(path, ds_pred, output_shape, device) for path in model_paths]
    pred = np.mean(predictions, axis=0)

    pred_dir = out_dir / "prediction"
    pred_dir.mkdir(parents=True, exist_ok=True)
    dps = {}
    affine = ds_pred.nii_affines[0]
    for index, key in enumerate(INVAR_KEYS):
        values = pred[0, ..., index].astype(np.float32)
        dps[key] = values
        nib.save(nib.Nifti1Image(values, affine), str(pred_dir / f"{stem}_{args.ensemble_label}_{key}_pred.nii.gz"))
    sio.savemat(pred_dir / f"{stem}_{args.ensemble_label}_dps_pred.mat", {"dps": dps})

    return {
        "reordered_nii": str(reordered_nii),
        "reordered_xps": str(reordered_xps),
        "report_csv": str(report_csv),
        "prediction_dir": str(pred_dir),
        "models": len(model_paths),
        "model_glob": args.model_glob,
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nii", required=True)
    parser.add_argument("--xps", required=True)
    parser.add_argument("--ref-xps", required=True)
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--model-glob", default="QTI_MLP_17P_bm_ABSTRACT_sub_min_case_m_ens_f18_ts__vs_P*")
    parser.add_argument("--ensemble-label", default="17P_ensemble")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mask", default=None)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


if __name__ == "__main__":
    result = run_inference(parse_args())
    for key, value in result.items():
        print(f"{key}: {value}")
