import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import scipy.io as sio
import torch

from .core import QTIMLP
from .data_utils import load_subject
from .protocol import reorder_nii_to_reference


def model_paths(args):
    paths = []
    if args.model:
        paths.extend(Path(path) for path in args.model)
    if args.model_dir:
        paths.extend(sorted(Path(args.model_dir).glob(args.model_glob)))
    paths = [path for path in paths if path.suffix == ".pt"]
    if not paths:
        raise ValueError("No model checkpoints were provided or found.")
    return paths


def predict_one(model_path, flat_x, n_invars, device):
    model = QTIMLP(flat_x.shape[-1], n_invars, layer_norm=False, final_sigmoid=False, bias=True)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    with torch.no_grad():
        pred = model(torch.as_tensor(flat_x, dtype=torch.float32, device=device)).cpu().numpy()

    zscore_path = Path(str(model_path) + "_zscore.csv")
    if zscore_path.exists():
        zs = pd.read_csv(zscore_path).values.astype(np.float32)
        pred = pred * zs[1][None, :] + zs[0][None, :]
    return pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nii", required=True)
    parser.add_argument("--xps", default=None)
    parser.add_argument("--ref-xps", default=None)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--model", nargs="*")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--model-glob", default="*.pt")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--input-norm", default="b0", choices=["b0", "s0", "legacy_zscore"])
    parser.add_argument("--invariants", nargs="+", default=["MD", "FA", "uFA", "C_c", "C_MD"])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    nii_path = Path(args.nii)
    pred_dir = out_dir
    if args.xps or args.ref_xps:
        if not (args.xps and args.ref_xps):
            raise ValueError("--xps and --ref-xps must be provided together")
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = nii_path.name.replace(".nii.gz", "").replace(".nii", "")
        reordered_nii = out_dir / f"{stem}_mlp_reforder.nii.gz"
        reordered_xps = out_dir / f"{stem}_mlp_reforder_xps.mat"
        report_csv = out_dir / f"{stem}_mlp_reforder_report.csv"
        reorder_nii_to_reference(args.nii, args.xps, args.ref_xps, reordered_nii, reordered_xps, report_csv)
        nii_path = reordered_nii
        pred_dir = out_dir / "prediction"

    item = {"label": "predict", "nii": nii_path, "mask": Path(args.mask), "dps": None, "xps": None}
    x, valid, affine = load_subject(item, args.invariants, args.input_norm, slice_ind=None, target=False)
    flat_x = x[valid]

    device = torch.device(args.device)
    paths = model_paths(args)
    predictions = [predict_one(path, flat_x, len(args.invariants), device) for path in paths]
    pred = np.mean(predictions, axis=0)

    pred_dir.mkdir(parents=True, exist_ok=True)
    dps = {}
    for index, key in enumerate(args.invariants):
        values = np.zeros(valid.shape, dtype=np.float32)
        values[valid] = pred[:, index].astype(np.float32)
        dps[key] = values
        nib.save(nib.Nifti1Image(values, affine), pred_dir / f"{key}_pred.nii.gz")
    sio.savemat(pred_dir / "dps_pred.mat", {"dps": dps})
    print(f"models: {len(paths)}")
    print(pred_dir)


if __name__ == "__main__":
    main()
