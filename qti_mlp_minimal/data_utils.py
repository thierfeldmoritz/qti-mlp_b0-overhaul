from pathlib import Path

import nibabel as nib
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset


def subject_paths(config):
    root = Path(config["dataset"]["root"])
    paths = []
    for label in config["dataset"]["subjects"]:
        subject_root = root / label
        paths.append({
            "label": label,
            "nii": subject_root / config["dataset"]["nii_name"],
            "dps": subject_root / config["dataset"]["dps_name"],
            "mask": subject_root / config["dataset"]["mask_name"],
            "xps": subject_root / config["dataset"]["xps_name"],
        })
    return paths


def validate_subject_paths(paths):
    missing = []
    for item in paths:
        for key in ("nii", "dps", "mask", "xps"):
            if not item[key].exists():
                missing.append(str(item[key]))
    if missing:
        raise FileNotFoundError("Missing configured input files:\n" + "\n".join(missing))


def load_mask(path, shape, slice_ind=None):
    mask = np.squeeze(nib.load(str(path)).get_fdata()).astype(bool)
    if mask.ndim == 2:
        mask = mask[:, :, None]
    if mask.shape != shape:
        raise ValueError(f"Mask shape {mask.shape} does not match image shape {shape}: {path}")
    if slice_ind is not None:
        keep = np.zeros(mask.shape[2], dtype=bool)
        keep[slice_ind[0]:slice_ind[1] + 1] = True
        mask &= keep[None, None, :]
    return mask


def load_dps(path, invariants):
    dps = sio.loadmat(str(path))["dps"]
    return np.stack([np.asarray(dps[key][0, 0], dtype=np.float32) for key in invariants], axis=-1)


def normalize_signal(data, mask, mode):
    data = np.asarray(data, dtype=np.float32)
    data[data < 0] = 0.0
    if mode in ("b0", "s0"):
        b0 = data[..., 0]
        valid = mask & np.isfinite(b0) & (b0 > 0)
        out = np.zeros_like(data, dtype=np.float32)
        out[valid] = data[valid] / b0[valid, None]
        return out, valid
    if mode == "legacy_zscore":
        valid_values = data[mask]
        mean = np.nanmean(valid_values, dtype=np.float32)
        std = np.nanstd(valid_values, dtype=np.float32)
        out = (data - mean) / std
        return out.astype(np.float32), mask & np.isfinite(np.sum(out, axis=-1))
    raise ValueError(f"Unsupported input_norm: {mode}")


def load_subject(item, invariants, input_norm, slice_ind=None, target=True):
    img = nib.load(str(item["nii"]))
    data = img.get_fdata(dtype=np.float32)
    if data.ndim != 4:
        raise ValueError(f"Expected 4D NIfTI, got {data.shape}: {item['nii']}")
    mask = load_mask(item["mask"], data.shape[:3], slice_ind)
    x, valid = normalize_signal(data, mask, input_norm)
    if target:
        y = load_dps(item["dps"], invariants)
        if y.shape[:3] != data.shape[:3]:
            raise ValueError(f"Target shape {y.shape[:3]} does not match image shape {data.shape[:3]}: {item['dps']}")
        valid &= np.isfinite(np.sum(y, axis=-1))
        return x[valid], y[valid], valid
    return x, valid, img.affine


def build_xy(paths, invariants, input_norm, slice_ind):
    xs, ys, labels = [], [], []
    for item in paths:
        x, y, valid = load_subject(item, invariants, input_norm, slice_ind, target=True)
        xs.append(x)
        ys.append(y)
        labels.append({"label": item["label"], "voxels": int(valid.sum())})
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), labels


def zscore_fit(y):
    mean = np.mean(y, axis=0, dtype=np.float32)
    std = np.std(y, axis=0, dtype=np.float32)
    std[std == 0] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def zscore_apply(y, mean, std):
    return (y - mean[None, :]) / std[None, :]


class XYDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.as_tensor(x, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, index):
        return self.x[index], self.y[index]
