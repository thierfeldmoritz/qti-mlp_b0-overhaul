from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import scipy.io as sio


def load_xps(path):
    xps = sio.loadmat(path)["xps"]
    return {name: np.asarray(xps[name][0, 0]) for name in xps.dtype.names}


def _b_delta(value):
    value = float(value)
    if abs(value) < 1e-4:
        return 0.0
    if abs(value + 0.5) < 1e-4:
        return -0.5
    if abs(value - 1.0) < 1e-4:
        return 1.0
    return round(value, 6)


def _signature(xps, index):
    return (round(float(np.squeeze(xps["b"])[index]), -1), _b_delta(np.squeeze(xps["b_delta"])[index]))


def _num_text(value):
    return f"{float(value):.6f}".rstrip("0").rstrip(".")


def _field_row(field, index):
    if field.ndim == 1:
        return field[index]
    return field[index, ...]


def _set_field_row(field, index, value):
    if field.ndim == 1:
        field[index] = value
    else:
        field[index, ...] = value


def _is_volume_field(field, n_volumes):
    return field.shape[0] == n_volumes


def build_reordered_xps(source_xps, reference_xps, mapping):
    source_n = np.squeeze(source_xps["b"]).size
    reference_n = np.squeeze(reference_xps["b"]).size
    reordered = {}

    for name, reference_field in reference_xps.items():
        source_field = source_xps[name]
        if not _is_volume_field(reference_field, reference_n):
            reordered[name] = np.array(reference_field, copy=True)
            continue

        out = np.empty_like(reference_field)
        for item in mapping:
            ref_index = item["reference_index"]
            if item["b0_sources"]:
                _set_field_row(out, ref_index, _field_row(reference_field, ref_index))
            else:
                source_index = item["source_index"]
                if source_index >= source_n:
                    raise ValueError(f"Source index {source_index} exceeds source xps length {source_n}")
                _set_field_row(out, ref_index, _field_row(source_field, source_index))
        reordered[name] = out

    return reordered


def save_xps(path, xps):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sio.savemat(path, {"xps": xps})


def protocol_reorder_indices(source_xps, reference_xps):
    source_b = np.squeeze(source_xps["b"])
    reference_b = np.squeeze(reference_xps["b"])

    source_groups = {}
    for index in range(source_b.size):
        source_groups.setdefault(_signature(source_xps, index), []).append(index)

    used_counts = {}
    mapping = []
    b0_sources = np.flatnonzero(np.isclose(source_b, 0.0)).tolist()

    for ref_index in range(reference_b.size):
        signature = _signature(reference_xps, ref_index)
        if np.isclose(reference_b[ref_index], 0.0):
            mapping.append({"reference_index": ref_index, "source_index": None, "b0_sources": b0_sources})
            continue

        occurrence = used_counts.get(signature, 0)
        source_indices = source_groups.get(signature, [])
        if occurrence >= len(source_indices):
            raise ValueError(f"No source volume for reference index {ref_index}, signature {signature}")
        mapping.append({"reference_index": ref_index, "source_index": source_indices[occurrence], "b0_sources": []})
        used_counts[signature] = occurrence + 1

    return mapping


def reorder_nii_to_reference(source_nii, source_xps_path, reference_xps_path, output_nii,
                             output_xps=None, report_csv=None):
    source_nii = Path(source_nii)
    output_nii = Path(output_nii)
    source_xps = load_xps(source_xps_path)
    reference_xps = load_xps(reference_xps_path)
    mapping = protocol_reorder_indices(source_xps, reference_xps)

    img = nib.load(str(source_nii))
    data = img.get_fdata(dtype=np.float32)
    reordered = np.empty(data.shape[:3] + (len(mapping),), dtype=np.float32)

    rows = []
    for item in mapping:
        ref_index = item["reference_index"]
        if item["b0_sources"]:
            source_indices = item["b0_sources"]
            reordered[..., ref_index] = np.mean(data[..., source_indices], axis=-1)
            source_index_text = ",".join(str(index) for index in source_indices)
            source_b = ";".join(_num_text(np.squeeze(source_xps["b"])[index]) for index in source_indices)
            source_b_delta = ";".join(_num_text(_b_delta(np.squeeze(source_xps["b_delta"])[index])) for index in source_indices)
        else:
            source_index = item["source_index"]
            reordered[..., ref_index] = data[..., source_index]
            source_index_text = str(source_index)
            source_b = _num_text(np.squeeze(source_xps["b"])[source_index])
            source_b_delta = _num_text(_b_delta(np.squeeze(source_xps["b_delta"])[source_index]))

        rows.append({
            "reference_index": ref_index,
            "source_index": source_index_text,
            "source_b": source_b,
            "source_b_delta": source_b_delta,
            "reference_b": _num_text(np.squeeze(reference_xps["b"])[ref_index]),
            "reference_b_delta": _num_text(_b_delta(np.squeeze(reference_xps["b_delta"])[ref_index])),
        })

    output_nii.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(reordered, img.affine, img.header), str(output_nii))

    if output_xps is not None:
        save_xps(output_xps, build_reordered_xps(source_xps, reference_xps, mapping))

    if report_csv is not None:
        report_csv = Path(report_csv)
        report_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(report_csv, index=False)

    return output_nii, mapping
