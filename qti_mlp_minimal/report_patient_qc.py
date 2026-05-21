from __future__ import annotations

import base64
import html
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


INVARIANTS = ["MD", "FA", "uFA", "C_c", "C_MD"]
DISPLAY_LIMITS = {
    "MD": (0.0, 3.5),
    "FA": (0.0, 1.0),
    "uFA": (0.0, 1.0),
    "C_c": (0.0, 1.0),
    "C_MD": (0.0, 0.4),
}


@dataclass(frozen=True)
class Case:
    label: str
    pred_dir: Path
    ref_dir: Path
    mask: Path
    display_z: int | None = None


CASES = [
    Case(
        "sub-115_ses-20260331",
        Path(r"E:\projects\ir-qti\results\qti-mlp\sub-115_ses-20260331\run-01\mlp_minimal_cv18_s0_ensemble_with_xps\prediction"),
        Path(r"E:\projects\ir-qti\fits\sub-115_ses-20260331\run-01\input-pp\method-qtiplus\qtiplus-pipe-8"),
        Path(r"E:\projects\ir-qti\preproc\sub-115_ses-20260331\run-01\sub-115_ses-20260331_run-01_pp_mask.nii.gz"),
    ),
    Case(
        "sub-119_ses-20260415",
        Path(r"E:\projects\ir-qti\results\qti-mlp\sub-119_ses-20260415\run-01\mlp_minimal_cv18_s0_ensemble_with_xps\prediction"),
        Path(r"E:\projects\ir-qti\fits\sub-119_ses-20260415\run-01\input-pp\method-qtiplus\qtiplus-pipe-8"),
        Path(r"E:\projects\ir-qti\preproc\sub-119_ses-20260415\run-01\sub-119_ses-20260415_run-01_pp_mask.nii.gz"),
    ),
    Case(
        "sub-124_ses-20260323",
        Path(r"E:\projects\ir-qti\results\qti-mlp\sub-124_ses-20260323\run-01\mlp_minimal_cv18_s0_ensemble_with_xps\prediction"),
        Path(r"E:\projects\ir-qti\fits\sub-124_ses-20260323\run-01\input-pp\method-qtiplus\qtiplus-pipe-8"),
        Path(r"E:\projects\ir-qti\preproc\sub-124_ses-20260323\run-01\sub-124_ses-20260323_run-01_pp_mask.nii.gz"),
    ),
    Case(
        "sub-124_ses-20260427",
        Path(r"E:\projects\ir-qti\results\qti-mlp\sub-124_ses-20260427\run-01\mlp_minimal_cv18_s0_ensemble_with_xps\prediction"),
        Path(r"E:\projects\ir-qti\fits\sub-124_ses-20260427\run-01\input-pp\method-qtiplus\qtiplus-pipe-8"),
        Path(r"E:\projects\ir-qti\preproc\sub-124_ses-20260427\run-01\sub-124_ses-20260427_run-01_pp_mask.nii.gz"),
    ),
    Case(
        "sub-147_ses-20260418",
        Path(r"E:\projects\ir-qti\results\qti-mlp\sub-147_ses-20260418\run-01\mlp_minimal_cv18_s0_ensemble_with_xps\prediction"),
        Path(r"E:\projects\ir-qti\fits\sub-147_ses-20260418\run-01\input-pp\method-qtiplus\qtiplus-pipe-8"),
        Path(r"E:\projects\ir-qti\preproc\sub-147_ses-20260418\run-01\sub-147_ses-20260418_run-01_pp_mask.nii.gz"),
        8,
    ),
]


def load_nii(path: Path) -> np.ndarray:
    return np.squeeze(nib.load(str(path)).get_fdata()).astype(float)


def pred_map(case: Case, invariant: str) -> Path:
    path = case.pred_dir / f"{invariant}_pred.nii.gz"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def ref_map(case: Case, invariant: str) -> Path:
    path = case.ref_dir / f"dtd_covariance_{invariant}.nii.gz"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def display_slice(mask: np.ndarray) -> int | None:
    if mask.ndim == 2:
        return None
    counts = np.sum(mask > 0, axis=(0, 1))
    return int(np.argmax(counts))


def take_slice(data: np.ndarray, z: int | None) -> np.ndarray:
    if data.ndim == 2:
        return data
    if data.ndim != 3:
        raise ValueError(f"Expected 2D or 3D map, got {data.shape}")
    return data[:, :, z]


def png_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def render_panel(case: Case, invariant: str, asset_dir: Path) -> tuple[Path, dict[str, float]]:
    pred = load_nii(pred_map(case, invariant))
    ref = load_nii(ref_map(case, invariant))
    mask = load_nii(case.mask).astype(bool)

    if pred.shape != ref.shape:
        raise ValueError(f"{case.label} {invariant} shape mismatch: {pred.shape} vs {ref.shape}")
    if pred.shape != mask.shape:
        raise ValueError(f"{case.label} {invariant} mask mismatch: {pred.shape} vs {mask.shape}")

    ok = (mask > 0) & np.isfinite(pred) & np.isfinite(ref)
    diff = pred - ref
    values = diff[ok]
    diff_lim = float(np.nanpercentile(np.abs(values), 98)) if values.size else 1.0
    diff_lim = max(diff_lim, 1e-6)
    vmin, vmax = DISPLAY_LIMITS[invariant]
    z = case.display_z if case.display_z is not None and mask.ndim == 3 else display_slice(mask)

    mask_sl = take_slice(mask, z)
    panels = [
        np.where(mask_sl, take_slice(pred, z), np.nan),
        np.where(mask_sl, take_slice(ref, z), np.nan),
        np.where(mask_sl, take_slice(diff, z), np.nan),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(8.7, 2.8), dpi=140, constrained_layout=True)
    titles = ["MLP minimal ensemble", "QTI+ pipe 8", "MLP - QTI+"]
    cmaps = ["gray", "gray", "coolwarm"]
    limits = [(vmin, vmax), (vmin, vmax), (-diff_lim, diff_lim)]
    for ax, arr, title, cmap, (lo, hi) in zip(axes, panels, titles, cmaps, limits):
        im = ax.imshow(np.rot90(arr), cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle(f"{case.label} / {invariant}" + (f" / slice {z}" if z is not None else ""), fontsize=10)

    out = asset_dir / f"{case.label}_{invariant}.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)

    stats = {
        "n": int(np.count_nonzero(ok)),
        "pred_mean": float(np.nanmean(pred[ok])),
        "ref_mean": float(np.nanmean(ref[ok])),
        "bias": float(np.nanmean(diff[ok])),
        "mae": float(np.nanmean(np.abs(diff[ok]))),
    }
    return out, stats


def fmt(value: float) -> str:
    return f"{value:.4g}"


def build_html(rows: list[dict], out_html: Path) -> None:
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    css = """
    body{font-family:Arial,sans-serif;margin:24px;background:#f7f7f5;color:#222}
    h1{font-size:24px;margin-bottom:4px} h2{font-size:18px;margin-top:30px}
    .meta{color:#555;margin-bottom:18px;line-height:1.35}
    .case{background:white;border:1px solid #ddd;padding:14px;margin:18px 0}
    table{border-collapse:collapse;width:100%;font-size:13px}
    th,td{border-bottom:1px solid #ddd;padding:6px;text-align:right}
    th:first-child,td:first-child{text-align:left}
    .panel{width:100%;max-width:980px;border:1px solid #ddd;margin:8px 0 16px}
    .note{font-size:13px;color:#555}
    """
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        f"<title>Minimal QTI MLP patient QC</title><style>{css}</style></head><body>",
        "<h1>Minimal QTI MLP patient QC</h1>",
        (
            f"<div class='meta'>Generated {generated}. Minimal CV18 S0 ensemble predictions "
            "compared against QTI+ pipe 8 fits on preprocessed run-01 data. "
            "Scalar panels are grayscale: MD 0..3.5, FA/uFA/C_c 0..1, C_MD 0..0.4. "
            "Difference panels use a zero-centered diverging scale. "
            "The multislice sub-147 case is displayed at z-index 8.</div>"
        ),
    ]
    for case_label in dict.fromkeys(row["case"] for row in rows):
        case_rows = [row for row in rows if row["case"] == case_label]
        parts += [
            f"<div class='case'><h2>{html.escape(case_label)} <span class='note'>reference: QTI+ pipe 8</span></h2>",
            "<table><tr><th>Invariant</th><th>voxels</th><th>MLP mean</th><th>reference mean</th><th>bias</th><th>MAE</th></tr>",
        ]
        for row in case_rows:
            stats = row["stats"]
            parts.append(
                "<tr>"
                f"<td>{html.escape(row['invariant'])}</td><td>{stats['n']}</td>"
                f"<td>{fmt(stats['pred_mean'])}</td><td>{fmt(stats['ref_mean'])}</td>"
                f"<td>{fmt(stats['bias'])}</td><td>{fmt(stats['mae'])}</td></tr>"
            )
        parts.append("</table>")
        for row in case_rows:
            alt = f"{row['case']} {row['invariant']}"
            parts.append(f"<img class='panel' src='{png_data_uri(row['png'])}' alt='{html.escape(alt)}'>")
        parts.append("</div>")
    parts.append("</body></html>")
    out_html.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    out_dir = Path(r"E:\projects\ir-qti\results\qti-mlp\reports\minimal_cv18_s0_vs_qtiplus_pipe8_patients_20260520")
    asset_dir = out_dir / "assets"
    asset_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in CASES:
        for invariant in INVARIANTS:
            png, stats = render_panel(case, invariant, asset_dir)
            rows.append({"case": case.label, "invariant": invariant, "png": png, "stats": stats})
    build_html(rows, out_dir / "index.html")
    print(out_dir / "index.html")


if __name__ == "__main__":
    main()
