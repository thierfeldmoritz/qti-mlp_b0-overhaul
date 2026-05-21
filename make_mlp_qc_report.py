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
    mlp_dir: Path
    ref_dir: Path
    ref_label: str
    mask: Path


CASES = [
    Case(
        "sub-115_ses-20260331",
        Path(r"E:\projects\ir-qti\results\qti-mlp\sub-115_ses-20260331\run-01\mlp_2025_ISMRM_pp_masked_with_xps\prediction"),
        Path(r"E:\projects\ir-qti\fits\sub-115_ses-20260331\run-01\input-pp\method-qtiplus\qtiplus-pipe-8"),
        "QTI+ pipe 8",
        Path(r"E:\projects\ir-qti\preproc\sub-115_ses-20260331\run-01\sub-115_ses-20260331_run-01_pp_mask.nii.gz"),
    ),
    Case(
        "sub-119_ses-20260415",
        Path(r"E:\projects\ir-qti\results\qti-mlp\sub-119_ses-20260415\run-01\mlp_2025_ISMRM_pp_masked_with_xps\prediction"),
        Path(r"E:\projects\ir-qti\fits\sub-119_ses-20260415\run-01\input-pp\method-qtiplus\qtiplus-pipe-8"),
        "QTI+ pipe 8",
        Path(r"E:\projects\ir-qti\preproc\sub-119_ses-20260415\run-01\sub-119_ses-20260415_run-01_pp_mask.nii.gz"),
    ),
    Case(
        "sub-124_ses-20260323",
        Path(r"E:\projects\ir-qti\results\qti-mlp\sub-124_ses-20260323\run-01\mlp_2025_ISMRM_pp_masked_with_xps\prediction"),
        Path(r"E:\projects\ir-qti\fits\sub-124_ses-20260323\run-01\input-pp\method-qtiplus\qtiplus-pipe-8"),
        "QTI+ pipe 8",
        Path(r"E:\projects\ir-qti\preproc\sub-124_ses-20260323\run-01\sub-124_ses-20260323_run-01_pp_mask.nii.gz"),
    ),
    Case(
        "sub-124_ses-20260427",
        Path(r"E:\projects\ir-qti\results\qti-mlp\sub-124_ses-20260427\run-01\mlp_2025_ISMRM_pp_masked_with_xps\prediction"),
        Path(r"E:\projects\ir-qti\fits\sub-124_ses-20260427\run-01\input-pp\method-qtiplus\qtiplus-pipe-8"),
        "QTI+ pipe 8",
        Path(r"E:\projects\ir-qti\preproc\sub-124_ses-20260427\run-01\sub-124_ses-20260427_run-01_pp_mask.nii.gz"),
    ),
    Case(
        "sub-142_ses-20260415",
        Path(r"E:\projects\qti-ml\results\qti-mlp\sub-142_ses-20260415\run-01\mlp_2025_ISMRM_pp_masked_with_xps\prediction"),
        Path(r"E:\projects\qti-ml\fits\sub-142_ses-20260415\run-01\input-pp\method-wlls\wlls"),
        "WLLS",
        Path(r"E:\projects\qti-ml\preproc\sub-142_ses-20260415\run-01\sub-142_ses-20260415_run-01_pp_mask.nii.gz"),
    ),
]


def load_nii(path: Path) -> np.ndarray:
    return np.squeeze(nib.load(str(path)).get_fdata()).astype(float)


def mlp_map(case: Case, invariant: str) -> Path:
    suffix = f"_{invariant}_pred.nii.gz"
    matches = sorted(path for path in case.mlp_dir.glob("*_pred.nii.gz") if path.name.endswith(suffix))
    if invariant == "MD":
        matches = [path for path in matches if not path.name.endswith("_C_MD_pred.nii.gz")]
    if not matches:
        raise FileNotFoundError(f"No MLP map for {case.label} {invariant}")
    return matches[0]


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


def finite_mask(mlp: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return (mask > 0) & np.isfinite(mlp) & np.isfinite(ref)


def png_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def render_panel(case: Case, invariant: str, asset_dir: Path) -> tuple[Path, dict[str, float]]:
    mlp = load_nii(mlp_map(case, invariant))
    ref = load_nii(ref_map(case, invariant))
    mask = load_nii(case.mask).astype(bool)
    z = display_slice(mask)

    if mlp.shape != ref.shape:
        raise ValueError(f"{case.label} {invariant} shape mismatch: {mlp.shape} vs {ref.shape}")
    if mlp.shape != mask.shape:
        raise ValueError(f"{case.label} {invariant} mask mismatch: {mlp.shape} vs {mask.shape}")

    ok = finite_mask(mlp, ref, mask)
    diff = mlp - ref
    values = diff[ok]
    lim = float(np.nanpercentile(np.abs(values), 98)) if values.size else 1.0
    lim = max(lim, 1e-6)
    vmin, vmax = DISPLAY_LIMITS[invariant]

    panel = [take_slice(mlp, z), take_slice(ref, z), take_slice(diff, z)]
    mask_sl = take_slice(mask, z)
    panel = [np.where(mask_sl, p, np.nan) for p in panel]

    fig, axes = plt.subplots(1, 3, figsize=(8.7, 2.8), dpi=140, constrained_layout=True)
    titles = ["MLP", case.ref_label, "MLP - reference"]
    cmaps = ["gray", "gray", "coolwarm"]
    limits = [(vmin, vmax), (vmin, vmax), (-lim, lim)]
    for ax, arr, title, cmap, (lo, hi) in zip(axes, panel, titles, cmaps, limits):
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
        "mlp_mean": float(np.nanmean(mlp[ok])),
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
    .meta{color:#555;margin-bottom:18px}.case{background:white;border:1px solid #ddd;padding:14px;margin:18px 0}
    table{border-collapse:collapse;width:100%;font-size:13px} th,td{border-bottom:1px solid #ddd;padding:6px;text-align:right}
    th:first-child,td:first-child{text-align:left}.panel{width:100%;max-width:980px;border:1px solid #ddd;margin:8px 0 16px}
    .note{font-size:13px;color:#555}
    """
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        f"<title>QTI MLP QC report</title><style>{css}</style></head><body>",
        "<h1>QTI MLP QC report</h1>",
        f"<div class='meta'>Generated {generated}. MLP maps compared against QTI+ pipe 8 for IR-QTI cases and WLLS for sub-142. Scalar maps use grayscale windows 0..1, except C_MD 0..0.4.</div>",
    ]
    for case_label in dict.fromkeys(row["case"] for row in rows):
        case_rows = [row for row in rows if row["case"] == case_label]
        ref_label = case_rows[0]["ref_label"]
        parts += [
            f"<div class='case'><h2>{html.escape(case_label)} <span class='note'>reference: {html.escape(ref_label)}</span></h2>",
            "<table><tr><th>Invariant</th><th>voxels</th><th>MLP mean</th><th>reference mean</th><th>bias</th><th>MAE</th></tr>",
        ]
        for row in case_rows:
            stats = row["stats"]
            parts.append(
                "<tr>"
                f"<td>{html.escape(row['invariant'])}</td><td>{stats['n']}</td>"
                f"<td>{fmt(stats['mlp_mean'])}</td><td>{fmt(stats['ref_mean'])}</td>"
                f"<td>{fmt(stats['bias'])}</td><td>{fmt(stats['mae'])}</td></tr>"
            )
        parts.append("</table>")
        for row in case_rows:
            parts.append(f"<img class='panel' src='{png_data_uri(row['png'])}' alt='{html.escape(row['case'])} {html.escape(row['invariant'])}'>")
        parts.append("</div>")
    parts.append("</body></html>")
    out_html.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    out_dir = Path(r"E:\projects\ir-qti\results\qti-mlp\reports\mlp_vs_qtiplus_pipe8_20260512_grayscale")
    asset_dir = out_dir / "assets"
    asset_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in CASES:
        for invariant in INVARIANTS:
            png, stats = render_panel(case, invariant, asset_dir)
            rows.append({"case": case.label, "ref_label": case.ref_label, "invariant": invariant, "png": png, "stats": stats})
    build_html(rows, out_dir / "index.html")
    print(out_dir / "index.html")


if __name__ == "__main__":
    main()
