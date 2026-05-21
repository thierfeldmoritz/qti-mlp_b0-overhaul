from __future__ import annotations

import argparse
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
CASES = [
    ("sub-115_ses-20260331", "run-01", None),
    ("sub-119_ses-20260415", "run-01", None),
    ("sub-124_ses-20260323", "run-01", None),
    ("sub-124_ses-20260427", "run-01", None),
    ("sub-147_ses-20260418", "run-01", 8),
]


@dataclass(frozen=True)
class Case:
    label: str
    run: str
    pred_dir: Path
    ref_dir: Path
    mask: Path
    display_z: int | None = None


def load_nii(path: Path) -> np.ndarray:
    return np.squeeze(nib.load(str(path)).get_fdata()).astype(float)


def display_slice(mask: np.ndarray, configured: int | None) -> int | None:
    if mask.ndim == 2:
        return None
    if configured is not None:
        return configured
    return int(np.argmax(np.sum(mask > 0, axis=(0, 1))))


def take_slice(data: np.ndarray, z: int | None) -> np.ndarray:
    if data.ndim == 2:
        return data
    return data[:, :, z]


def png_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def build_cases(pred_tag: str) -> list[Case]:
    cases = []
    for label, run, display_z in CASES:
        cases.append(Case(
            label=label,
            run=run,
            pred_dir=Path(r"E:\projects\ir-qti\results\qti-mlp") / label / run / pred_tag / "prediction",
            ref_dir=Path(r"E:\projects\ir-qti\fits") / label / run / "input-pp" / "method-qtiplus" / "qtiplus-pipe-8",
            mask=Path(r"E:\projects\ir-qti\preproc") / label / run / f"{label}_{run}_pp_mask.nii.gz",
            display_z=display_z,
        ))
    return cases


def render_panel(case: Case, invariant: str, asset_dir: Path, title_prefix: str) -> tuple[Path, dict[str, float]]:
    pred = load_nii(case.pred_dir / f"{invariant}_pred.nii.gz")
    ref = load_nii(case.ref_dir / f"dtd_covariance_{invariant}.nii.gz")
    mask = load_nii(case.mask).astype(bool)
    if pred.shape != ref.shape or pred.shape != mask.shape:
        raise ValueError(f"{case.label} {invariant} shape mismatch: pred={pred.shape}, ref={ref.shape}, mask={mask.shape}")

    ok = mask & np.isfinite(pred) & np.isfinite(ref)
    diff = pred - ref
    diff_values = diff[ok]
    diff_lim = float(np.nanpercentile(np.abs(diff_values), 98)) if diff_values.size else 1.0
    diff_lim = max(diff_lim, 1e-6)
    z = display_slice(mask, case.display_z)
    vmin, vmax = DISPLAY_LIMITS[invariant]

    mask_sl = take_slice(mask, z)
    panels = [
        np.where(mask_sl, take_slice(ref, z), np.nan),
        np.where(mask_sl, take_slice(pred, z), np.nan),
        np.where(mask_sl, take_slice(diff, z), np.nan),
    ]
    titles = ["Short-protocol QTI+", title_prefix, f"{title_prefix} - QTI+"]
    cmaps = ["gray", "gray", "coolwarm"]
    limits = [(vmin, vmax), (vmin, vmax), (-diff_lim, diff_lim)]

    fig, axes = plt.subplots(1, 3, figsize=(8.7, 2.8), dpi=220, constrained_layout=True)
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
        "mlp_mean": float(np.nanmean(pred[ok])),
        "fit_mean": float(np.nanmean(ref[ok])),
        "bias": float(np.nanmean(diff[ok])),
        "mae": float(np.nanmean(np.abs(diff[ok]))),
    }
    return out, stats


def fmt(value: float) -> str:
    return f"{value:.4g}"


def build_html(rows: list[dict], out_html: Path, title: str) -> None:
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    css = """
    body{font-family:Arial,sans-serif;margin:24px;background:#f7f7f5;color:#222}
    h1{font-size:24px;margin-bottom:4px} h2{font-size:18px;margin-top:30px}
    .meta{color:#555;margin-bottom:18px;line-height:1.35}
    .case{background:white;border:1px solid #ddd;padding:14px;margin:18px 0}
    table{border-collapse:collapse;width:100%;font-size:13px}
    th,td{border-bottom:1px solid #ddd;padding:6px;text-align:right}
    th:first-child,td:first-child{text-align:left}
    .panel{width:100%;max-width:1100px;border:1px solid #ddd;margin:8px 0 16px}
    .note{font-size:13px;color:#555}
    """
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        f"<title>{html.escape(title)}</title><style>{css}</style></head><body>",
        f"<h1>{html.escape(title)}</h1>",
        (
            f"<div class='meta'>Generated {generated}. Ensemble-average MLP predictions are compared "
            "against the short-protocol QTI+ pipe-8 fit. Scalar panels are grayscale: MD 0..3.5, "
            "FA/uFA/C_c 0..1, C_MD 0..0.4. Difference panels use a zero-centered diverging scale. "
            "The multislice sub-147 case is displayed at z-index 8.</div>"
        ),
    ]
    for case_label in dict.fromkeys(row["case"] for row in rows):
        case_rows = [row for row in rows if row["case"] == case_label]
        parts += [
            f"<div class='case'><h2>{html.escape(case_label)} <span class='note'>reference: short-protocol QTI+ pipe 8</span></h2>",
            "<table><tr><th>Invariant</th><th>voxels</th><th>MLP mean</th><th>fit mean</th><th>bias</th><th>MAE</th></tr>",
        ]
        for row in case_rows:
            stats = row["stats"]
            parts.append(
                "<tr>"
                f"<td>{html.escape(row['invariant'])}</td><td>{stats['n']}</td>"
                f"<td>{fmt(stats['mlp_mean'])}</td><td>{fmt(stats['fit_mean'])}</td>"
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-tag", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--panel-title", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    asset_dir = out_dir / "assets"
    asset_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in build_cases(args.pred_tag):
        for invariant in INVARIANTS:
            png, stats = render_panel(case, invariant, asset_dir, args.panel_title)
            rows.append({"case": case.label, "invariant": invariant, "png": png, "stats": stats})
    build_html(rows, out_dir / "index.html", args.title)
    print(out_dir / "index.html")


if __name__ == "__main__":
    main()
