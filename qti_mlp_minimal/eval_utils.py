from __future__ import annotations

import json
from pathlib import Path

import cmasher as cmr
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity


INVARIANTS = ["MD", "FA", "uFA", "C_c", "C_MD"]
DISPLAY_LIMITS = {
    "MD": (0.0, 3.5),
    "FA": (0.0, 1.0),
    "uFA": (0.0, 1.0),
    "C_c": (0.0, 1.0),
    "C_MD": (0.0, 0.4),
}
LABELS = {
    "MD": r"$\mathrm{MD}$",
    "FA": r"$\mathrm{FA}$",
    "uFA": r"$\mathrm{\mu FA}$",
    "C_c": r"$\mathrm{C_c}$",
    "C_MD": r"$\mathrm{C_{MD}}$",
}
MAP_UPSAMPLE = 8
FIGURE_DPI = 600


def load_config(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def path_from_template(template, subject, invariant):
    return Path(template.format(subject=subject, invariant=invariant))


def load_nii(path):
    return np.squeeze(nib.load(str(path)).get_fdata()).astype(np.float32)


def load_mask(path, shape, slice_range=None):
    mask = np.squeeze(nib.load(str(path)).get_fdata()).astype(bool)
    if mask.ndim == 2:
        mask = mask[:, :, None]
    if mask.shape != shape:
        raise ValueError(f"Mask shape {mask.shape} does not match map shape {shape}: {path}")
    if slice_range is not None:
        keep = np.zeros(mask.shape[2], dtype=bool)
        keep[slice_range[0]:slice_range[1] + 1] = True
        mask &= keep[None, None, :]
    return mask


def display_slice(mask, configured=None):
    if mask.ndim == 2:
        return None
    if configured is not None:
        return int(configured)
    return int(np.argmax(np.sum(mask > 0, axis=(0, 1))))


def orient(data):
    if data.ndim == 2:
        return np.flip(data.T, axis=0)
    return np.flip(np.transpose(data, (1, 0, 2)), axis=0)


def upscale_for_display(arr, factor=MAP_UPSAMPLE):
    if factor <= 1:
        return arr
    return np.repeat(np.repeat(arr, factor, axis=0), factor, axis=1)


def finite_metric_mask(gt, pred, mask):
    return mask & np.isfinite(gt) & np.isfinite(pred) & (gt != 0)


def slice_metrics(gt, pred, mask, invariant, win_size=5):
    rows = []
    lo, hi = DISPLAY_LIMITS[invariant]
    data_range = hi - lo
    for z in range(gt.shape[2]):
        ok = finite_metric_mask(gt[:, :, z], pred[:, :, z], mask[:, :, z])
        if not np.any(ok):
            continue
        diff = pred[:, :, z] - gt[:, :, z]
        se = diff[ok] ** 2
        mse = float(np.mean(se))
        mean_gt = float(np.mean(gt[:, :, z][ok]))
        max_gt = float(np.max(gt[:, :, z][ok]))
        nrmse = float(np.sqrt(mse) / mean_gt) if mean_gt != 0 else np.nan
        psnr = float(10.0 * np.log10(max_gt**2 / mse)) if mse > 0 and max_gt > 0 else np.nan

        gt_img = np.where(ok, gt[:, :, z], 0.0)
        pred_img = np.where(ok, pred[:, :, z], 0.0)
        ssim = float(structural_similarity(gt_img, pred_img, data_range=data_range, win_size=win_size))
        rows.extend([
            {"slice": z, "metric": "nRMSE", "value": nrmse},
            {"slice": z, "metric": "pSNR", "value": psnr},
            {"slice": z, "metric": "SSIM", "value": ssim},
        ])
    return rows


def validate_paths(config):
    missing = []
    for subject in config["subjects"]:
        mask = Path(config["paths"]["mask"].format(subject=subject))
        if not mask.exists():
            missing.append(str(mask))
        for invariant in config["invariants"]:
            gt = path_from_template(config["paths"]["gt"], subject, invariant)
            mlp = path_from_template(config["paths"]["mlp"], subject, invariant)
            if not gt.exists():
                missing.append(str(gt))
            if not mlp.exists():
                missing.append(str(mlp))
            if config["mode"] == "fit_vs_mlp":
                fit = path_from_template(config["paths"]["fit"], subject, invariant)
                if not fit.exists():
                    missing.append(str(fit))
    if missing:
        raise FileNotFoundError("Missing evaluation inputs:\n" + "\n".join(missing))


def compute_metrics(config):
    rows = []
    slice_range = config.get("slice_range")
    for subject in config["subjects"]:
        first_gt = load_nii(path_from_template(config["paths"]["gt"], subject, config["invariants"][0]))
        mask = load_mask(Path(config["paths"]["mask"].format(subject=subject)), first_gt.shape, slice_range)
        methods = [("MLP", config["paths"]["mlp"])]
        if config["mode"] == "fit_vs_mlp":
            methods.insert(0, ("Fit", config["paths"]["fit"]))
        for method, template in methods:
            for invariant in config["invariants"]:
                gt = load_nii(path_from_template(config["paths"]["gt"], subject, invariant))
                pred = load_nii(path_from_template(template, subject, invariant))
                if gt.shape != pred.shape:
                    raise ValueError(f"{subject} {invariant} shape mismatch: {gt.shape} vs {pred.shape}")
                for row in slice_metrics(gt, pred, mask, invariant, config.get("ssim_win_size", 5)):
                    row.update({"subject": subject, "method": method, "invariant": invariant})
                    rows.append(row)
    long_df = pd.DataFrame(rows)
    summary = (
        long_df.groupby(["subject", "method", "invariant", "metric"], as_index=False)["value"]
        .mean()
        .sort_values(["metric", "invariant", "method", "subject"])
    )
    return long_df, summary


def plot_map_matrix(config, out_dir):
    subject = config.get("map_subject") or config["subjects"][0]
    invariants = config["invariants"]
    first_gt = load_nii(path_from_template(config["paths"]["gt"], subject, invariants[0]))
    mask = load_mask(Path(config["paths"]["mask"].format(subject=subject)), first_gt.shape, config.get("slice_range"))
    z = display_slice(mask, config.get("map_slice"))

    rows = [("GT", config["paths"]["gt"]), ("MLP", config["paths"]["mlp"])]
    if config["mode"] == "fit_vs_mlp":
        rows.insert(1, ("Fit", config["paths"]["fit"]))
    diff_rows = [("MLP - GT", config["paths"]["mlp"])]
    if config["mode"] == "fit_vs_mlp":
        diff_rows.insert(0, ("Fit - GT", config["paths"]["fit"]))

    all_rows = rows + diff_rows
    fig, axes = plt.subplots(
        len(all_rows),
        len(invariants),
        figsize=(1.35 * len(invariants), 1.35 * len(all_rows)),
        dpi=180,
        facecolor="black",
        gridspec_kw={"wspace": -0.56, "hspace": 0.02},
    )
    if axes.ndim == 1:
        axes = axes[None, :]
    for col, invariant in enumerate(invariants):
        gt = load_nii(path_from_template(config["paths"]["gt"], subject, invariant))
        lo, hi = DISPLAY_LIMITS[invariant]
        for row_idx, (label, template) in enumerate(rows):
            data = load_nii(path_from_template(template, subject, invariant))
            arr = upscale_for_display(orient(data)[:, :, z])
            axes[row_idx, col].imshow(arr, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        for offset, (label, template) in enumerate(diff_rows, start=len(rows)):
            data = load_nii(path_from_template(template, subject, invariant))
            arr = upscale_for_display(orient(data - gt)[:, :, z])
            axes[offset, col].imshow(
                arr,
                cmap=cmr.iceburn,
                vmin=config["diff_window"][0],
                vmax=config["diff_window"][1],
                interpolation="nearest",
            )
        axes[0, col].set_title(LABELS.get(invariant, invariant), fontsize=10, color="white")
    for row_idx, (label, _) in enumerate(all_rows):
        axes[row_idx, 0].set_ylabel(label, rotation=90, fontsize=10, color="white")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("black")
    for col in range(len(invariants)):
        for row in range(len(all_rows)):
            axes[row, col].set_zorder(len(invariants) - col)
    out_pdf = out_dir / f"map_matrix_{subject}.pdf"
    out_png = out_dir / f"map_matrix_{subject}.png"
    out_svg = out_dir / f"map_matrix_{subject}.svg"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.01, facecolor="black", dpi=FIGURE_DPI)
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.01, facecolor="black", dpi=FIGURE_DPI)
    fig.savefig(out_svg, bbox_inches="tight", pad_inches=0.01, facecolor="black", dpi=FIGURE_DPI)
    plt.close(fig)
    return out_pdf, out_png, out_svg


def plot_metric_boxplots(summary, config, out_dir):
    metrics = ["nRMSE", "pSNR", "SSIM"]
    methods = ["MLP"] if config["mode"] == "mlp_only" else ["Fit", "MLP"]
    colors = {"Fit": "steelblue", "MLP": "mediumaquamarine"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=180, constrained_layout=True)
    for ax, metric in zip(axes, metrics):
        positions = []
        data = []
        facecolors = []
        tick_positions = []
        for i, invariant in enumerate(config["invariants"]):
            base = i * (len(methods) + 1)
            tick_positions.append(base + (len(methods) - 1) / 2)
            for j, method in enumerate(methods):
                vals = summary[
                    (summary["metric"] == metric)
                    & (summary["invariant"] == invariant)
                    & (summary["method"] == method)
                ]["value"].dropna().to_numpy()
                data.append(vals)
                positions.append(base + j)
                facecolors.append(colors[method])
        bp = ax.boxplot(data, positions=positions, patch_artist=True, showmeans=True, widths=0.7)
        for patch, color in zip(bp["boxes"], facecolors):
            patch.set(facecolor=color, edgecolor=color)
        for line in bp["medians"]:
            line.set(color="indianred")
        for line in bp["means"]:
            line.set(markerfacecolor="gold", markeredgecolor="gold")
        all_vals = np.concatenate([vals[np.isfinite(vals)] for vals in data if np.any(np.isfinite(vals))])
        ymin = float(np.min(all_vals))
        ymax = float(np.max(all_vals))
        pad = max((ymax - ymin) * 0.14, 1e-6)
        ax.set_ylim(ymin - pad, ymax + pad)
        ymin, ymax = ax.get_ylim()
        yspan = ymax - ymin
        for pos, vals in zip(positions, data):
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            value = float(np.mean(vals))
            median = float(np.median(vals))
            q1, q3 = np.percentile(vals, [25, 75])
            iqr = q3 - q1
            lower_all = float(np.min(vals))
            upper_all = float(np.max(vals))
            label = f"{value:.3f}" if metric != "pSNR" else f"{value:.1f}"
            if (q3 - q1) > 0.12 * yspan:
                candidates = [q1 + 0.25 * iqr, q3 - 0.25 * iqr, (q1 + q3) / 2]
                y = max(candidates, key=lambda c: min(abs(c - value), abs(c - median)))
                offset, va = 0, "center"
            elif (ymax - upper_all) >= (lower_all - ymin):
                y, offset, va = upper_all, 5, "bottom"
            else:
                y, offset, va = lower_all, -5, "top"
            ax.annotate(
                label,
                xy=(pos, y),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                va=va,
                fontsize=7,
                color="black",
            )
        ax.set_xticks(tick_positions, [LABELS.get(inv, inv) for inv in config["invariants"]])
        ax.set_ylabel(metric if metric != "pSNR" else "pSNR [dB]")
        ax.grid(axis="y", alpha=0.2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[m]) for m in methods]
    axes[0].legend(handles, methods, frameon=False, loc="best")
    out_pdf = out_dir / "metric_boxplots.pdf"
    out_png = out_dir / "metric_boxplots.png"
    out_svg = out_dir / "metric_boxplots.svg"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=FIGURE_DPI)
    fig.savefig(out_png, bbox_inches="tight", dpi=FIGURE_DPI)
    fig.savefig(out_svg, bbox_inches="tight", dpi=FIGURE_DPI)
    plt.close(fig)
    return out_pdf, out_png, out_svg
