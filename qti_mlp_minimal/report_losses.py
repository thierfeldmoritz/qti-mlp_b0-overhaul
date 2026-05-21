import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def load_rows(run_root):
    rows = []
    curves = []
    for loss_path in sorted((run_root / "logs").glob("*_loss.csv")):
        meta_path = loss_path.with_name(loss_path.name.replace("_loss.csv", "_metadata.json"))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        df = pd.read_csv(loss_path)
        fold = int(meta["fold"])
        df["fold"] = fold
        curves.append(df)
        rows.append({
            "fold": fold,
            "test": "".join(meta["test_subjects"]),
            "validation": "".join(meta["val_subjects"]),
            "train_final": float(df["train_loss"].iloc[-1]),
            "val_final": float(df["val_loss"].iloc[-1]),
            "val_best": float(df["val_loss"].min()),
            "val_best_epoch": int(df.loc[df["val_loss"].idxmin(), "epoch"]),
        })
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def write_plot(curves, out_png):
    fig, ax = plt.subplots(figsize=(8, 5), dpi=140)
    for fold, df in curves.groupby("fold"):
        ax.plot(df["epoch"], df["val_loss"], color="tab:blue", alpha=0.25, linewidth=1)
    mean_curve = curves.groupby("epoch")[["train_loss", "val_loss"]].mean().reset_index()
    ax.plot(mean_curve["epoch"], mean_curve["train_loss"], color="black", linewidth=2, label="mean train")
    ax.plot(mean_curve["epoch"], mean_curve["val_loss"], color="tab:blue", linewidth=2, label="mean validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE loss")
    ax.set_title("QTI MLP minimal CV losses")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_png, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    args = parser.parse_args()
    run_root = Path(args.run_root)
    summary, curves = load_rows(run_root)
    out_csv = run_root / "loss_summary.csv"
    out_png = run_root / "loss_curves.png"
    summary.to_csv(out_csv, index=False)
    write_plot(curves, out_png)
    print(summary.to_string(index=False))
    print()
    print(summary[["train_final", "val_final", "val_best"]].mean().to_string())
    print(out_csv)
    print(out_png)


if __name__ == "__main__":
    main()
