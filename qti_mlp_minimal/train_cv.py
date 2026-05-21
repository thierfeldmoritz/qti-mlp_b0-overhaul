import argparse
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader

from .core import QTIMLP
from .data_utils import (
    XYDataset,
    build_xy,
    subject_paths,
    validate_subject_paths,
    zscore_apply,
    zscore_fit,
)


def load_config(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def split_indices(n_subjects, fold, test_size, val_size, roll_by):
    current = np.roll(np.arange(n_subjects), shift=-fold * roll_by)
    test = current[:test_size].tolist()
    val = current[test_size:test_size + val_size].tolist()
    train = current[test_size + val_size:].tolist()
    return train, val, test


def epoch_loop(loader, model, loss_fn, optimizer, device):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_n = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        if training:
            optimizer.zero_grad()
        pred = model(x)
        loss = loss_fn(pred, y)
        if training:
            loss.backward()
            optimizer.step()
        n = x.shape[0]
        total_loss += float(loss.detach().cpu()) * n
        total_n += n
    return total_loss / max(total_n, 1)


def write_loss(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "lr"])
        writer.writeheader()
        writer.writerows(rows)


def run_fold(config, fold, paths, out_root, epochs_override=None):
    dataset_cfg = config["dataset"]
    cv_cfg = config["cross_validation"]
    train_i, val_i, test_i = split_indices(
        len(paths), fold, cv_cfg["test_size"], cv_cfg["val_size"], cv_cfg["roll_by"]
    )

    train_paths = [paths[i] for i in train_i]
    val_paths = [paths[i] for i in val_i]
    test_paths = [paths[i] for i in test_i]
    invariants = dataset_cfg["invariants"]
    slice_ind = dataset_cfg.get("slice_ind")
    input_norm = config["preprocessing"]["input_norm"]

    x_train, y_train, train_counts = build_xy(train_paths, invariants, input_norm, slice_ind)
    x_val, y_val, val_counts = build_xy(val_paths, invariants, input_norm, slice_ind)

    if config["preprocessing"]["label_zscore"]:
        y_mean, y_std = zscore_fit(y_train)
        y_train = zscore_apply(y_train, y_mean, y_std)
        y_val = zscore_apply(y_val, y_mean, y_std)
    else:
        y_mean = np.zeros(len(invariants), dtype=np.float32)
        y_std = np.ones(len(invariants), dtype=np.float32)

    training_cfg = config["training"]
    epochs = int(epochs_override or training_cfg["epochs"])
    device = torch.device(training_cfg["device"])
    batch_size = int(training_cfg["batch_size"])

    train_loader = DataLoader(XYDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(XYDataset(x_val, y_val), batch_size=batch_size, shuffle=False)

    model_cfg = config["model"]
    model = QTIMLP(
        x_train.shape[-1],
        len(invariants),
        layer_norm=model_cfg["layer_norm"],
        final_sigmoid=model_cfg["final_sigmoid"],
        bias=model_cfg["bias"],
    ).to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(training_cfg["learning_rate"]))
    sched_cfg = training_cfg["scheduler"]
    scheduler = lr_scheduler.ExponentialLR(optimizer, gamma=float(sched_cfg["gamma"]))

    rows = []
    for epoch in range(epochs):
        train_loss = epoch_loop(train_loader, model, loss_fn, optimizer, device)
        with torch.no_grad():
            val_loss = epoch_loop(val_loader, model, loss_fn, None, device)
        if sched_cfg["type"] == "ExponentialLR" and sched_cfg["start_epoch"] <= epoch <= sched_cfg["end_epoch"]:
            scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        rows.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss, "lr": lr})
        print(f"fold {fold + 1:02d} epoch {epoch + 1:03d}/{epochs}: train={train_loss:.6g} val={val_loss:.6g} lr={lr:.3g}")

    labels = [p["label"] for p in paths]
    fold_name = f"fold-{fold + 1:02d}_ts_{''.join(labels[i] for i in test_i)}_vs_{''.join(labels[i] for i in val_i)}"
    model_dir = out_root / "models"
    log_dir = out_root / "logs"
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{config['run_name']}_{fold_name}.pt"
    torch.save(model.state_dict(), model_path)
    pd.DataFrame(np.stack([y_mean, y_std], axis=0), index=["mean", "std"], columns=invariants).to_csv(
        str(model_path) + "_zscore.csv", index=False
    )

    metadata = {
        "fold": fold + 1,
        "train_indices": train_i,
        "val_indices": val_i,
        "test_indices": test_i,
        "train_subjects": [labels[i] for i in train_i],
        "val_subjects": [labels[i] for i in val_i],
        "test_subjects": [labels[i] for i in test_i],
        "train_voxels": train_counts,
        "val_voxels": val_counts,
        "test_paths": [{k: str(v) for k, v in item.items()} for item in test_paths],
        "model_path": str(model_path),
    }
    (log_dir / f"{fold_name}_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_loss(log_dir / f"{fold_name}_loss.csv", rows)
    return model_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--run-name-suffix", default="")
    args = parser.parse_args()

    config = load_config(args.config)
    if config["preprocessing"].get("legacy_input_zscore") and config["preprocessing"]["input_norm"] != "legacy_zscore":
        raise ValueError("legacy_input_zscore=true requires input_norm='legacy_zscore'")
    if config["preprocessing"]["input_norm"] == "legacy_zscore" and not config["preprocessing"].get("legacy_input_zscore"):
        raise ValueError("legacy_zscore input normalization must be explicitly acknowledged with legacy_input_zscore=true")

    if args.run_name_suffix:
        config["run_name"] += args.run_name_suffix
    paths = subject_paths(config)
    validate_subject_paths(paths)

    folds = int(args.folds or config["cross_validation"]["folds"])
    out_root = Path(args.output_root or config["output"]["root"]) / config["run_name"]
    out_root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.config, out_root / "resolved_config.json")
    (out_root / "resolved_config_runtime.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print(f"output: {out_root}")
    for fold in range(folds):
        run_fold(config, fold, paths, out_root, args.epochs)


if __name__ == "__main__":
    main()
