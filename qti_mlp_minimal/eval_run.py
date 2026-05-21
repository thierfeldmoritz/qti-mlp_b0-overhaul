import argparse
from pathlib import Path

from .eval_utils import (
    compute_metrics,
    load_config,
    plot_map_matrix,
    plot_metric_boxplots,
    validate_paths,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    out_dir = Path(config["output_root"])
    out_dir.mkdir(parents=True, exist_ok=True)

    validate_paths(config)
    long_df, summary = compute_metrics(config)
    long_df.to_csv(out_dir / "metrics_slices_long.csv", index=False)
    summary.to_csv(out_dir / "metrics_subject_means.csv", index=False)

    if not args.no_plots:
        plot_map_matrix(config, out_dir)
        plot_metric_boxplots(summary, config, out_dir)

    print(out_dir)


if __name__ == "__main__":
    main()
