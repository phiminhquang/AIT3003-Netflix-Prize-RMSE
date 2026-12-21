"""Publication-quality Vietnamese/English plots for RMSE comparison, learning curves,
residual correlation heatmap, ablation study, and error diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 200
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.labelsize"] = 10


def plot_learning_curves(histories: dict[str, list[dict[str, float]]], fig_dir: Path) -> None:
    """Generate Training Loss (RMSE) per epoch & Validation RMSE per epoch charts."""
    setup_style()
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Training RMSE per epoch
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, hist in histories.items():
        epochs = [h["epoch"] for h in hist if not np.isnan(h.get("train_rmse", float("nan")))]
        tr = [h["train_rmse"] for h in hist if not np.isnan(h.get("train_rmse", float("nan")))]
        if epochs:
            ax.plot(epochs, tr, marker="o", markersize=3.5, linewidth=1.8, label=name)
    ax.set_title("Training RMSE theo Epoch (Netflix Prize 99.07M Train Ratings)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training RMSE")
    ax.legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "training_loss_per_epoch.png")
    plt.close(fig)

    # 2. Validation RMSE per epoch
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, hist in histories.items():
        epochs = [h["epoch"] for h in hist if "val_rmse" in h and not np.isnan(h["val_rmse"])]
        vr = [h["val_rmse"] for h in hist if "val_rmse" in h and not np.isnan(h["val_rmse"])]
        if epochs:
            ax.plot(epochs, vr, marker="o", markersize=3.5, linewidth=1.8, label=name)
    ax.axhline(0.8567, color="crimson", linestyle="--", linewidth=1.3, label="Mốc lịch sử 0.8567 (khác tập chấm)")
    ax.set_title("Validation RMSE theo Epoch (Official Probe-Val Split)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation RMSE")
    ax.legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "validation_rmse_per_epoch.png")
    plt.close(fig)


def plot_model_comparison(summary_df: pd.DataFrame, fig_dir: Path) -> None:
    """Horizontal bar chart comparing Validation & Test RMSE across all models."""
    setup_style()
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = summary_df.sort_values("val_rmse", ascending=False).copy()
    fig, ax = plt.subplots(figsize=(10, max(5, 0.45 * len(df))))
    y_pos = np.arange(len(df))
    bar_h = 0.38

    ax.barh(y_pos + bar_h / 2, df["val_rmse"], height=bar_h, label="Probe-Val RMSE", color="#3b82f6", alpha=0.9)
    if "test_rmse" in df.columns and df["test_rmse"].notna().any():
        ax.barh(y_pos - bar_h / 2, df["test_rmse"], height=bar_h, label="Probe-Test RMSE (Held-Out)", color="#10b981", alpha=0.9)

    ax.axvline(0.8567, color="crimson", linestyle="--", linewidth=1.3, label="BellKor 2009 (0.8567, khác tập chấm)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["model"])
    ax.set_xlabel("RMSE (thấp hơn là tốt hơn)")
    ax.set_title("So sánh RMSE giữa các mô hình trên Netflix Prize (Official Probe Split)")
    x_min = max(0.80, float(df["val_rmse"].min()) - 0.03)
    x_max = float(df["val_rmse"].max()) + 0.03
    ax.set_xlim(x_min, x_max)

    for i, (_, row) in enumerate(df.iterrows()):
        val_txt = f"{row['val_rmse']:.4f}"
        ax.text(row["val_rmse"] + 0.002, i + bar_h / 2, val_txt, va="center", fontsize=8)
        if pd.notna(row.get("test_rmse")):
            ax.text(row["test_rmse"] + 0.002, i - bar_h / 2, f"{row['test_rmse']:.4f}", va="center", fontsize=8)

    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "model_rmse_comparison.png")
    plt.close(fig)


def plot_error_correlation_heatmap(names: list[str], corr: np.ndarray, fig_dir: Path) -> None:
    """Heatmap showing error correlation among ensemble candidate models."""
    setup_style()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(
        corr,
        xticklabels=names,
        yticklabels=names,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0.70,
        vmax=1.0,
        ax=ax,
    )
    ax.set_title("Ma trận tương quan sai số (Residual Correlation) giữa các mô hình")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(fig_dir / "error_correlation_heatmap.png")
    plt.close(fig)


def plot_ablation_study(ablation_rows: list[dict], fig_dir: Path) -> None:
    """Step-by-step waterfall/bar chart of progressive RMSE reductions."""
    setup_style()
    stages = [r["stage"] for r in ablation_rows]
    rmses = [r["test_rmse"] for r in ablation_rows]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = sns.color_palette("viridis", len(stages))
    bars = ax.bar(range(len(stages)), rmses, color=colors, width=0.6)
    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels(stages, rotation=22, ha="right")
    ax.set_ylabel("Probe-Test RMSE")
    ax.set_title("Ablation Study: Đóng góp giảm RMSE của từng thành phần kỹ thuật")
    ax.set_ylim(min(rmses) - 0.03, max(rmses) + 0.03)

    for i, (b, val) in enumerate(zip(bars, rmses)):
        delta = "" if i == 0 else f"\n({val - rmses[i-1]:+.4f})"
        ax.text(b.get_x() + b.get_width() / 2, val + 0.003, f"{val:.4f}{delta}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "ablation_study.png")
    plt.close(fig)


def plot_error_analysis(error_report: dict, fig_dir: Path) -> None:
    """Plot RMSE breakdown by user activity, movie popularity, and true rating value."""
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for ax, key, title in [
        (axes[0], "by_user_activity", "RMSE theo tần suất User (số rating train)"),
        (axes[1], "by_movie_popularity", "RMSE theo độ phổ biến Phim"),
        (axes[2], "by_true_rating", "RMSE theo mức Rating thực tế (1-5 sao)"),
    ]:
        rows = error_report[key]
        labels = [str(r["bucket"]) for r in rows]
        vals = [r["rmse"] for r in rows]
        ax.bar(labels, vals, color="#2563eb", alpha=0.85)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Test RMSE")
        ax.tick_params(axis="x", rotation=25)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "error_analysis_breakdown.png")
    plt.close(fig)
