"""Evaluation metrics and curves for uplift models.

Implements:
- Cumulative Uplift Curve (group-size corrected)
- Qini Curve & Area Under Qini Curve (Qini score / AUUC)
- Decile-level incremental analysis table
- Theoretical optimal and random baseline benchmarks
- Visualization routines for causal evaluation
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional, Union, Any


def compute_uplift_curve(
    y_true: Union[np.ndarray, pd.Series],
    treatment: Union[np.ndarray, pd.Series],
    uplift_scores: Union[np.ndarray, pd.Series],
    n_bins: int = 100,
) -> pd.DataFrame:
    """Compute cumulative uplift curve with group-size correction.

    Args:
        y_true: Binary outcome array (0/1).
        treatment: Binary treatment array (1 for treated, 0 for control).
        uplift_scores: Continuous predicted uplift scores for ranking.
        n_bins: Number of evaluation cutoffs along the population fraction.

    Returns:
        DataFrame containing population fractions and cumulative metrics.
    """
    y = np.asarray(y_true, dtype=float).ravel()
    w = np.asarray(treatment, dtype=int).ravel()
    scores = np.asarray(uplift_scores, dtype=float).ravel()

    n = len(y)
    order = np.argsort(-scores)  # Sort descending by predicted uplift
    y_sorted = y[order]
    w_sorted = w[order]

    # Pre-allocate curve arrays
    fractions = np.linspace(0.0, 1.0, n_bins + 1)
    results = []

    for f in fractions:
        if f == 0.0:
            results.append({
                "fraction": 0.0,
                "n_population": 0,
                "n_treated": 0,
                "n_control": 0,
                "treated_rate": 0.0,
                "control_rate": 0.0,
                "incremental_gain": 0.0,
                "qini_gain": 0.0,
                "cumulative_lift": 0.0,
            })
            continue

        k = max(1, int(np.ceil(f * n)))
        y_sub = y_sorted[:k]
        w_sub = w_sorted[:k]

        n_t = np.sum(w_sub == 1)
        n_c = np.sum(w_sub == 0)

        y_t = np.sum(y_sub[w_sub == 1])
        y_c = np.sum(y_sub[w_sub == 0])

        r_t = (y_t / n_t) if n_t > 0 else 0.0
        r_c = (y_c / n_c) if n_c > 0 else 0.0

        # Group-size corrected cumulative uplift gain
        # Gain = (r_t - r_c) * k
        cum_lift = r_t - r_c
        inc_gain = cum_lift * k

        # Qini curve metric: y_t - y_c * (n_t / n_c)
        qini_gain = (y_t - y_c * (n_t / n_c)) if n_c > 0 else 0.0

        results.append({
            "fraction": f,
            "n_population": k,
            "n_treated": int(n_t),
            "n_control": int(n_c),
            "treated_rate": r_t,
            "control_rate": r_c,
            "incremental_gain": inc_gain,
            "qini_gain": qini_gain,
            "cumulative_lift": cum_lift,
        })

    return pd.DataFrame(results)


def compute_qini_score(
    y_true: Union[np.ndarray, pd.Series],
    treatment: Union[np.ndarray, pd.Series],
    uplift_scores: Union[np.ndarray, pd.Series],
    n_bins: int = 100,
) -> float:
    """Compute Qini coefficient (Area between Qini Curve and Random Baseline).

    Args:
        y_true: Binary outcome.
        treatment: Binary treatment indicator.
        uplift_scores: Predicted uplift score.
        n_bins: Number of points for numerical trapezoidal integration.

    Returns:
        Qini score (float). Positive indicates better than random targeting.
    """
    df_curve = compute_uplift_curve(y_true, treatment, uplift_scores, n_bins=n_bins)
    fractions = df_curve["fraction"].values
    qini_gains = df_curve["qini_gain"].values

    total_qini_endpoint = qini_gains[-1]
    random_line = fractions * total_qini_endpoint

    # Numerical trapezoidal integration of area difference
    # Support both NumPy 2.0+ (np.trapezoid) and older NumPy / SciPy
    try:
        trapezoid_func = getattr(np, "trapezoid", None)
        if trapezoid_func is None:
            from scipy.integrate import trapezoid as trapezoid_func
    except ImportError:
        trapezoid_func = np.trapz

    model_area = trapezoid_func(qini_gains, fractions)
    random_area = trapezoid_func(random_line, fractions)

    qini_coefficient = model_area - random_area
    return float(qini_coefficient)


def uplift_by_decile(
    y_true: Union[np.ndarray, pd.Series],
    treatment: Union[np.ndarray, pd.Series],
    scores: Union[np.ndarray, pd.Series],
    n_bins: int = 10,
) -> pd.DataFrame:
    """Breakdown population into score deciles and compute empirical treatment effect within each decile.

    Args:
        y_true: Target outcome (0/1).
        treatment: Treatment indicator (0/1).
        scores: Model score (predicted uplift or naive response probability).
        n_bins: Number of bins (default 10 for deciles).

    Returns:
        DataFrame with decile breakdown. Decile 1 represents top highest predicted scores.
    """
    df = pd.DataFrame({
        "y": np.asarray(y_true, dtype=float),
        "w": np.asarray(treatment, dtype=int),
        "score": np.asarray(scores, dtype=float),
    })

    # Rank descending: highest score = decile 1
    # Using pandas qcut with rank method to handle ties deterministically
    df["bin"] = pd.qcut(
        df["score"].rank(method="first", ascending=False),
        q=n_bins,
        labels=range(1, n_bins + 1),
    )

    summary = []
    for b in range(1, n_bins + 1):
        bin_df = df[df["bin"] == b]
        n_tot = len(bin_df)

        t_mask = (bin_df["w"] == 1)
        c_mask = (bin_df["w"] == 0)

        n_t = t_mask.sum()
        n_c = c_mask.sum()

        r_t = bin_df.loc[t_mask, "y"].mean() if n_t > 0 else 0.0
        r_c = bin_df.loc[c_mask, "y"].mean() if n_c > 0 else 0.0

        lift = r_t - r_c

        summary.append({
            "decile": b,
            "n_total": n_tot,
            "n_treated": int(n_t),
            "n_control": int(n_c),
            "mean_score": float(bin_df["score"].mean()),
            "treated_rate": float(r_t),
            "control_rate": float(r_c),
            "incremental_lift": float(lift),
            "incremental_conversions": float(lift * n_tot),
        })

    return pd.DataFrame(summary)


def plot_qini_curves(
    models_dict: Dict[str, np.ndarray],
    y_true: np.ndarray,
    treatment: np.ndarray,
    n_bins: int = 100,
    title: str = "Qini Curves Comparison",
    save_path: Optional[str] = None,
) -> Tuple[plt.Figure, Dict[str, float]]:
    """Plot Qini curves for multiple models alongside the random targeting baseline.

    Args:
        models_dict: Dictionary mapping model name to predicted uplift scores array.
        y_true: True outcome array.
        treatment: Treatment assignment array.
        n_bins: Number of evaluation bins.
        title: Plot title.
        save_path: Optional path to save image file.

    Returns:
        (matplotlib Figure, dict of computed Qini scores).
    """
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    qini_scores = {}

    random_drawn = False
    colors = ["#2563EB", "#059669", "#D97706", "#DC2626", "#7C3AED", "#DB2777"]

    for idx, (name, scores) in enumerate(models_dict.items()):
        df_curve = compute_uplift_curve(y_true, treatment, scores, n_bins=n_bins)
        score = compute_qini_score(y_true, treatment, scores, n_bins=n_bins)
        qini_scores[name] = score

        color = colors[idx % len(colors)]
        ax.plot(
            df_curve["fraction"],
            df_curve["qini_gain"],
            label=f"{name} (Qini: {score:.2f})",
            linewidth=2.2,
            color=color,
        )

        if not random_drawn:
            endpoint = df_curve["qini_gain"].iloc[-1]
            ax.plot(
                df_curve["fraction"],
                df_curve["fraction"] * endpoint,
                label=f"Random Baseline (Gain: {endpoint:.1f})",
                linestyle="--",
                color="#64748B",
                linewidth=1.8,
            )
            random_drawn = True

    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Targeted Population Fraction (Ranked Descending)", fontsize=11, labelpad=8)
    ax.set_ylabel("Cumulative Incremental Outcome (Qini Gain)", fontsize=11, labelpad=8)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="upper left", fontsize=10)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)

    return fig, qini_scores


def plot_uplift_by_decile(
    decile_df: pd.DataFrame,
    title: str = "Empirical Incremental Lift by Decile",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot bar chart of within-decile treatment effect and arm rates."""
    fig, ax1 = plt.subplots(figsize=(10, 5.5), dpi=150)

    x = np.arange(len(decile_df))
    width = 0.35

    ax1.bar(
        x - width / 2,
        decile_df["treated_rate"],
        width,
        label="Treated Rate",
        color="#3B82F6",
        alpha=0.85,
    )
    ax1.bar(
        x + width / 2,
        decile_df["control_rate"],
        width,
        label="Control Rate",
        color="#94A3B8",
        alpha=0.85,
    )

    ax1.set_ylabel("Visit / Response Rate", fontsize=11, labelpad=8)
    ax1.set_xlabel("Decile (1 = Highest Predicted Score, 10 = Lowest)", fontsize=11, labelpad=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(decile_df["decile"])

    # Secondary axis for incremental lift
    ax2 = ax1.twinx()
    ax2.plot(
        x,
        decile_df["incremental_lift"],
        color="#EF4444",
        marker="o",
        linewidth=2.2,
        label="Incremental Lift (Treated - Control)",
    )
    ax2.axhline(0, color="#475569", linestyle="--", alpha=0.5)
    ax2.set_ylabel("Incremental Lift ($Y_{T} - Y_{C}$)", color="#EF4444", fontsize=11, labelpad=8)
    ax2.tick_params(axis="y", labelcolor="#EF4444")

    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True)

    plt.title(title, fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)

    return fig
