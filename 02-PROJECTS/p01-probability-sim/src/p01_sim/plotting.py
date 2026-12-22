"""Annotated Matplotlib visualisations generated strictly from simulation results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from p01_sim.gamblers_ruin import GamblersRuinResult
from p01_sim.simulations import (
    BirthdayResult,
    CoinDiceResult,
    MonteCarloPiResult,
    MontyHallResult,
)

_ANNOTATION_BOX = {
    "boxstyle": "round,pad=0.4",
    "facecolor": "white",
    "edgecolor": "#94a3b8",
    "alpha": 0.92,
}


def _ensure_parent(path: Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def plot_coin_dice(result: CoinDiceResult, output_path: Path) -> Path:
    """Plot Coin LLN convergence and 6-sided Die face uniformity."""
    out = _ensure_parent(output_path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    # Left panel: Coin convergence
    ax1.plot(
        result.coin_checkpoints,
        result.coin_running_heads,
        color="#2563eb",
        linewidth=1.6,
        label="Running Heads Proportion",
    )
    ax1.axhline(
        result.theoretical_heads,
        color="#dc2626",
        linestyle="--",
        linewidth=1.4,
        label=f"Theoretical ({result.theoretical_heads:.3f})",
    )
    ax1.set_xscale("log")
    ax1.set_ylim(max(0.0, result.theoretical_heads - 0.18), min(1.0, result.theoretical_heads + 0.18))
    ax1.set_title(f"Fair Coin Flip Convergence (N = {result.trials:,})")
    ax1.set_xlabel("Number of Flips (log scale)")
    ax1.set_ylabel("Cumulative Proportion of Heads")
    ax1.grid(True, alpha=0.3, linestyle=":")
    ax1.legend(loc="upper right", frameon=True)
    ax1.text(
        0.03,
        0.05,
        (
            f"Final Heads: {result.heads_prob:.5f}\n"
            f"Abs Error: {result.coin_abs_error:.5f}\n"
            f"Binomial p = {result.coin_pvalue:.3f}"
        ),
        transform=ax1.transAxes,
        fontsize=9,
        verticalalignment="bottom",
        bbox=_ANNOTATION_BOX,
    )

    # Right panel: Die distribution
    faces = np.arange(1, result.die_sides + 1)
    bars = ax2.bar(
        faces,
        result.die_probs,
        color="#0d9488",
        alpha=0.85,
        edgecolor="#0f766e",
        label="Experimental Frequency",
    )
    ax2.axhline(
        result.theoretical_die_prob,
        color="#dc2626",
        linestyle="--",
        linewidth=1.4,
        label=f"Theoretical 1/{result.die_sides} ({result.theoretical_die_prob:.4f})",
    )
    for bar, prob in zip(bars, result.die_probs, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            prob + 0.004,
            f"{prob:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax2.set_xticks(faces)
    ax2.set_ylim(0.0, max(float(np.max(result.die_probs)), result.theoretical_die_prob) * 1.45)
    ax2.set_title(f"Fair {result.die_sides}-Sided Die Distribution (N = {result.trials:,})")
    ax2.set_xlabel("Die Face")
    ax2.set_ylabel("Relative Frequency")
    ax2.grid(True, axis="y", alpha=0.3, linestyle=":")
    ax2.legend(loc="upper right", frameon=True)
    ax2.text(
        0.03,
        0.96,
        (
            f"Max Face Error: {result.die_max_abs_error:.5f}\n"
            f"Chi-Square: {result.die_chi2_stat:.2f} (p = {result.die_chi2_pvalue:.3f})"
        ),
        transform=ax2.transAxes,
        fontsize=9,
        verticalalignment="top",
        bbox=_ANNOTATION_BOX,
    )

    fig.suptitle("Law of Large Numbers: Coin Flip & Fair Die", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_birthday_problem(result: BirthdayResult, output_path: Path) -> Path:
    """Plot experimental vs theoretical Birthday Paradox probabilities for n=1..80."""
    out = _ensure_parent(output_path)
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=150)

    ax.plot(
        result.group_sizes,
        result.theoretical_probs,
        color="#dc2626",
        linewidth=2.0,
        label="Exact Theoretical Probability",
    )
    ax.plot(
        result.group_sizes,
        result.experimental_probs,
        color="#2563eb",
        linestyle="none",
        marker="o",
        markersize=3.8,
        alpha=0.85,
        label=f"Monte Carlo ({result.trials:,} trials/n)",
    )
    ax.axhline(0.5, color="#64748b", linestyle=":", linewidth=1.2)

    for target_n, offset_xy in ((23, (8, -22)), (50, (6, -24))):
        if result.min_n <= target_n <= result.max_n:
            idx = target_n - result.min_n
            exp_val = float(result.experimental_probs[idx])
            theo_val = float(result.theoretical_probs[idx])
            ax.scatter([target_n], [theo_val], color="#111827", zorder=5, s=35)
            ax.annotate(
                f"n={target_n}: Exp {exp_val:.3f} | Theo {theo_val:.3f}",
                xy=(target_n, theo_val),
                xytext=offset_xy,
                textcoords="offset points",
                fontsize=8.5,
                bbox=_ANNOTATION_BOX,
                arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.0},
            )

    ax.set_xlim(result.min_n - 1, result.max_n + 1)
    ax.set_ylim(-0.02, 1.05)
    ax.set_title(
        f"Birthday Paradox: Group Sizes {result.min_n} to {result.max_n} ({result.days} Days)"
    )
    ax.set_xlabel("Group Size (n)")
    ax.set_ylabel("Probability of >= 1 Shared Birthday")
    ax.grid(True, alpha=0.3, linestyle=":")
    ax.legend(loc="lower right", frameon=True)
    ax.text(
        0.03,
        0.96,
        (
            f"50% Threshold: Exp n={result.experimental_threshold_50}, "
            f"Theo n={result.theoretical_threshold_50}\n"
            f"Max Abs Error: {result.max_abs_error:.5f} | RMSE: {result.rmse:.5f}"
        ),
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="top",
        bbox=_ANNOTATION_BOX,
    )

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_monte_carlo_pi(result: MonteCarloPiResult, output_path: Path) -> Path:
    """Plot Monte Carlo unit-circle dartboard and convergence of pi estimate."""
    out = _ensure_parent(output_path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=150)

    # Left panel: Scatter inside vs outside unit circle
    inside_mask = result.scatter_inside
    outside_mask = ~inside_mask
    ax1.scatter(
        result.scatter_x[inside_mask],
        result.scatter_y[inside_mask],
        s=5,
        alpha=0.55,
        color="#2563eb",
        label="Inside Circle (x^2 + y^2 <= 1)",
    )
    ax1.scatter(
        result.scatter_x[outside_mask],
        result.scatter_y[outside_mask],
        s=5,
        alpha=0.55,
        color="#f97316",
        label="Outside Circle",
    )
    theta = np.linspace(0.0, 2.0 * np.pi, 360)
    ax1.plot(np.cos(theta), np.sin(theta), color="#111827", linewidth=1.4)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlim(-1.02, 1.02)
    ax1.set_ylim(-1.02, 1.02)
    ax1.set_title(f"Uniform Sampling on [-1, 1]^2 (First {result.scatter_x.size:,} pts)")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.legend(loc="upper right", fontsize=8, frameon=True, markerscale=2)

    # Right panel: Convergence of pi estimate with 95% asymptotic envelope
    p_circle = result.theoretical_pi / 4.0
    se_curve = 4.0 * np.sqrt(p_circle * (1.0 - p_circle) / result.checkpoints)
    ax2.fill_between(
        result.checkpoints,
        result.theoretical_pi - 1.96 * se_curve,
        result.theoretical_pi + 1.96 * se_curve,
        color="#fca5a5",
        alpha=0.35,
        label="Theoretical +/- 1.96 SE",
    )
    ax2.plot(
        result.checkpoints,
        result.running_pi,
        color="#2563eb",
        linewidth=1.5,
        label="Running Estimate 4 * (Inside / N)",
    )
    ax2.axhline(
        result.theoretical_pi,
        color="#dc2626",
        linestyle="--",
        linewidth=1.4,
        label=f"Exact pi ({result.theoretical_pi:.6f})",
    )
    ax2.set_xscale("log")
    ax2.set_ylim(2.7, 3.6)
    ax2.set_title(f"Convergence of Monte Carlo pi (N = {result.trials:,})")
    ax2.set_xlabel("Number of Samples (log scale)")
    ax2.set_ylabel("Estimated pi")
    ax2.grid(True, alpha=0.3, linestyle=":")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax2.text(
        0.03,
        0.05,
        (
            f"Final Estimate: {result.pi_estimate:.6f}\n"
            f"Abs Error: {result.abs_error:.6f} ({result.rel_error * 100:.3f}%)\n"
            f"Theoretical SE: {result.theoretical_se:.6f}"
        ),
        transform=ax2.transAxes,
        fontsize=9,
        verticalalignment="bottom",
        bbox=_ANNOTATION_BOX,
    )

    fig.suptitle("Monte Carlo Estimation of pi", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_monty_hall(result: MontyHallResult, output_path: Path) -> Path:
    """Plot Monty Hall stay vs switch win rates and cumulative convergence."""
    out = _ensure_parent(output_path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    # Left panel: Bar comparison
    strategies = ["Stay", "Switch"]
    x = np.arange(len(strategies))
    width = 0.34
    exp_vals = [result.stay_win_rate, result.switch_win_rate]
    theo_vals = [result.theoretical_stay, result.theoretical_switch]

    b1 = ax1.bar(x - width / 2, exp_vals, width, color="#2563eb", label="Experimental")
    b2 = ax1.bar(x + width / 2, theo_vals, width, color="#94a3b8", label="Theoretical")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.015,
            f"{h:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(strategies)
    ax1.set_ylim(0.0, 0.85)
    ax1.set_title(f"Monty Hall ({result.doors} Doors, N = {result.trials:,})")
    ax1.set_ylabel("Win Probability")
    ax1.grid(True, axis="y", alpha=0.3, linestyle=":")
    ax1.legend(loc="upper left", frameon=True)
    ax1.text(
        0.03,
        0.74,
        (
            f"Switch Advantage: +{result.switch_advantage * 100:.2f} pp\n"
            f"Stay Error: {result.stay_abs_error:.5f} | Switch Error: {result.switch_abs_error:.5f}"
        ),
        transform=ax1.transAxes,
        fontsize=8.8,
        verticalalignment="top",
        bbox=_ANNOTATION_BOX,
    )

    # Right panel: Cumulative convergence
    ax2.plot(
        result.checkpoints,
        result.running_switch,
        color="#16a34a",
        linewidth=1.6,
        label="Switch (Running)",
    )
    ax2.axhline(
        result.theoretical_switch,
        color="#15803d",
        linestyle="--",
        linewidth=1.2,
        label=f"Theoretical Switch ({result.theoretical_switch:.4f})",
    )
    ax2.plot(
        result.checkpoints,
        result.running_stay,
        color="#2563eb",
        linewidth=1.6,
        label="Stay (Running)",
    )
    ax2.axhline(
        result.theoretical_stay,
        color="#1d4ed8",
        linestyle="--",
        linewidth=1.2,
        label=f"Theoretical Stay ({result.theoretical_stay:.4f})",
    )
    ax2.set_xscale("log")
    ax2.set_ylim(0.15, 0.85)
    ax2.set_title("Cumulative Win-Rate Convergence")
    ax2.set_xlabel("Number of Games (log scale)")
    ax2.set_ylabel("Cumulative Win Rate")
    ax2.grid(True, alpha=0.3, linestyle=":")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle("Monty Hall Paradox: Stay vs. Switch", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_gamblers_ruin(result: GamblersRuinResult, output_path: Path) -> Path:
    """Plot sample Gambler's Ruin trajectories and absorption-time distribution."""
    out = _ensure_parent(output_path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    # Left panel: Sample bankroll paths
    for path in result.sample_paths:
        ended_in_target = path[-1] >= result.target_wealth
        color = "#16a34a" if ended_in_target else "#dc2626"
        ax1.plot(np.arange(path.size), path, color=color, alpha=0.65, linewidth=1.2)
    ax1.axhline(0, color="#991b1b", linestyle="--", linewidth=1.2, label="Ruin Barrier (0)")
    ax1.axhline(
        result.target_wealth,
        color="#166534",
        linestyle="--",
        linewidth=1.2,
        label=f"Target Barrier ({result.target_wealth})",
    )
    ax1.axhline(
        result.start_wealth,
        color="#64748b",
        linestyle=":",
        linewidth=1.1,
        label=f"Start ({result.start_wealth})",
    )
    ax1.set_title(f"Sample Bankroll Trajectories ({len(result.sample_paths)} paths)")
    ax1.set_xlabel("Bet Step")
    ax1.set_ylabel("Wealth")
    ax1.grid(True, alpha=0.3, linestyle=":")
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Right panel: Steps to absorption histogram
    ax2.hist(
        result.steps_to_absorption,
        bins=40,
        color="#6366f1",
        alpha=0.8,
        edgecolor="#4338ca",
    )
    ax2.axvline(
        result.mean_steps,
        color="#2563eb",
        linewidth=1.8,
        label=f"Exp Mean ({result.mean_steps:.1f})",
    )
    ax2.axvline(
        result.theoretical_expected_steps,
        color="#dc2626",
        linestyle="--",
        linewidth=1.8,
        label=f"Theo Mean ({result.theoretical_expected_steps:.1f})",
    )
    ax2.set_title(f"Steps to Absorption (N = {result.trials:,}, p = {result.p_win:.2f})")
    ax2.set_xlabel("Steps")
    ax2.set_ylabel("Frequency")
    ax2.grid(True, axis="y", alpha=0.3, linestyle=":")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax2.text(
        0.97,
        0.65,
        (
            f"Ruin Prob: Exp {result.experimental_ruin_prob:.4f} | "
            f"Theo {result.theoretical_ruin_prob:.4f}\n"
            f"Abs Error: {result.ruin_abs_error:.5f}\n"
            f"Truncated: {result.truncated_count}"
        ),
        transform=ax2.transAxes,
        fontsize=8.8,
        horizontalalignment="right",
        verticalalignment="top",
        bbox=_ANNOTATION_BOX,
    )

    fig.suptitle(
        f"Gambler's Ruin (Start={result.start_wealth}, Target={result.target_wealth}, p={result.p_win:.2f})",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
