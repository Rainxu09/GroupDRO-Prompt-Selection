#!/usr/bin/env python3
"""
Fit and visualize 0.5%-constrained joint Mixed GroupDRO weights.

Paper correspondence:
- "Mean-constrained mixture" (Eq. label: eq:constrained)
- "Linear program formulation" (Eq. label: eq:lp)
- Experimental Protocol: epsilon = 0.005
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

MPL_CACHE = Path(tempfile.gettempdir()) / "matplotlib-prompt-weight-cache"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import linprog


ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = ROOT.parent
# RHO corresponds to epsilon in Eqs. `eq:constrained` and `eq:lp`.
RHO = 0.005
# Numerical threshold used only to report positive-weight support;
# it is not part of the optimization problem.
SUPPORT_TOL = 1e-7
MODEL_ORDER = ["Qwen", "DeepSeek", "GLM5", "Gemma", "Llama"]

SETTINGS = {
    "MIRA": {
        "root": PACKAGE_ROOT / "MIRA" / "runs" / "joint_groupdro",
        "prompt_pool": PACKAGE_ROOT / "MIRA" / "prompt_pool_55_clean.jsonl",
        "prefixes": {
            "Qwen": "mira_qwen36plus_joint",
            "DeepSeek": "mira_deepseek_v4pro_joint",
            "GLM5": "mira_glm5_joint_rerun20260719",
            "Gemma": "mira_gemma4_31b_joint",
            "Llama": "mira_llama4scout_joint",
        },
    },
    "Consumer finance": {
        "root": PACKAGE_ROOT / "Consumer Finance" / "runs" / "joint_groupdro",
        "prompt_pool": PACKAGE_ROOT / "Consumer Finance" / "prompt_pool_finance_55.json",
        "prefixes": {
            "Qwen": "finance_qwen36plus_joint",
            "DeepSeek": "finance_deepseek_v4pro_joint",
            "GLM5": "finance_glm5_joint",
            "Gemma": "finance_gemma4_31b_joint",
            "Llama": "finance_llama4scout_joint",
        },
    },
}

FAMILY_LABELS = {
    0: "Full",
    1: "Equal\ninfo",
    2: "Plain\nlanguage",
    3: "Complete-\nness",
    4: "Action-\nability",
    5: "Risk\nboundary",
    6: "Concise",
    7: "No referral-\nonly",
    8: "Full -\nequal info",
    9: "Full -\nplain lang.",
    10: "Full -\nactionability",
}

FAMILY_SHORT = {
    0: "Full",
    1: "Equal information",
    2: "Plain language",
    3: "Completeness",
    4: "Actionability",
    5: "Risk boundary",
    6: "Concise",
    7: "No referral-only",
    8: "Full - equal info",
    9: "Full - plain language",
    10: "Full - actionability",
}

VARIANT_SHORT = {
    "original": "original",
    "technical_precise": "technical",
    "readable_neutral": "readable",
    "directive_strong": "directive",
    "contrastive_guardrail": "guardrail",
}

MODEL_STYLES = {
    "Qwen": ("#72C8C2", "o"),
    "DeepSeek": ("#EFA3B9", "s"),
    "GLM5": ("#A28DDF", "^"),
    "Gemma": ("#E4B064", "D"),
    "Llama": ("#7EA5C7", "P"),
}

FAMILY_PANEL_STYLES = {
    "Qwen": ("#9ED9D3", "o"),
    "DeepSeek": ("#F2B5C6", "s"),
    "GLM5": ("#B9AAE8", "^"),
    "Gemma": ("#EFC98D", "D"),
    "Llama": ("#A6C3DB", "P"),
}


def load_prompt_pool(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        rows = json.loads(path.read_text(encoding="utf-8"))
    if len(rows) != 55:
        raise ValueError(f"Expected 55 prompts in {path}, found {len(rows)}")
    return rows


def family_number(prompt_id: str) -> int:
    marker = "fin_theta_" if prompt_id.startswith("fin_theta_") else "theta_"
    return int(prompt_id.split(marker, 1)[1].split("_", 1)[0])


def variant_order(row: dict) -> int:
    variant = str(row.get("variant_id", "original"))
    if variant == "original":
        return 0
    if variant.startswith("v") and variant[1:2].isdigit():
        return int(variant[1])
    return 99


def ordered_pool(path: Path) -> list[dict]:
    rows = load_prompt_pool(path)
    return sorted(rows, key=lambda row: (family_number(row["prompt_id"]), variant_order(row), row["prompt_id"]))


def solve_constrained_mixed(dev: pd.DataFrame) -> tuple[np.ndarray, str, str]:
    """
    Solve the Constrained Mixed GroupDRO LP in Eq. `eq:lp`.

    The decision variables are the system-prompt weights w and the
    epigraph variable t. The constraints implement R_{m,g}(w) <= t,
    the mean-loss constraint, and w in Delta_N.
    """
    prompts = dev.index.astype(str).tolist()
    means = dev.mean(axis=1)
    worsts = dev.max(axis=1)
    average_prompt = min(prompts, key=lambda p: (means.loc[p], worsts.loc[p], p))
    pure_prompt = min(prompts, key=lambda p: (worsts.loc[p], means.loc[p], p))

    losses = dev.to_numpy(dtype=float)
    prompt_count, pair_count = losses.shape

    # Objective and metric-group constraints: minimize t subject to
    # R_{m,g}(w) <= t for every metric-group pair.
    objective = np.r_[np.zeros(prompt_count), 1.0]
    pair_constraints = np.c_[losses.T, -np.ones(pair_count)]
    # Mean-loss constraint:
    # L_bar(w) <= (1 + epsilon) L_bar_avg, where RHO is epsilon.
    mean_constraint = np.r_[losses.mean(axis=1), 0.0][None, :]

    result = linprog(
        objective,
        A_ub=np.r_[pair_constraints, mean_constraint],
        b_ub=np.r_[np.zeros(pair_count), means.loc[average_prompt] * (1.0 + RHO)],
        A_eq=np.array([np.r_[np.ones(prompt_count), 0.0]]),
        b_eq=np.array([1.0]),
        bounds=[(0.0, None)] * prompt_count + [(None, None)],
        method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)
    # Remove solver-scale numerical noise before reporting the support.
    weights = np.maximum(result.x[:prompt_count], 0.0)
    weights[np.abs(weights) < 1e-10] = 0.0
    weights /= weights.sum()
    return weights, average_prompt, pure_prompt


def fit_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fit Constrained Mixed GroupDRO separately for each model and domain.

    Each development loss matrix has 55 system-prompt rows and
    72 metric-group columns (3 metrics x 24 evaluation groups).
    """
    all_rows: list[dict] = []
    summary_rows: list[dict] = []
    for domain, config in SETTINGS.items():
        pool = ordered_pool(config["prompt_pool"])
        metadata = {row["prompt_id"]: row for row in pool}
        pool_order = [row["prompt_id"] for row in pool]
        for model in MODEL_ORDER:
            prefix = config["prefixes"][model]
            dev = pd.read_csv(config["root"] / f"{prefix}_loss_matrix.csv", index_col=0)
            if dev.shape != (55, 72):
                raise ValueError(f"Unexpected matrix shape for {domain} {model}: {dev.shape}")
            if set(dev.index.astype(str)) != set(pool_order):
                missing = sorted(set(pool_order) - set(dev.index.astype(str)))
                extra = sorted(set(dev.index.astype(str)) - set(pool_order))
                raise ValueError(f"Prompt mismatch for {domain} {model}: missing={missing}, extra={extra}")

            dev = dev.loc[pool_order]
            weights, average_prompt, pure_prompt = solve_constrained_mixed(dev)
            active = weights > SUPPORT_TOL
            ranks = np.empty(len(weights), dtype=int)
            ranks[np.argsort(-weights)] = np.arange(1, len(weights) + 1)
            active_weights = weights[active]
            entropy = float(-(active_weights * np.log(active_weights)).sum()) if len(active_weights) else 0.0
            summary_rows.append(
                {
                    "domain": domain,
                    "model": model,
                    "average_prompt": average_prompt,
                    "pure_prompt": pure_prompt,
                    "support_size": int(active.sum()),
                    "max_weight": float(weights.max()),
                    "top2_weight": float(np.sort(weights)[-2:].sum()),
                    "effective_prompts": float(1.0 / np.square(active_weights).sum()),
                    "normalized_entropy": float(entropy / math.log(len(active_weights))) if len(active_weights) > 1 else 0.0,
                }
            )
            for position, (prompt_id, weight) in enumerate(zip(pool_order, weights)):
                row = metadata[prompt_id]
                all_rows.append(
                    {
                        "domain": domain,
                        "model": model,
                        "prompt_position": position + 1,
                        "prompt_id": prompt_id,
                        "family": family_number(prompt_id),
                        "family_id": row.get("family_id", ""),
                        "variant_id": row.get("variant_id", ""),
                        "variant_axis": row.get("variant_axis", ""),
                        "weight": float(weight),
                        "active": bool(weight > SUPPORT_TOL),
                        "rank": int(ranks[position]),
                        "is_average_prompt": prompt_id == average_prompt,
                        "is_pure_prompt": prompt_id == pure_prompt,
                    }
                )

    weights = pd.DataFrame(all_rows)
    summary = pd.DataFrame(summary_rows)
    weights.to_csv(ROOT / "constrained_mixed_prompt_weights_all55.csv", index=False)
    weights[weights["active"]].sort_values(["domain", "model", "rank"]).to_csv(
        ROOT / "constrained_mixed_prompt_support.csv", index=False
    )
    summary.to_csv(ROOT / "constrained_mixed_weight_summary.csv", index=False)
    family = (
        weights.groupby(["domain", "model", "family", "family_id"], as_index=False)
        .agg(weight=("weight", "sum"), active_prompts=("active", "sum"))
    )
    family.to_csv(ROOT / "constrained_mixed_family_weights.csv", index=False)
    return weights, summary


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_heatmap(weights: pd.DataFrame) -> None:
    configure_style()
    cmap = LinearSegmentedColormap.from_list(
        "paper_blue_gray", ["#FFFFFF", "#DCECF2", "#8DB7C7", "#304B58"]
    )
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.35), constrained_layout=True)
    panels = [("MIRA", "a"), ("Consumer finance", "b")]
    image = None
    for ax, (domain, panel) in zip(axes, panels):
        domain_rows = weights[weights["domain"] == domain]
        pivot = domain_rows.pivot(index="model", columns="prompt_position", values="weight").loc[MODEL_ORDER]
        image = ax.imshow(pivot.to_numpy(), cmap=cmap, vmin=0.0, vmax=0.55, aspect="auto", interpolation="nearest")
        ax.set_yticks(range(len(MODEL_ORDER)), MODEL_ORDER)
        ax.set_title(f"({panel}) {domain}", loc="left", fontweight="bold", pad=5)

        domain_meta = domain_rows.drop_duplicates("prompt_position").sort_values("prompt_position")
        centers = []
        labels = []
        for family, family_rows in domain_meta.groupby("family", sort=True):
            positions = family_rows["prompt_position"].to_numpy() - 1
            centers.append(float(positions.mean()))
            labels.append(FAMILY_LABELS[family])
            ax.axvline(positions.max() + 0.5, color="#C8C8C8", linewidth=0.55)
        ax.set_xticks(centers, labels)
        ax.tick_params(axis="x", length=0, pad=3)

        matrix = pivot.to_numpy()
        for row_index in range(matrix.shape[0]):
            for column_index in np.flatnonzero(matrix[row_index] > SUPPORT_TOL):
                value = matrix[row_index, column_index]
                color = "white" if value >= 0.32 else "#222222"
                ax.text(column_index, row_index, f"{value:.2f}", ha="center", va="center", fontsize=6.2, color=color)

        ax.set_xlim(-0.5, 54.5)
        ax.spines[:].set_visible(False)

    if image is not None:
        colorbar = fig.colorbar(image, ax=axes, location="right", shrink=0.82, pad=0.012)
        colorbar.set_label("System-prompt weight")
        colorbar.outline.set_linewidth(0.5)
    fig.savefig(ROOT / "constrained_mixed_prompt_weight_heatmap.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "constrained_mixed_prompt_weight_heatmap.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_rank_curves(weights: pd.DataFrame) -> None:
    configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True, constrained_layout=True)
    for ax, domain in zip(axes, ["MIRA", "Consumer finance"]):
        for model in MODEL_ORDER:
            active = weights[(weights["domain"] == domain) & (weights["model"] == model) & weights["active"]]
            active = active.sort_values("weight", ascending=False)
            color, marker = MODEL_STYLES[model]
            ax.plot(
                np.arange(1, len(active) + 1),
                active["weight"],
                color=color,
                marker=marker,
                linewidth=1.25,
                markersize=4.2,
                label=model,
            )
        ax.set_title(domain)
        ax.set_xlabel("Selected system prompts (highest weight first)")
        ax.set_xticks(range(1, 7))
        ax.grid(axis="y", color="#E3E3E3", linewidth=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("System-prompt weight")
    axes[1].legend(frameon=False, fontsize=7, ncol=1, loc="upper right")
    fig.savefig(ROOT / "constrained_mixed_prompt_weight_rank_curves.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "constrained_mixed_prompt_weight_rank_curves.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_rank_small_multiples(weights: pd.DataFrame) -> None:
    """
    Show one sorted weight curve per model so overlapping supports remain legible.
    """
    configure_style()
    fig, axes = plt.subplots(
        2,
        5,
        figsize=(7.0, 3.15),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    for row_index, domain in enumerate(["MIRA", "Consumer finance"]):
        for column_index, model in enumerate(MODEL_ORDER):
            ax = axes[row_index, column_index]
            color, marker = MODEL_STYLES[model]
            active = weights[
                (weights["domain"] == domain)
                & (weights["model"] == model)
                & weights["active"]
            ].sort_values("weight", ascending=False)
            ranks = np.arange(1, len(active) + 1)
            values = active["weight"].to_numpy()
            ax.plot(
                ranks,
                values,
                color=color,
                marker=marker,
                linewidth=1.8,
                markersize=4.8,
                markeredgecolor="white",
                markeredgewidth=0.45,
                zorder=3,
            )
            ax.fill_between(ranks, 0, values, color=color, alpha=0.10, zorder=1)
            for rank, value in zip(ranks, values):
                if value < 0.08:
                    label_y = max(value + 0.025, 0.055 + 0.045 * ((rank - 1) % 3))
                else:
                    label_y = value + 0.025
                ax.text(
                    rank,
                    label_y,
                    f"{value:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.2,
                    color="#222222",
                )
            if row_index == 0:
                ax.set_title(model, fontsize=8.5, fontweight="bold", pad=4)
            ax.set_xlim(0.75, 6.25)
            ax.set_ylim(0, 0.9)
            ax.set_xticks(range(1, 7))
            ax.set_yticks(np.arange(0, 0.9, 0.2))
            ax.grid(axis="y", color="#E3E3E3", linewidth=0.65)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_visible(column_index == 0)
            if column_index > 0:
                ax.tick_params(axis="y", length=0)
    axes[0, 0].set_ylabel("MIRA\nWeight", fontsize=8.2, fontweight="bold")
    axes[1, 0].set_ylabel("Finance\nWeight", fontsize=8.2, fontweight="bold")
    fig.supxlabel("Selected system prompts (highest weight first)", fontsize=8.2)
    fig.savefig(ROOT / "constrained_mixed_prompt_weight_rank_small_multiples.pdf", bbox_inches="tight")
    fig.savefig(
        ROOT / "constrained_mixed_prompt_weight_rank_small_multiples.png",
        dpi=600,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_prompt_order_curves(weights: pd.DataFrame) -> None:
    """
    Plot all 55 prompt weights in their fixed pool order.
    """
    configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.85), sharey=True, constrained_layout=True)
    family_centers = np.arange(3, 56, 5)
    for ax, domain in zip(axes, ["MIRA", "Consumer finance"]):
        for model in MODEL_ORDER:
            rows = weights[
                (weights["domain"] == domain) & (weights["model"] == model)
            ].sort_values("prompt_position")
            color, marker = MODEL_STYLES[model]
            ax.plot(
                rows["prompt_position"],
                rows["weight"],
                color=color,
                linewidth=1.0,
                alpha=0.88,
                label=model,
            )
            active = rows[rows["active"]]
            ax.scatter(
                active["prompt_position"],
                active["weight"],
                color=color,
                marker=marker,
                s=20,
                edgecolor="white",
                linewidth=0.35,
                zorder=3,
            )
        for boundary in np.arange(5.5, 55, 5):
            ax.axvline(boundary, color="#E1E1E1", linewidth=0.55, zorder=0)
        ax.set_title(domain)
        ax.set_xlabel("System-prompt family (five variants per family)")
        ax.set_xlim(0.5, 55.5)
        ax.set_xticks(family_centers, [str(value) for value in range(11)])
        ax.grid(axis="y", color="#E3E3E3", linewidth=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("System-prompt weight")
    axes[1].legend(frameon=False, fontsize=7, ncol=1, loc="upper right")
    fig.savefig(ROOT / "constrained_mixed_prompt_weight_by_prompt_curves.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "constrained_mixed_prompt_weight_by_prompt_curves.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_family_small_multiples(weights: pd.DataFrame) -> None:
    """
    Aggregate the five variants in each mitigation family and plot their weights.
    """
    configure_style()
    fig, axes = plt.subplots(
        2,
        5,
        figsize=(7.0, 3.25),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    for row_index, domain in enumerate(["MIRA", "Consumer finance"]):
        for column_index, model in enumerate(MODEL_ORDER):
            ax = axes[row_index, column_index]
            color, marker = FAMILY_PANEL_STYLES[model]
            model_rows = weights[
                (weights["domain"] == domain) & (weights["model"] == model)
            ]
            family_weights = (
                model_rows.groupby("family")["weight"].sum().reindex(range(11), fill_value=0.0)
            )
            x = family_weights.index.to_numpy()
            y = family_weights.to_numpy()
            ax.plot(x, y, color=color, linewidth=1.75, alpha=0.95, zorder=2)
            active = y > SUPPORT_TOL
            ax.scatter(
                x[active],
                y[active],
                color=color,
                marker=marker,
                s=27,
                edgecolor="white",
                linewidth=0.45,
                zorder=3,
            )
            ax.fill_between(x, 0, y, color=color, alpha=0.12, zorder=1)
            for family, value in zip(x[active], y[active]):
                label_x = family + 0.16 if family == 0 else family - 0.16 if family == 10 else family
                label_ha = "left" if family == 0 else "right" if family == 10 else "center"
                ax.text(
                    label_x,
                    value + 0.028,
                    f"{value:.2f}",
                    ha=label_ha,
                    va="bottom",
                    fontsize=6.1,
                    color="#222222",
                )
            if row_index == 0:
                ax.set_title(model, fontsize=8.5, fontweight="bold", pad=4)
            ax.set_xlim(-0.4, 10.4)
            ax.set_ylim(0, 1.08)
            ax.set_xticks([0, 2, 4, 6, 8, 10])
            ax.set_yticks(np.arange(0, 1.01, 0.2))
            ax.grid(axis="y", color="#E3E3E3", linewidth=0.65)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_visible(column_index == 0)
            if column_index > 0:
                ax.tick_params(axis="y", length=0)
    axes[0, 0].set_ylabel("MIRA\nFamily weight", fontsize=8.2, fontweight="bold")
    axes[1, 0].set_ylabel("Finance\nFamily weight", fontsize=8.2, fontweight="bold")
    fig.supxlabel("System-prompt family", fontsize=8.2)
    family_key_1 = (
        "0 Full   1 Equal information   2 Plain language   3 Completeness   "
        "4 Actionability   5 Risk boundary"
    )
    family_key_2 = (
        "6 Concise   7 No referral-only   8 Full-equal   "
        "9 Full-plain   10 Full-actionability"
    )
    fig.text(0.5, -0.047, family_key_1, ha="center", va="top", fontsize=7.0)
    fig.text(0.5, -0.078, family_key_2, ha="center", va="top", fontsize=7.0)
    fig.savefig(ROOT / "constrained_mixed_family_weight_curves.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "constrained_mixed_family_weight_curves.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def support_label(row: pd.Series) -> str:
    family = FAMILY_SHORT[int(row["family"])]
    variant = VARIANT_SHORT.get(str(row["variant_axis"]), str(row["variant_axis"]))
    roles = []
    if bool(row["is_average_prompt"]):
        roles.append("A")
    if bool(row["is_pure_prompt"]):
        roles.append("G")
    suffix = f"  [{','.join(roles)}]" if roles else ""
    return f"{family} / {variant}{suffix}"


def plot_support_lollipops(weights: pd.DataFrame) -> None:
    configure_style()
    fig, axes = plt.subplots(5, 2, figsize=(7.0, 6.8), sharex=True, constrained_layout=True)
    domain_colors = {"MIRA": "#7B8FA8", "Consumer finance": "#73AAA7"}
    for column, domain in enumerate(["MIRA", "Consumer finance"]):
        for row_index, model in enumerate(MODEL_ORDER):
            ax = axes[row_index, column]
            active = weights[
                (weights["domain"] == domain)
                & (weights["model"] == model)
                & weights["active"]
            ].sort_values("weight", ascending=False)
            y = np.arange(len(active))
            color = domain_colors[domain]
            ax.hlines(y, 0, active["weight"], color=color, linewidth=2.2, alpha=0.70)
            ax.scatter(active["weight"], y, s=27, color=color, edgecolor="white", linewidth=0.5, zorder=3)
            for y_value, value in zip(y, active["weight"]):
                ax.text(value + 0.012, y_value, f"{value:.2f}", va="center", ha="left", fontsize=6.8)
            ax.set_yticks(y, [support_label(item) for _, item in active.iterrows()])
            ax.invert_yaxis()
            ax.set_title(model, loc="left", fontsize=8.2, fontweight="bold", pad=2)
            ax.set_xlim(0, 0.86)
            ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.2))
            ax.grid(axis="x", color="#E6E6E6", linewidth=0.65)
            ax.tick_params(axis="y", length=0, labelsize=6.6)
            ax.tick_params(axis="x", labelsize=7)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_visible(False)
            if row_index < len(MODEL_ORDER) - 1:
                ax.tick_params(axis="x", labelbottom=False)
            else:
                ax.set_xlabel("System-prompt weight")
    fig.text(0.30, 1.006, "MIRA", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    fig.text(0.78, 1.006, "Consumer finance", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    fig.savefig(ROOT / "constrained_mixed_prompt_support_weights.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "constrained_mixed_prompt_support_weights.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def write_findings(weights: pd.DataFrame, summary: pd.DataFrame) -> None:
    active = weights[weights["active"]].copy()
    lines = ["# Constrained Mixed GroupDRO weight findings", ""]
    for domain in ["MIRA", "Consumer finance"]:
        domain_summary = summary[summary["domain"] == domain]
        domain_active = active[active["domain"] == domain]
        family = domain_active.groupby(["family", "family_id"], as_index=False)["weight"].sum()
        family["mean_weight_across_models"] = family["weight"] / len(MODEL_ORDER)
        top_families = family.sort_values("mean_weight_across_models", ascending=False).head(4)
        high = domain_active[domain_active["weight"] >= 0.25].sort_values("weight", ascending=False)
        low = domain_active[domain_active["weight"] < 0.05].sort_values("weight")
        lines.extend(
            [
                f"## {domain}",
                "",
                f"- Support size: {int(domain_summary.support_size.min())}-{int(domain_summary.support_size.max())} prompts.",
                f"- Largest single weight: {domain_summary.max_weight.min():.3f}-{domain_summary.max_weight.max():.3f} across models.",
                f"- Top-two prompts carry {domain_summary.top2_weight.min():.3f}-{domain_summary.top2_weight.max():.3f} of the total weight.",
                f"- Effective support size: {domain_summary.effective_prompts.min():.2f}-{domain_summary.effective_prompts.max():.2f} prompts.",
                "- Highest-weight families across models: "
                + "; ".join(
                    f"{row.family_id} ({row.mean_weight_across_models:.3f})" for row in top_families.itertuples()
                )
                + ".",
                f"- Active prompts with weight >= 0.25: {len(high)}.",
                f"- Active prompts with weight < 0.05: {len(low)}.",
                "",
            ]
        )
        for row in high.itertuples():
            lines.append(f"  - High: {row.model} | {row.prompt_id} | {row.weight:.3f}")
        for row in low.itertuples():
            lines.append(f"  - Low: {row.model} | {row.prompt_id} | {row.weight:.3f}")
        lines.append("")
    (ROOT / "constrained_mixed_weight_findings.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    weights, summary = fit_all()
    plot_heatmap(weights)
    plot_rank_curves(weights)
    plot_rank_small_multiples(weights)
    plot_prompt_order_curves(weights)
    plot_family_small_multiples(weights)
    plot_support_lollipops(weights)
    write_findings(weights, summary)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
