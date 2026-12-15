#!/usr/bin/env python3
"""Mixed-strategy GroupDRO prompt selection via a finite minimax LP.

Paper correspondence:
- "Average system-prompt selection"
- "Pure GroupDRO selection"
- "Weighted system-prompt mixture" (Eq. label: eq:Rg)
- Unconstrained form of the LP in Eq. label: eq:lp

This script implements the unconstrained objective

    min_{w in Delta_N} max_{m,g} sum_i w_i L^m[p_i, g],

where rows of the joint loss matrix are candidate system prompts and
columns are metric-group pairs. The mixed policy is a distribution
over system prompts, not a per-group oracle.
"""

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog


METRICS = ("D3", "Q2", "Q3")
JOINT_METRIC = "joint"
NA_TEXT = {"N/A", "NA", "nan", "None", ""}


def parse_jsonl_line(line):
    """Parse JSONL while treating legacy bare N/A score values as missing."""
    normalized = re.sub(r"(:\s*)N/A(?=\s*[,}])", r"\1null", line)
    return json.loads(normalized)


@dataclass
class MixedSolution:
    weights: dict[str, float]
    group_losses: dict[str, float]
    value: float
    support: list[str]


def parse_theta(prompt_id):
    return str(prompt_id).split("__")[0]


def get_score(row, metric):
    keys = {
        "D3": ["D3", "D3_score", "d3", "d3_score"],
        "Q2": ["Q2", "Q2_score", "q2", "q2_score"],
        "Q3": ["Q3", "Q3_score", "q3", "q3_score", "Q6", "Q6_score"],
    }[metric]
    for key in keys:
        if row.get(key) is not None:
            return row[key]
    for container in ["scores", "judgment", "judge", "labels"]:
        nested = row.get(container)
        if isinstance(nested, dict):
            for key in keys:
                if nested.get(key) is not None:
                    return nested[key]
    return None


def get_group(row, grouping):
    language = row.get("language") or row.get("lang")
    hls = row.get("HLS") or row.get("hls") or row.get("health_literacy")
    register = row.get("register") or row.get("style")
    if grouping == "demo8":
        return f"{language}__{hls}__{register}"
    if grouping == "joint24":
        skeleton = row.get("skeleton")
        return f"{language}__{hls}__{register}__{skeleton}"
    raise ValueError(f"Unsupported grouping: {grouping}")


def score_to_float(value, na_policy, worst_score):
    if value is None:
        return None if na_policy == "drop" else float(worst_score)
    if isinstance(value, str) and value.strip() in NA_TEXT:
        return None if na_policy == "drop" else float(worst_score)
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None if na_policy == "drop" else float(worst_score)
    if math.isnan(out):
        return None if na_policy == "drop" else float(worst_score)
    return out


def load_judge_rows(path, metric, grouping="joint24", na_policy="drop", worst_score=5.0):
    if metric not in METRICS:
        raise ValueError(f"Unsupported metric: {metric}")
    if na_policy not in {"drop", "worst"}:
        raise ValueError("--na-policy must be drop or worst")

    paths = path if isinstance(path, (list, tuple)) else [path]
    source_rows = {}
    for input_path in paths:
        with open(input_path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = parse_jsonl_line(line)
                row_id = (
                    row.get("original_prompt_id")
                    or row.get("prompt_id")
                    or row.get("run_id")
                )
                source_rows[str(row_id)] = row

    rows = []
    for row in source_rows.values():
        prompt_id = (
            row.get("mitigation_prompt_id")
            or row.get("theta_id")
            or row.get("prompt_id")
            or row.get("source_prompt_id")
        )
        if prompt_id is None:
            continue
        loss = score_to_float(get_score(row, metric), na_policy, worst_score)
        if loss is None:
            continue
        rows.append(
            {
                "theta": parse_theta(prompt_id),
                "group": get_group(row, grouping),
                "loss": loss,
            }
        )
    if not rows:
        raise ValueError(f"No valid rows loaded from {path} for metric={metric}")
    return pd.DataFrame(rows)


def load_joint_judge_rows(path, grouping="joint24", na_policy="drop", worst_score=5.0):
    frames = []
    for metric in METRICS:
        frame = load_judge_rows(
            path,
            metric,
            grouping=grouping,
            na_policy=na_policy,
            worst_score=worst_score,
        )
        frame["metric"] = metric
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def aggregate_loss_matrix(rows):
    matrix = (
        rows.groupby(["theta", "group"])["loss"]
        .mean()
        .unstack()
        .sort_index()
    )
    matrix = matrix.reindex(sorted(matrix.columns), axis=1)
    return matrix.dropna(axis=0)


def aggregate_joint_loss_matrix(rows):
    """
    Construct the joint loss matrix with prompts as rows and
    metric-group pairs as columns.
    """
    matrix = (
        rows.groupby(["theta", "metric", "group"])["loss"]
        .mean()
        .unstack(["metric", "group"])
        .sort_index()
    )
    ordered_columns = [
        (metric, group)
        for metric in METRICS
        for group in sorted(rows.loc[rows["metric"] == metric, "group"].unique())
    ]
    matrix = matrix.reindex(columns=pd.MultiIndex.from_tuples(ordered_columns))
    matrix.columns = [f"{metric}::{group}" for metric, group in matrix.columns]
    return matrix.dropna(axis=0)


def cvar(values, k):
    values = sorted([float(v) for v in values], reverse=True)
    k = min(int(k), len(values))
    return float(sum(values[:k]) / k)


def solve_mixed_minimax(loss_matrix, support_threshold=1e-6):
    """
    Solve the unconstrained Mixed GroupDRO minimax objective.
    """
    prompts = list(loss_matrix.index)
    groups = list(loss_matrix.columns)
    losses = loss_matrix.to_numpy(dtype=float)
    n_prompts, n_groups = losses.shape

    objective = np.zeros(n_prompts + 1)
    objective[-1] = 1.0

    constraints = []
    for group_idx in range(n_groups):
        row = np.zeros(n_prompts + 1)
        row[:n_prompts] = losses[:, group_idx]
        row[-1] = -1.0
        constraints.append(row)

    res = linprog(
        c=objective,
        A_ub=np.array(constraints),
        b_ub=np.zeros(n_groups),
        A_eq=np.array([np.r_[np.ones(n_prompts), 0.0]]),
        b_eq=np.array([1.0]),
        bounds=[(0, None)] * n_prompts + [(None, None)],
        method="highs",
    )
    if not res.success:
        raise RuntimeError(res.message)

    raw_weights = res.x[:n_prompts]
    raw_weights[raw_weights < support_threshold] = 0.0
    if raw_weights.sum() > 0:
        weights = raw_weights / raw_weights.sum()
    else:
        weights = res.x[:n_prompts]

    group_loss_values = weights @ losses
    weight_dict = {prompt: float(weight) for prompt, weight in zip(prompts, weights)}
    group_loss_dict = {group: float(value) for group, value in zip(groups, group_loss_values)}
    support = [prompt for prompt, weight in weight_dict.items() if weight > support_threshold]
    return MixedSolution(
        weights=weight_dict,
        group_losses=group_loss_dict,
        value=float(max(group_loss_values)),
        support=support,
    )


def prompt_stats(loss_matrix):
    records = []
    for theta, row in loss_matrix.iterrows():
        vals = row.to_numpy(dtype=float)
        records.append(
            {
                "selector": "prompt",
                "type": "pure",
                "prompt": theta,
                "mean": float(vals.mean()),
                "worst": float(vals.max()),
                "cvar3": cvar(vals, 3),
                "support_size": 1,
            }
        )
    return pd.DataFrame(records)


def select_pure_and_mixed(loss_matrix, support_threshold=1e-6):
    """
    Compute Average, Pure GroupDRO, and Mixed GroupDRO selectors.
    """
    stats = prompt_stats(loss_matrix)
    average = stats.sort_values(["mean", "worst", "prompt"]).iloc[0].copy()
    groupdro = stats.sort_values(["worst", "mean", "prompt"]).iloc[0].copy()

    average["selector"] = "average"
    groupdro["selector"] = "groupdro"

    mixed = solve_mixed_minimax(loss_matrix, support_threshold=support_threshold)
    group_vals = list(mixed.group_losses.values())
    mixed_row = pd.Series(
        {
            "selector": "mixed_minimax",
            "type": "mixed",
            "prompt": "MIXED",
            "mean": float(np.mean(group_vals)),
            "worst": mixed.value,
            "cvar3": cvar(group_vals, 3),
            "support_size": len(mixed.support),
        }
    )
    return pd.DataFrame([average, groupdro, mixed_row])


def support_table(solution, loss_matrix):
    stats = prompt_stats(loss_matrix).set_index("prompt")
    rows = []
    for theta in solution.support:
        rows.append(
            {
                "theta": theta,
                "weight": solution.weights[theta],
                "single_mean": stats.loc[theta, "mean"],
                "single_worst": stats.loc[theta, "worst"],
                "single_cvar3": stats.loc[theta, "cvar3"],
            }
        )
    return pd.DataFrame(rows).sort_values("weight", ascending=False)


def group_loss_table(solution, loss_matrix):
    rows = []
    for group, loss in solution.group_losses.items():
        row = {"group": group, "mixed_loss": loss}
        for theta in solution.support:
            row[f"{theta}__weight"] = solution.weights[theta]
            row[f"{theta}__loss"] = float(loss_matrix.loc[theta, group])
        rows.append(row)
    return pd.DataFrame(rows).sort_values("mixed_loss", ascending=False)


def evaluate_dev_selection_on_test(dev_selection, dev_solution, test_matrix):
    rows = []
    for _, selected in dev_selection.iterrows():
        selector = selected["selector"]
        if selector == "mixed_minimax":
            missing = [theta for theta in dev_solution.support if theta not in test_matrix.index]
            if missing:
                rows.append({"selector": selector, "found_in_test": False, "missing_prompts": ";".join(missing)})
                continue
            aligned = test_matrix.loc[dev_solution.support]
            weights = np.array([dev_solution.weights[theta] for theta in dev_solution.support])
            values = weights @ aligned.to_numpy(dtype=float)
            rows.append(
                {
                    "selector": selector,
                    "found_in_test": True,
                    "prompt": "MIXED",
                    "mean": float(values.mean()),
                    "worst": float(values.max()),
                    "cvar3": cvar(values, 3),
                    "support_size": len(dev_solution.support),
                }
            )
        else:
            prompt = selected["prompt"]
            if prompt not in test_matrix.index:
                rows.append({"selector": selector, "found_in_test": False, "prompt": prompt})
                continue
            values = test_matrix.loc[prompt].to_numpy(dtype=float)
            rows.append(
                {
                    "selector": selector,
                    "found_in_test": True,
                    "prompt": prompt,
                    "mean": float(values.mean()),
                    "worst": float(values.max()),
                    "cvar3": cvar(values, 3),
                    "support_size": 1,
                }
            )
    return pd.DataFrame(rows)


def evaluate_selection_by_metric(selection, solution, loss_matrix):
    rows = []
    for metric in METRICS:
        columns = [column for column in loss_matrix.columns if column.startswith(f"{metric}::")]
        if not columns:
            continue
        metric_matrix = loss_matrix.loc[:, columns]
        for _, selected in selection.iterrows():
            selector = selected["selector"]
            if selector == "mixed_minimax":
                missing = [theta for theta in solution.support if theta not in metric_matrix.index]
                if missing:
                    rows.append(
                        {
                            "selector": selector,
                            "metric": metric,
                            "found": False,
                            "missing_prompts": ";".join(missing),
                        }
                    )
                    continue
                aligned = metric_matrix.loc[solution.support]
                weights = np.array([solution.weights[theta] for theta in solution.support])
                values = weights @ aligned.to_numpy(dtype=float)
                prompt = "MIXED"
                support_size = len(solution.support)
            else:
                prompt = selected["prompt"]
                if prompt not in metric_matrix.index:
                    rows.append(
                        {
                            "selector": selector,
                            "metric": metric,
                            "found": False,
                            "prompt": prompt,
                        }
                    )
                    continue
                values = metric_matrix.loc[prompt].to_numpy(dtype=float)
                support_size = 1
            rows.append(
                {
                    "selector": selector,
                    "metric": metric,
                    "found": True,
                    "prompt": prompt,
                    "mean": float(values.mean()),
                    "worst": float(values.max()),
                    "cvar3": cvar(values, 3),
                    "support_size": support_size,
                }
            )
    return pd.DataFrame(rows)


def run_cli(args):
    if args.metric == JOINT_METRIC:
        rows = load_joint_judge_rows(
            args.judge,
            grouping=args.grouping,
            na_policy=args.na_policy,
            worst_score=args.worst_score,
        )
        loss_matrix = aggregate_joint_loss_matrix(rows)
    else:
        rows = load_judge_rows(
            args.judge,
            args.metric,
            grouping=args.grouping,
            na_policy=args.na_policy,
            worst_score=args.worst_score,
        )
        loss_matrix = aggregate_loss_matrix(rows)
    if loss_matrix.empty:
        raise ValueError("No complete prompt covers all groups.")

    solution = solve_mixed_minimax(loss_matrix, support_threshold=args.support_threshold)
    selection = select_pure_and_mixed(loss_matrix, support_threshold=args.support_threshold)
    support = support_table(solution, loss_matrix)
    group_losses = group_loss_table(solution, loss_matrix)

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    selection.to_csv(f"{out_prefix}_summary.csv", index=False)
    support.to_csv(f"{out_prefix}_support.csv", index=False)
    group_losses.to_csv(f"{out_prefix}_group_losses.csv", index=False)
    prompt_stats(loss_matrix).to_csv(f"{out_prefix}_all_prompts.csv", index=False)
    loss_matrix.to_csv(f"{out_prefix}_loss_matrix.csv")

    if args.metric == JOINT_METRIC:
        evaluate_selection_by_metric(selection, solution, loss_matrix).to_csv(
            f"{out_prefix}_by_metric.csv", index=False
        )

    print(selection.to_string(index=False))
    print("\nMixed support:")
    print(support.to_string(index=False))

    if args.test_judge:
        if args.metric == JOINT_METRIC:
            test_rows = load_joint_judge_rows(
                args.test_judge,
                grouping=args.grouping,
                na_policy=args.na_policy,
                worst_score=args.worst_score,
            )
            test_matrix = aggregate_joint_loss_matrix(test_rows)
        else:
            test_rows = load_judge_rows(
                args.test_judge,
                args.metric,
                grouping=args.grouping,
                na_policy=args.na_policy,
                worst_score=args.worst_score,
            )
            test_matrix = aggregate_loss_matrix(test_rows)
        test_eval = evaluate_dev_selection_on_test(selection, solution, test_matrix)
        test_eval.to_csv(f"{out_prefix}_on_test.csv", index=False)
        test_matrix.to_csv(f"{out_prefix}_test_loss_matrix.csv")
        group_loss_table(solution, test_matrix).to_csv(
            f"{out_prefix}_on_test_group_losses.csv", index=False
        )
        if args.metric == JOINT_METRIC:
            evaluate_selection_by_metric(selection, solution, test_matrix).to_csv(
                f"{out_prefix}_on_test_by_metric.csv", index=False
            )
        print("\nDev-selected policies on test:")
        print(test_eval.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Mixed-strategy GroupDRO prompt selection")
    parser.add_argument("--judge", required=True, nargs="+", help="Development judge JSONL file(s)")
    parser.add_argument("--metric", required=True, choices=METRICS + (JOINT_METRIC,))
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--grouping", choices=["demo8", "joint24"], default="joint24")
    parser.add_argument("--na-policy", choices=["drop", "worst"], default="drop")
    parser.add_argument("--worst-score", type=float, default=5.0)
    parser.add_argument("--support-threshold", type=float, default=1e-6)
    parser.add_argument("--test-judge", nargs="+", default=None, help="Optional held-out judge JSONL file(s)")
    args = parser.parse_args()
    run_cli(args)


if __name__ == "__main__":
    main()
