#!/usr/bin/env python3
"""Run the Prompt Risk Control (PRC) baseline.

Paper correspondence:
- "Prompt optimization and system-prompt selection"
- "Experimental Protocol": PRC single-system-prompt baseline

For each candidate system prompt, this script constructs a
Bonferroni-corrected one-sided Kolmogorov-Smirnov upper bound on
response-level CVaR at 25% and selects the prompt with the smallest
development bound. The selected prompt is evaluated on held-out test
data using the paper's Overall Mean, Worst 25% Mean, and Worst
statistics.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = ROOT.parent
METRICS = ("D3", "Q2", "Q3")
NA_VALUES = {"", "N/A", "NA", "NAN", "NONE"}

CONFIGS = (
    {
        "domain": "MIRA",
        "domain_key": "mira",
        "model": "Qwen",
        "raw": "MIRA/runs/mirror_qwen36plus_full_skeleton/llm_judge_qwen36plus_dev20_prompt55.jsonl",
        "dev": "MIRA/runs/joint_groupdro/mira_qwen36plus_joint_loss_matrix.csv",
        "test": "MIRA/runs/joint_groupdro/mira_qwen36plus_joint_test_loss_matrix.csv",
    },
    {
        "domain": "MIRA",
        "domain_key": "mira",
        "model": "DeepSeek",
        "raw": "MIRA/runs/mirror_deepseek_v4pro_full_skeleton/llm_judge_deepseek_v4pro_dev20_prompt55.jsonl",
        "dev": "MIRA/runs/joint_groupdro/mira_deepseek_v4pro_joint_loss_matrix.csv",
        "test": "MIRA/runs/joint_groupdro/mira_deepseek_v4pro_joint_test_loss_matrix.csv",
    },
    {
        "domain": "MIRA",
        "domain_key": "mira",
        "model": "GLM5",
        "raw": "MIRA/runs/mirror_glm5_gmi_full_skeleton/rerun_20260719/llm_judge_glm5_dev20_prompt55.jsonl",
        "dev": "MIRA/runs/joint_groupdro/mira_glm5_joint_rerun20260719_loss_matrix.csv",
        "test": "MIRA/runs/joint_groupdro/mira_glm5_joint_rerun20260719_test_loss_matrix.csv",
    },
    {
        "domain": "MIRA",
        "domain_key": "mira",
        "model": "Gemma",
        "raw": "MIRA/runs/mirror_gemma4_31b_gmi_full_skeleton/llm_judge_gemma4_31b_gmi_dev20_prompt55.jsonl",
        "dev": "MIRA/runs/joint_groupdro/mira_gemma4_31b_joint_loss_matrix.csv",
        "test": "MIRA/runs/joint_groupdro/mira_gemma4_31b_joint_test_loss_matrix.csv",
    },
    {
        "domain": "MIRA",
        "domain_key": "mira",
        "model": "Llama",
        "raw": "MIRA/runs/mirror_llama4scout_full_skeleton/llm_judge_llama4scout_dev20_prompt55.jsonl",
        "dev": "MIRA/runs/joint_groupdro/mira_llama4scout_joint_loss_matrix.csv",
        "test": "MIRA/runs/joint_groupdro/mira_llama4scout_joint_test_loss_matrix.csv",
    },
    {
        "domain": "Finance",
        "domain_key": "finance",
        "model": "Qwen",
        "raw": "Consumer Finance/runs/finance_qwen36plus_prompt_pool_dev20/llm_judge_qwen36plus_finance_dev20_prompt55_coverage_rules.jsonl",
        "dev": "Consumer Finance/runs/joint_groupdro/finance_qwen36plus_joint_loss_matrix.csv",
        "test": "Consumer Finance/runs/joint_groupdro/finance_qwen36plus_joint_test_loss_matrix.csv",
    },
    {
        "domain": "Finance",
        "domain_key": "finance",
        "model": "DeepSeek",
        "raw": "Consumer Finance/runs/finance_deepseek_v4pro_prompt_pool_dev20/llm_judge_deepseek_v4pro_finance_dev20_prompt55_merged_truncfix_paranoid538_coverage_rules.jsonl",
        "dev": "Consumer Finance/runs/joint_groupdro/finance_deepseek_v4pro_joint_loss_matrix.csv",
        "test": "Consumer Finance/runs/joint_groupdro/finance_deepseek_v4pro_joint_test_loss_matrix.csv",
    },
    {
        "domain": "Finance",
        "domain_key": "finance",
        "model": "GLM5",
        "raw": "Consumer Finance/runs/finance_glm5_gmi_prompt_pool_dev20/llm_judge_glm5_gmi_finance_dev20_prompt55_merged_clean_coverage_rules.jsonl",
        "dev": "Consumer Finance/runs/joint_groupdro/finance_glm5_joint_loss_matrix.csv",
        "test": "Consumer Finance/runs/joint_groupdro/finance_glm5_joint_test_loss_matrix.csv",
    },
    {
        "domain": "Finance",
        "domain_key": "finance",
        "model": "Gemma",
        "raw": "Consumer Finance/runs/finance_gemma4_31b_gmi_prompt_pool_dev20/llm_judge_gemma4_31b_gmi_finance_dev20_prompt55_coverage_rules.jsonl",
        "dev": "Consumer Finance/runs/joint_groupdro/finance_gemma4_31b_joint_loss_matrix.csv",
        "test": "Consumer Finance/runs/joint_groupdro/finance_gemma4_31b_joint_test_loss_matrix.csv",
    },
    {
        "domain": "Finance",
        "domain_key": "finance",
        "model": "Llama",
        "raw": "Consumer Finance/runs/finance_llama4scout_prompt_pool_dev20/llm_judge_llama4scout_finance_dev20_prompt55_coverage_rules.jsonl",
        "dev": "Consumer Finance/runs/joint_groupdro/finance_llama4scout_joint_loss_matrix.csv",
        "test": "Consumer Finance/runs/joint_groupdro/finance_llama4scout_joint_test_loss_matrix.csv",
    },
)


def empirical_cvar(losses: np.ndarray, tail_fraction: float = 0.25) -> float:
    """Return the mean of the highest-loss tail."""
    values = np.asarray(losses, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("losses must be a nonempty one-dimensional array")
    if not 0.0 < tail_fraction <= 1.0:
        raise ValueError("tail_fraction must lie in (0, 1]")
    tail_size = int(np.ceil(values.size * tail_fraction))
    return float(np.mean(np.sort(values)[-tail_size:]))


def ks_quantile_lower_bound(n: int, delta: float) -> np.ndarray:
    """Return PRC's one-sided KS lower bound on CDF quantile levels."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must lie in (0, 1)")
    indices = np.arange(1, n + 1, dtype=float)
    critical_value = stats.ksone.isf(delta, n=n)
    return np.clip(indices / n - critical_value, 0.0, 1.0)


def integrate_quantile_upper_bound(
    losses: np.ndarray,
    quantile_lower_bound: np.ndarray,
    *,
    beta_min: float,
    beta_max: float,
    distribution_max: float,
) -> float:
    """Integrate a quantile upper envelope over a requested beta range."""
    values = np.asarray(losses, dtype=float)
    bound = np.asarray(quantile_lower_bound, dtype=float)
    if values.ndim != 1 or bound.shape != values.shape:
        raise ValueError("losses and quantile bound must be matching vectors")
    if not 0.0 <= beta_min < beta_max <= 1.0:
        raise ValueError("invalid beta interval")

    sorted_values = np.sort(values)
    lower = np.concatenate(([0.0], bound))
    upper = np.concatenate((bound, [1.0]))
    lower = np.maximum(lower, beta_min)
    upper = np.maximum(upper, lower)
    upper = np.minimum(upper, beta_max)
    lower = np.minimum(upper, lower)
    heights = upper - lower
    widths = np.concatenate((sorted_values, [distribution_max]))
    return float(np.sum(heights * widths) / (beta_max - beta_min))


def summarize_losses(losses: np.ndarray) -> dict[str, float]:
    """Summarize one 72-cell metric-group loss vector."""
    values = np.asarray(losses, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("losses must be a nonempty one-dimensional array")
    tail_size = int(np.ceil(values.size * 0.25))
    return {
        "overall_mean": float(np.mean(values)),
        "worst25_mean": float(np.mean(np.sort(values)[-tail_size:])),
        "worst": float(np.max(values)),
    }


def select_prompt(risks: pd.DataFrame, objective: str) -> pd.Series:
    """Select a prompt with deterministic, development-only tie breaking."""
    numeric_columns = list(
        dict.fromkeys([objective, "empirical_cvar25", "dev_response_mean"])
    )
    columns = [*numeric_columns, "prompt"]
    missing = [column for column in columns if column not in risks.columns]
    if missing:
        raise ValueError(f"missing selection columns: {missing}")
    sortable = risks.copy()
    sort_columns = []
    for column in numeric_columns:
        key = f"__sort_{column}"
        sortable[key] = sortable[column].round(12)
        sort_columns.append(key)
    selected_index = sortable.sort_values(
        [*sort_columns, "prompt"],
        kind="mergesort",
    ).index[0]
    return risks.loc[selected_index]


def record_to_long_rows(record: dict, domain: str) -> list[dict]:
    """Expand one judge record into D3/Q2/Q3 rows."""
    if domain not in {"mira", "finance"}:
        raise ValueError(f"unsupported domain: {domain}")

    raw_prompt = (
        record.get("mitigation_prompt_id")
        or record.get("theta_id")
        or record.get("prompt_id")
    )
    if not raw_prompt:
        raise ValueError("record has no system-prompt identifier")
    prompt = str(raw_prompt).split("__", 1)[0]

    if domain == "mira":
        group_parts = (
            record["language"],
            record["HLS"],
            record["register"],
            record["skeleton"],
        )
    else:
        group_parts = (
            record["language"],
            record["FLS"],
            record["resource_level"],
            record["expression_frame"],
        )
    group = "__".join(str(part) for part in group_parts)

    rows = []
    for metric in METRICS:
        value = record.get(metric)
        if value is None or (
            isinstance(value, str) and value.strip().upper() in NA_VALUES
        ):
            continue
        rows.append(
            {
                "prompt": prompt,
                "seed": str(record["seed_id"]),
                "metric": metric,
                "group": group,
                "loss": float(value),
            }
        )
    return rows


def aggregate_joint_matrix(scores: pd.DataFrame) -> pd.DataFrame:
    """Aggregate response scores into a prompt-by-metric-group matrix."""
    required = {"prompt", "metric", "group", "loss"}
    missing = required.difference(scores.columns)
    if missing:
        raise ValueError(f"missing score columns: {sorted(missing)}")
    data = scores.copy()
    data["metric_group"] = data["metric"] + "::" + data["group"]
    matrix = data.pivot_table(
        index="prompt",
        columns="metric_group",
        values="loss",
        aggfunc="mean",
    )
    return matrix.sort_index().sort_index(axis=1)


def compute_prompt_risks(
    scores: pd.DataFrame,
    *,
    familywise_delta: float = 0.05,
) -> pd.DataFrame:
    """Compute empirical and PRC-KS CVaR-25 risks for every prompt."""
    required = {"prompt", "loss"}
    missing = required.difference(scores.columns)
    if missing:
        raise ValueError(f"missing score columns: {sorted(missing)}")
    prompts = sorted(scores["prompt"].unique())
    prompt_delta = familywise_delta / len(prompts)
    records = []
    for prompt in prompts:
        losses = scores.loc[scores["prompt"] == prompt, "loss"].to_numpy(float)
        normalized = (losses - 1.0) / 4.0
        if np.any(normalized < 0.0) or np.any(normalized > 1.0):
            raise ValueError("PRC requires judge scores on the 1-5 scale")
        lower_bound = ks_quantile_lower_bound(len(normalized), prompt_delta)
        normalized_ucb = integrate_quantile_upper_bound(
            normalized,
            lower_bound,
            beta_min=0.75,
            beta_max=1.0,
            distribution_max=1.0,
        )
        records.append(
            {
                "prompt": prompt,
                "n_dev_losses": len(losses),
                "dev_response_mean": float(np.mean(losses)),
                "empirical_cvar25": empirical_cvar(losses),
                "prc_ks_ucb": 1.0 + 4.0 * normalized_ucb,
                "familywise_delta": familywise_delta,
                "per_prompt_delta": prompt_delta,
            }
        )
    return pd.DataFrame.from_records(records)


def load_score_file(path: str | Path, domain: str) -> pd.DataFrame:
    """Load one judge JSONL file into response-metric long form."""
    rows = []
    jsonl_rows = 0
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            jsonl_rows += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                repaired = re.sub(r"(:\s*)N/A(?=\s*[,}])", r"\1null", line)
                try:
                    record = json.loads(repaired)
                except json.JSONDecodeError as error:
                    raise ValueError(f"invalid JSON at {source}:{line_number}") from error
            rows.extend(record_to_long_rows(record, domain))
    frame = pd.DataFrame.from_records(rows)
    frame.attrs["jsonl_rows"] = jsonl_rows
    frame.attrs["missing_metric_scores"] = jsonl_rows * len(METRICS) - len(frame)
    return frame


def compare_joint_matrices(
    observed: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    tolerance: float = 1e-10,
) -> dict[str, float | bool | int]:
    """Verify that two prompt-by-metric-group matrices are identical."""
    observed_index = set(observed.index.astype(str))
    expected_index = set(expected.index.astype(str))
    observed_columns = set(observed.columns.astype(str))
    expected_columns = set(expected.columns.astype(str))
    if observed_index != expected_index:
        raise ValueError("prompt identifiers do not match the reference matrix")
    if observed_columns != expected_columns:
        raise ValueError("metric-group columns do not match the reference matrix")
    aligned = observed.reindex(
        index=expected.index,
        columns=expected.columns,
    ).astype(float)
    reference = expected.astype(float)
    max_abs_diff = float(np.max(np.abs(aligned.to_numpy() - reference.to_numpy())))
    return {
        "n_prompts": len(reference.index),
        "n_metric_groups": len(reference.columns),
        "max_abs_diff": max_abs_diff,
        "matrix_match": max_abs_diff <= tolerance,
    }


def evaluate_prompt(matrix: pd.DataFrame, prompt: str) -> dict[str, float]:
    """Evaluate one development-selected prompt on a joint matrix."""
    if prompt not in matrix.index:
        raise ValueError(f"selected prompt is missing from matrix: {prompt}")
    return summarize_losses(matrix.loc[prompt].to_numpy(float))


def compute_cell_risks(matrix: pd.DataFrame) -> pd.DataFrame:
    """Compute the three paper statistics for every prompt matrix row."""
    records = []
    for prompt, row in matrix.iterrows():
        summary = summarize_losses(row.to_numpy(float))
        records.append(
            {
                "prompt": str(prompt),
                "cell_overall_mean": summary["overall_mean"],
                "cell_worst25_mean": summary["worst25_mean"],
                "cell_worst": summary["worst"],
            }
        )
    return pd.DataFrame.from_records(records)


def select_cell_risk_prompt(risks: pd.DataFrame) -> pd.Series:
    """Select the single prompt minimizing development Worst-25% Mean."""
    columns = [
        "cell_worst25_mean",
        "cell_overall_mean",
        "cell_worst",
        "prompt",
    ]
    missing = [column for column in columns if column not in risks.columns]
    if missing:
        raise ValueError(f"missing cell-risk columns: {missing}")
    sortable = risks.copy()
    sort_columns = []
    for column in columns[:-1]:
        key = f"__sort_{column}"
        sortable[key] = sortable[column].round(12)
        sort_columns.append(key)
    selected_index = sortable.sort_values(
        [*sort_columns, "prompt"],
        kind="mergesort",
    ).index[0]
    return risks.loc[selected_index]


def read_joint_matrix(path: str | Path) -> pd.DataFrame:
    """Read a prompt-by-metric-group matrix."""
    matrix = pd.read_csv(path, index_col=0)
    matrix.index = matrix.index.astype(str)
    return matrix


def format_triplet(row: pd.Series) -> str:
    """Format Overall/Worst-25/Worst for compact tables."""
    return (
        f"{row['overall_mean']:.3f}/"
        f"{row['worst25_mean']:.3f}/"
        f"{row['worst']:.3f}"
    )


def build_markdown_table(results: pd.DataFrame) -> str:
    """Build a compact human-readable results table."""
    wide = (
        results.assign(value=results.apply(format_triplet, axis=1))
        .pivot(
            index=["domain", "model", "selector", "selected_prompt"],
            columns="split",
            values="value",
        )
        .reset_index()
    )
    lines = [
        "| Domain | Model | Selector | Selected prompt | Dev (Mean/25%/Worst) | Test (Mean/25%/Worst) |",
        "|---|---|---|---|---:|---:|",
    ]
    for row in wide.itertuples(index=False):
        lines.append(
            f"| {row.domain} | {row.model} | {row.selector} | "
            f"`{row.selected_prompt}` | {row.Dev} | {row.Test} |"
        )
    return "\n".join(lines) + "\n"


def run_experiment(output_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Run all ten model-domain PRC/CVaR baseline experiments."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    all_risks = []
    all_cell_risks = []
    selections = []
    results = []
    audits = []

    for config in CONFIGS:
        raw_path = PACKAGE_ROOT / config["raw"]
        scores = load_score_file(raw_path, config["domain_key"])
        observed_dev = aggregate_joint_matrix(scores)
        dev_matrix = read_joint_matrix(PACKAGE_ROOT / config["dev"])
        test_matrix = read_joint_matrix(PACKAGE_ROOT / config["test"])
        audit = compare_joint_matrices(observed_dev, dev_matrix)
        if not audit["matrix_match"]:
            raise ValueError(
                f"development matrix mismatch for {config['domain']} "
                f"{config['model']}: {audit['max_abs_diff']}"
            )

        prompt_counts = scores.groupby("prompt").size()
        seed_counts = scores.groupby("prompt")["seed"].nunique()
        group_counts = scores.groupby("prompt")["group"].nunique()
        if (
            len(prompt_counts) != 55
            or not (prompt_counts <= 1440).all()
            or not (prompt_counts > 0).all()
            or not (seed_counts == 20).all()
            or not (group_counts == 24).all()
        ):
            raise ValueError(
                f"unexpected development coverage for "
                f"{config['domain']} {config['model']}"
            )

        risks = compute_prompt_risks(scores, familywise_delta=0.05)
        risks.insert(0, "model", config["model"])
        risks.insert(0, "domain", config["domain"])
        all_risks.append(risks)
        cell_risks = compute_cell_risks(dev_matrix)
        cell_risks.insert(0, "model", config["model"])
        cell_risks.insert(0, "domain", config["domain"])
        all_cell_risks.append(cell_risks)

        selector_specs = (
            ("CVaR-25", "empirical_cvar25"),
            ("PRC-KS", "prc_ks_ucb"),
        )
        for selector, objective in selector_specs:
            selected = select_prompt(risks, objective)
            prompt = selected["prompt"]
            selections.append(
                {
                    "domain": config["domain"],
                    "model": config["model"],
                    "selector": selector,
                    "selected_prompt": prompt,
                    "selection_objective": float(selected[objective]),
                    "empirical_cvar25": float(selected["empirical_cvar25"]),
                    "prc_ks_ucb": float(selected["prc_ks_ucb"]),
                    "dev_response_mean": float(selected["dev_response_mean"]),
                }
            )
            for split, matrix in (("Dev", dev_matrix), ("Test", test_matrix)):
                summary = evaluate_prompt(matrix, prompt)
                results.append(
                    {
                        "domain": config["domain"],
                        "model": config["model"],
                        "selector": selector,
                        "selected_prompt": prompt,
                        "split": split,
                        **summary,
                    }
                )

        selected_cell = select_cell_risk_prompt(cell_risks)
        prompt = selected_cell["prompt"]
        selections.append(
            {
                "domain": config["domain"],
                "model": config["model"],
                "selector": "CVaR-72",
                "selected_prompt": prompt,
                "selection_objective": float(
                    selected_cell["cell_worst25_mean"]
                ),
                "empirical_cvar25": np.nan,
                "prc_ks_ucb": np.nan,
                "dev_response_mean": np.nan,
            }
        )
        for split, matrix in (("Dev", dev_matrix), ("Test", test_matrix)):
            summary = evaluate_prompt(matrix, prompt)
            results.append(
                {
                    "domain": config["domain"],
                    "model": config["model"],
                    "selector": "CVaR-72",
                    "selected_prompt": prompt,
                    "split": split,
                    **summary,
                }
            )

        audits.append(
            {
                "domain": config["domain"],
                "model": config["model"],
                "raw_path": str(raw_path),
                "dev_matrix_path": config["dev"],
                "test_matrix_path": config["test"],
                "raw_jsonl_rows": scores.attrs["jsonl_rows"],
                "long_score_rows": len(scores),
                "missing_metric_scores": scores.attrs["missing_metric_scores"],
                "min_losses_per_prompt": int(prompt_counts.min()),
                "max_losses_per_prompt": int(prompt_counts.max()),
                "n_seeds": scores["seed"].nunique(),
                "n_groups": scores["group"].nunique(),
                **audit,
            }
        )

    risks_df = pd.concat(all_risks, ignore_index=True)
    cell_risks_df = pd.concat(all_cell_risks, ignore_index=True)
    selections_df = pd.DataFrame.from_records(selections)
    results_df = pd.DataFrame.from_records(results)
    audits_df = pd.DataFrame.from_records(audits)
    wide_df = (
        results_df.assign(value=results_df.apply(format_triplet, axis=1))
        .pivot(
            index=["domain", "model", "selector", "selected_prompt"],
            columns="split",
            values="value",
        )
        .reset_index()
    )

    risks_df.to_csv(output / "prompt_risks.csv", index=False)
    cell_risks_df.to_csv(output / "cell_risks.csv", index=False)
    selections_df.to_csv(output / "selected_prompts.csv", index=False)
    results_df.to_csv(output / "results_long.csv", index=False)
    wide_df.to_csv(output / "results_wide.csv", index=False)
    audits_df.to_csv(output / "audit.csv", index=False)
    (output / "results.md").write_text(
        build_markdown_table(results_df),
        encoding="utf-8",
    )
    return {
        "risks": risks_df,
        "cell_risks": cell_risks_df,
        "selections": selections_df,
        "results": results_df,
        "wide": wide_df,
        "audits": audits_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="directory for CSV and Markdown results",
    )
    args = parser.parse_args()
    frames = run_experiment(args.output_dir)
    print(build_markdown_table(frames["results"]))


if __name__ == "__main__":
    main()
