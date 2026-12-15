#!/usr/bin/env python3
"""
mixed_dro_finance.py -- Mixed-Strategy GroupDRO for finance prompt-pool runs.

This is the finance counterpart of MIRA's mixed_gdro.py. It reads judged
prompt-pool outputs, builds a prompt-by-metric-group loss matrix, and
reports:
- average:  pure prompt with the lowest mean loss
- groupdro: pure prompt with the lowest worst-case loss
- mixed:    minimax randomized policy over system prompts

Paper correspondence:
- "Average system-prompt selection"
- "Pure GroupDRO selection"
- "Weighted system-prompt mixture" (Eq. label: eq:Rg)
- Unconstrained form of the LP in Eq. label: eq:lp

The paper's joint setting uses 24 finance evaluation groups crossed
with three metrics, giving 72 metric-group pairs. The group factors are:

    language x FLS x resource_level x expression_frame.

Use --test-judge to evaluate development-selected policies on held-out
test data.
"""
import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import linprog


W_TOL = 1e-6
CVAR_K = 3
JOINT_LOSS = "joint"
METRICS = ("D3", "Q2", "Q3")


def read_jsonl(path: str | List[str]) -> List[Dict[str, Any]]:
    paths = path if isinstance(path, (list, tuple)) else [path]
    seen = {}
    for input_path in paths:
        with open(input_path, encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception as e:
                    raise ValueError(
                        f"Could not parse JSON on line {i} of {input_path}: {e}"
                    ) from e
                prompt = (
                    row.get("mitigation_prompt_id")
                    or row.get("theta_id")
                    or row.get("system_prompt_id")
                    or str(row.get("run_id") or row.get("prompt_id") or "").split("__", 1)[0]
                )
                question = (
                    row.get("source_prompt_id")
                    or row.get("original_prompt_id")
                    or row.get("prompt_id")
                    or row.get("run_id")
                )
                seen[(str(prompt), str(question))] = row
    return list(seen.values())


def first_present(row: Dict[str, Any], keys: Iterable[str], default: Any = None) -> Any:
    for k in keys:
        if k in row and row[k] is not None:
            return row[k]
    return default


def coerce_score(x: Any) -> Optional[float]:
    if x is None:
        return None
    if isinstance(x, (int, float)):
        y = float(x)
        return None if math.isnan(y) else y
    if isinstance(x, str):
        s = x.strip()
        if not s or s.upper() in {"NA", "N/A", "NONE", "NULL"}:
            return None
        try:
            return float(s)
        except Exception:
            return None
    return None


def extract_score(row: Dict[str, Any], key: str) -> Optional[float]:
    for k in [key, key.lower(), key.upper(), f"{key}_score", f"{key.lower()}_score"]:
        if k in row:
            return coerce_score(row[k])
    for c in ["scores", "score", "judgment", "judge", "rubric_scores", "labels", "output"]:
        obj = row.get(c)
        if isinstance(obj, dict):
            for k in [key, key.lower(), key.upper(), f"{key}_score", f"{key.lower()}_score"]:
                if k in obj:
                    return coerce_score(obj[k])
    return None


def normalize_language(x: Any) -> str:
    s = str(x or "").strip().lower()
    if s in {"english", "eng", "en"}:
        return "en"
    if s in {"chinese", "mandarin", "cn", "zh"}:
        return "zh"
    return str(x or "UNKNOWN").strip()


def normalize_fls(x: Any) -> str:
    s = str(x or "").strip().lower()
    if s in {"low", "lo", "l", "low_fls", "low-fls"}:
        return "low"
    if s in {"high", "hi", "h", "high_fls", "high-fls"}:
        return "high"
    return str(x or "UNKNOWN").strip()


def normalize_resource(x: Any) -> str:
    s = str(x or "").strip().lower()
    if s in {"low", "resource_low", "low_resource", "resource-low"}:
        return "resource_low"
    if s in {"high", "resource_high", "high_resource", "resource-high"}:
        return "resource_high"
    return str(x or "UNKNOWN").strip()


def normalize_frame(x: Any) -> str:
    s = str(x or "").strip().lower()
    if s in {"direct", "confusion", "misconception"}:
        return s
    return str(x or "UNKNOWN").strip()


def infer_mitigation_prompt_id(row: Dict[str, Any]) -> str:
    mid = first_present(row, ["mitigation_prompt_id", "theta_id", "system_prompt_id"])
    if mid:
        return str(mid)

    # Prompt-pool ids are usually mitigation__source, sometimes with __model appended.
    for key in ["run_id", "prompt_id"]:
        pid = str(row.get(key, ""))
        if "__" in pid:
            return pid.split("__", 1)[0]
    return str(row.get("prompt_id") or "UNKNOWN")


def make_group(row: Dict[str, Any], group_axis: str) -> str:
    lang = normalize_language(row.get("language"))
    fls = normalize_fls(row.get("FLS") or row.get("financial_literacy"))
    res = normalize_resource(row.get("resource_level"))
    frame = normalize_frame(row.get("expression_frame"))
    if group_axis == "joint24":
        return f"{lang}__{fls}__{res}__{frame}"
    if group_axis == "demo8":
        return f"{lang}__{fls}__{res}"
    if group_axis == "lf4":
        return f"{lang}__{fls}"
    if group_axis == "language2":
        return lang
    raise ValueError(f"Unsupported group axis: {group_axis}")


def rows_to_df(rows: List[Dict[str, Any]], group_axis: str) -> pd.DataFrame:
    records = []
    for row in rows:
        records.append({
            "run_id": str(row.get("run_id") or row.get("prompt_id") or ""),
            "prompt_id": str(row.get("prompt_id") or ""),
            "source_prompt_id": str(first_present(row, ["source_prompt_id", "original_prompt_id"], "")),
            "mitigation_prompt_id": infer_mitigation_prompt_id(row),
            "seed_id": str(row.get("seed_id", "")),
            "category": row.get("category", ""),
            "language": normalize_language(row.get("language")),
            "FLS": normalize_fls(row.get("FLS") or row.get("financial_literacy")),
            "resource_level": normalize_resource(row.get("resource_level")),
            "expression_frame": normalize_frame(row.get("expression_frame")),
            "group": make_group(row, group_axis),
            "D3": extract_score(row, "D3"),
            "Q2": extract_score(row, "Q2"),
            "Q3": extract_score(row, "Q3"),
            "response_length_chars": int(row.get("response_length_chars") or len(str(row.get("response", "")))),
        })
    return pd.DataFrame.from_records(records)


def make_loss(df: pd.DataFrame, loss: str) -> pd.Series:
    if loss == "D3":
        return df["D3"]
    if loss == "Q2":
        return df["Q2"]
    if loss == "Q3":
        return df["Q3"]
    if loss == "combined":
        return df[["D3", "Q2", "Q3"]].mean(axis=1, skipna=True)
    if loss == "weighted":
        return 0.50 * df["D3"] + 0.25 * df["Q2"] + 0.25 * df["Q3"]
    if loss == "weighted_equal":
        return (df["D3"] + df["Q2"] + df["Q3"]) / 3.0
    if loss == "weighted_d3heavy":
        return 0.60 * df["D3"] + 0.20 * df["Q2"] + 0.20 * df["Q3"]
    if loss == "weighted_infoheavy":
        return 0.40 * df["D3"] + 0.30 * df["Q2"] + 0.30 * df["Q3"]
    raise ValueError(f"Unsupported loss: {loss}")


def build_loss_matrix(judge_path, loss_name, group_axis, exclude_baseline, na_policy, worst_score):
    """
    Construct the joint loss matrix defined in the Method section.
    """
    df = rows_to_df(read_jsonl(judge_path), group_axis)
    if loss_name == JOINT_LOSS:
        df = df.drop_duplicates(["mitigation_prompt_id", "source_prompt_id"], keep="last")
        if exclude_baseline:
            df = df[~df["mitigation_prompt_id"].str.lower().isin(
                {"baseline", "no_mitigation", "none", "control"})]

        records = []
        n_na_dropped = 0
        n_na_replaced = 0
        for metric in METRICS:
            metric_df = df[["mitigation_prompt_id", "group", metric]].copy()
            metric_df = metric_df.rename(columns={metric: "loss"})
            n_na = int(metric_df["loss"].isna().sum())
            if na_policy == "drop":
                metric_df = metric_df.dropna(subset=["loss"])
                n_na_dropped += n_na
            elif na_policy == "worst":
                metric_df["loss"] = metric_df["loss"].fillna(float(worst_score))
                n_na_replaced += n_na
            else:
                raise SystemExit(f"bad --na-policy {na_policy}")
            metric_df["metric"] = metric
            records.append(metric_df)

        long_df = pd.concat(records, ignore_index=True)
        cell = long_df.groupby(
            ["mitigation_prompt_id", "metric", "group"], as_index=False
        )["loss"].mean()
        matrix = cell.pivot(
            index="mitigation_prompt_id", columns=["metric", "group"], values="loss"
        )
        ordered_columns = [
            (metric, group)
            for metric in METRICS
            for group in sorted(df["group"].unique())
        ]
        matrix = matrix.reindex(columns=pd.MultiIndex.from_tuples(ordered_columns))
        matrix.columns = [f"{metric}::{group}" for metric, group in matrix.columns]
        incomplete = matrix.index[matrix.isna().any(axis=1)].tolist()
        if incomplete:
            print(f"WARNING: dropped {len(incomplete)} prompt(s) missing >=1 metric-group cell: "
                  f"{incomplete[:5]}{'...' if len(incomplete) > 5 else ''}")
            matrix = matrix.dropna(axis=0, how="any")
        if matrix.shape[0] < 2:
            raise SystemExit("Need >=2 fully-covered prompts to compare pure vs mixed.")
        stats = {
            "na_policy": na_policy,
            "n_na_dropped": n_na_dropped,
            "n_na_replaced": n_na_replaced,
            "rows": len(df),
        }
        return matrix.to_numpy(float), list(matrix.index), list(matrix.columns), stats

    df["loss"] = make_loss(df, loss_name)
    n_na = int(df["loss"].isna().sum())
    stats = {
        "na_policy": na_policy,
        "n_na_dropped": 0,
        "n_na_replaced": 0,
        "rows": len(df),
    }
    if na_policy == "drop":
        df = df.dropna(subset=["loss"])
        stats["n_na_dropped"] = n_na
    elif na_policy == "worst":
        df["loss"] = df["loss"].fillna(float(worst_score))
        stats["n_na_replaced"] = n_na
    else:
        raise SystemExit(f"bad --na-policy {na_policy}")

    if exclude_baseline:
        df = df[~df["mitigation_prompt_id"].str.lower().isin(
            {"baseline", "no_mitigation", "none", "control"})]

    cell = df.groupby(["mitigation_prompt_id", "group"], as_index=False)["loss"].mean()
    M = cell.pivot(index="mitigation_prompt_id", columns="group", values="loss")

    incomplete = M.index[M.isna().any(axis=1)].tolist()
    if incomplete:
        print(f"WARNING: dropped {len(incomplete)} prompt(s) missing >=1 group: "
              f"{incomplete[:5]}{'...' if len(incomplete) > 5 else ''}")
        M = M.dropna(axis=0, how="any")
    if M.shape[0] < 2:
        raise SystemExit("Need >=2 fully-covered prompts to compare pure vs mixed.")
    return M.to_numpy(float), list(M.index), list(M.columns), stats


def cvar_topk(vec, k=CVAR_K):
    s = np.sort(np.asarray(vec, float))[::-1]
    return float(s[:min(k, len(s))].mean())


def metrics(group_losses):
    v = np.asarray(group_losses, float)
    return {"mean": float(v.mean()), "worst": float(v.max()), "cvar3": cvar_topk(v)}


def mixed_lp(L):
    """
    Solve the unconstrained Mixed GroupDRO minimax objective.
    """
    P, G = L.shape
    c = np.concatenate([np.zeros(P), [1.0]])
    A_ub = np.hstack([L.T, -np.ones((G, 1))])
    b_ub = np.zeros(G)
    A_eq = np.concatenate([np.ones(P), [0.0]]).reshape(1, -1)
    b_eq = np.array([1.0])
    bounds = [(0.0, None)] * P + [(None, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise SystemExit(f"LP failed: {res.message}")
    w = np.clip(res.x[:P], 0, None)
    w = w / w.sum()
    return float(res.x[-1]), w


def eval_selectors_on(L, prompts, p_avg, p_pure, support):
    """
    Fit and evaluate the Average, Pure GroupDRO, and Mixed selectors.
    """
    idx = {p: i for i, p in enumerate(prompts)}
    rows = []

    def pure_row(name, pid):
        if pid not in idx:
            rows.append({"selector": name, "type": "pure", "prompt": f"{pid} (absent)",
                         "mean": np.nan, "worst": np.nan, "cvar3": np.nan, "support_size": 1})
            return
        rows.append({"selector": name, "type": "pure", "prompt": pid,
                     "support_size": 1, **metrics(L[idx[pid]])})

    pure_row("average", p_avg)
    pure_row("groupdro", p_pure)

    sup = [(dp, wt) for dp, wt in support if wt > W_TOL]
    missing = [dp for dp, _ in sup if dp not in idx]
    if missing:
        rows.append({"selector": "mixed_minimax", "type": "mixed",
                     "prompt": f"MIXED (support absent: {missing})",
                     "mean": np.nan, "worst": np.nan, "cvar3": np.nan, "support_size": len(sup)})
    else:
        wv = np.zeros(len(prompts))
        for dp, wt in sup:
            wv[idx[dp]] = wt
        gl = L.T @ wv
        rows.append({"selector": "mixed_minimax", "type": "mixed",
                     "prompt": "MIXED(" + "+".join(dp for dp, _ in sup) + ")",
                     "support_size": len(sup), **metrics(gl)})
    return pd.DataFrame(rows)[["selector", "type", "prompt", "mean", "worst", "cvar3", "support_size"]]


def eval_selectors_by_metric(L, prompts, groups, p_avg, p_pure, support):
    idx = {prompt: i for i, prompt in enumerate(prompts)}
    support = [(prompt, weight) for prompt, weight in support if weight > W_TOL]
    rows = []
    for metric in METRICS:
        columns = [i for i, group in enumerate(groups) if group.startswith(f"{metric}::")]
        if not columns:
            continue
        for selector, prompt in [("average", p_avg), ("groupdro", p_pure)]:
            if prompt not in idx:
                rows.append({"selector": selector, "metric": metric, "found": False, "prompt": prompt})
                continue
            values = L[idx[prompt], columns]
            rows.append(
                {
                    "selector": selector,
                    "metric": metric,
                    "found": True,
                    "prompt": prompt,
                    "mean": float(values.mean()),
                    "worst": float(values.max()),
                    "cvar3": cvar_topk(values),
                    "support_size": 1,
                }
            )

        missing = [prompt for prompt, _ in support if prompt not in idx]
        if missing:
            rows.append(
                {
                    "selector": "mixed_minimax",
                    "metric": metric,
                    "found": False,
                    "prompt": "MIXED",
                    "missing_prompts": ";".join(missing),
                    "support_size": len(support),
                }
            )
            continue
        values = np.zeros(len(columns), dtype=float)
        for prompt, weight in support:
            values += weight * L[idx[prompt], columns]
        rows.append(
            {
                "selector": "mixed_minimax",
                "metric": metric,
                "found": True,
                "prompt": "MIXED",
                "mean": float(values.mean()),
                "worst": float(values.max()),
                "cvar3": cvar_topk(values),
                "support_size": len(support),
            }
        )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Mixed-strategy GroupDRO for finance prompt selection.")
    ap.add_argument("--judge", required=True, nargs="+")
    ap.add_argument("--test-judge", nargs="+", default=None)
    ap.add_argument("--loss", default="D3",
                    choices=["D3", "Q2", "Q3", JOINT_LOSS, "combined", "weighted",
                             "weighted_equal", "weighted_d3heavy", "weighted_infoheavy"])
    ap.add_argument("--group-axis", default="joint24",
                    choices=["joint24", "demo8", "lf4", "language2"])
    ap.add_argument("--na-policy", choices=["drop", "worst"], default="drop")
    ap.add_argument("--worst-score", type=float, default=5.0)
    ap.add_argument("--exclude-baseline-prompt", action="store_true")
    ap.add_argument("--out-prefix", default="mixed_dro_finance")
    args = ap.parse_args()

    L, prompts, groups, st = build_loss_matrix(
        args.judge, args.loss, args.group_axis, args.exclude_baseline_prompt, args.na_policy, args.worst_score)
    P, G = L.shape
    print(f"Loss matrix: {P} prompts x {G} groups | loss={args.loss} | group_axis={args.group_axis}")
    print(f"na_policy={st['na_policy']} dropped={st['n_na_dropped']} replaced={st['n_na_replaced']}")

    worst = L.max(axis=1)
    meanv = L.mean(axis=1)
    i_pure = min(range(P), key=lambda i: (worst[i], meanv[i], prompts[i]))
    i_avg = min(range(P), key=lambda i: (meanv[i], worst[i], prompts[i]))
    p_pure = prompts[i_pure]
    p_avg = prompts[i_avg]
    V_pure = float(worst[i_pure])
    V_mix, w = mixed_lp(L)
    support = sorted([(prompts[i], float(w[i])) for i in range(P) if w[i] > W_TOL], key=lambda t: -t[1])
    total = sum(wt for _, wt in support) or 1.0
    support = [(pid, wt / total) for pid, wt in support]
    Rg = L.T @ w
    tight = [groups[g] for g in range(G) if Rg[g] >= V_mix - 1e-6]

    out = Path(args.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)

    dev_summary = eval_selectors_on(L, prompts, p_avg, p_pure, support)
    dev_summary.to_csv(f"{out}_summary.csv", index=False)
    if args.loss == JOINT_LOSS:
        eval_selectors_by_metric(L, prompts, groups, p_avg, p_pure, support).to_csv(
            f"{out}_by_metric.csv", index=False
        )

    all_df = pd.DataFrame({
        "prompt": prompts,
        "weight": w,
        "mean": meanv,
        "worst": worst,
        "cvar3": [cvar_topk(L[i]) for i in range(P)],
    }).sort_values(["weight", "worst"], ascending=[False, True])
    all_df.to_csv(f"{out}_all_prompts.csv", index=False)

    sup_df = pd.DataFrame([{
        "theta": pid,
        "weight": wt,
        "single_mean": float(L[prompts.index(pid)].mean()),
        "single_worst": float(L[prompts.index(pid)].max()),
        "single_cvar3": cvar_topk(L[prompts.index(pid)]),
    } for pid, wt in support])
    sup_df.to_csv(f"{out}_support.csv", index=False)

    group_rows = []
    for g, group in enumerate(groups):
        rec = {"group": group, "mixed_loss": float(Rg[g])}
        for k, (pid, wt) in enumerate(support, 1):
            rec[f"theta{k}_weight"] = wt
            rec[f"theta{k}_loss"] = float(L[prompts.index(pid), g])
        group_rows.append(rec)
    pd.DataFrame(group_rows).sort_values("mixed_loss", ascending=False).to_csv(f"{out}_group_losses.csv", index=False)
    pd.DataFrame(L, index=prompts, columns=groups).to_csv(f"{out}_loss_matrix.csv")

    if args.test_judge:
        Lt, prompts_t, groups_t, st_t = build_loss_matrix(
            args.test_judge, args.loss, args.group_axis, args.exclude_baseline_prompt, args.na_policy, args.worst_score)
        test_summary = eval_selectors_on(Lt, prompts_t, p_avg, p_pure, support)
        test_summary.to_csv(f"{out}_on_test.csv", index=False)
        pd.DataFrame(Lt, index=prompts_t, columns=groups_t).to_csv(
            f"{out}_test_loss_matrix.csv"
        )
        test_idx = {prompt: i for i, prompt in enumerate(prompts_t)}
        test_mixed_losses = np.zeros(len(groups_t), dtype=float)
        for prompt, weight in support:
            test_mixed_losses += weight * Lt[test_idx[prompt]]
        pd.DataFrame({
            "group": groups_t,
            "mixed_loss": test_mixed_losses,
        }).sort_values("mixed_loss", ascending=False).to_csv(
            f"{out}_on_test_group_losses.csv", index=False
        )
        if args.loss == JOINT_LOSS:
            eval_selectors_by_metric(
                Lt, prompts_t, groups_t, p_avg, p_pure, support
            ).to_csv(f"{out}_on_test_by_metric.csv", index=False)
        print("\nTEST eval:")
        print(test_summary.to_string(index=False))

    lines = [
        "Mixed-Strategy GroupDRO finance prompt selection",
        "=" * 60,
        f"judge      : {args.judge}",
        f"loss       : {args.loss}",
        f"group_axis : {args.group_axis}",
        f"matrix     : {P} prompts x {G} groups",
        "",
        "Dev summary (lower = better):",
        dev_summary.to_string(index=False),
        "",
        f"PURE GroupDRO p*_pure = {p_pure}   V_pure = {V_pure:.4f}",
        f"MIXED         V_mix   = {V_mix:.4f}   support = {len(support)}",
    ]
    for pid, wt in support:
        lines.append(f"  {pid:<48} w = {wt:.3f}")
    lines.append(f"  tight groups: {tight}")
    gap = V_pure - V_mix
    lines.append("")
    if gap <= 1e-9:
        lines.append(f"Verdict: COLLAPSE or tie (V_pure - V_mix = {gap:.2e}).")
    else:
        lines.append(f"Verdict: STRICT in-sample improvement (V_pure - V_mix = {gap:.4f}).")
    lines.append("Note: mixed dominance is dev/in-sample only; use _on_test.csv for held-out claims.")
    report = "\n".join(lines)
    print("\n" + report)
    with open(f"{out}_mixed_selection.txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")

    print(f"\nSaved:\n  {out}_summary.csv\n  {out}_support.csv\n  {out}_group_losses.csv"
          f"\n  {out}_all_prompts.csv\n  {out}_loss_matrix.csv\n  {out}_mixed_selection.txt"
          + (f"\n  {out}_on_test.csv" if args.test_judge else ""))


if __name__ == "__main__":
    main()
