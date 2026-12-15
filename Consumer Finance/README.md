# Consumer-Finance Code and Data Supplement

This directory contains the consumer-finance inputs and code used for system-prompt evaluation and group-robust system-prompt selection.

## Contents

- `Judge Rubric.pdf`: Scoring rubric used for response evaluation.
- `fin_seeds_final.csv`: The 60 original consumer-finance seed questions and their metadata.
- `prompt_pool_finance_55.json`: Pool of 55 candidate system prompts.
- `prompts_finance_dev20.jsonl`: Development questions from 20 seed questions across 24 evaluation groups.
- `prompts_finance_test40.jsonl`: Held-out questions from 40 seed questions across 24 evaluation groups.
- `seed_checklists_finance.jsonl`: Seed-specific required information and actionability checklists.
- `judge_finance.py`: Consumer-finance LLM-judge implementation.
- `mixed_dro_finance.py`: Average selection, Pure GroupDRO, and unconstrained Mixed GroupDRO from judge scores.
- `constrained_mixed_gdro.py`: Constrained Mixed GroupDRO linear-program implementation used in the main experiments.
- `prc_cvar25_baseline.py`: Prompt Risk Control baseline using a Bonferroni-corrected one-sided KS upper bound on response-level CVaR at 25%.

Each row in the development and test files contains the question variant and its evaluation-group metadata.

## Evaluation Metrics

The code uses the following field names:

- `D3`: information dilution (`m_1` in the paper)
- `Q2`: completeness (`m_2` in the paper)
- `Q3`: actionability (`m_3` in the paper)

Lower scores are better.

## Environment

Python 3.10 or later is recommended. The main dependencies are:

```bash
pip install openai numpy pandas scipy matplotlib
```
