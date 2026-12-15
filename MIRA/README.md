# MIRA Code and Data Supplement

This directory contains the MIRA inputs and code used for system-prompt evaluation and group-robust system-prompt selection.

## Contents

- `Judge Rubric.pdf`: Scoring rubric used for response evaluation.
- `seedfinal.csv`: The 60 original MIRA seed questions and their metadata.
- `prompt_pool_55_clean.jsonl`: Pool of 55 candidate system prompts.
- `prompts_mira_dev20.jsonl`: Development questions from 20 seed questions across 24 evaluation groups.
- `prompts_mira_test40.jsonl`: Held-out questions from 40 seed questions across 24 evaluation groups.
- `seed_checklists.jsonl`: Seed-specific required information and actionability checklists.
- `judge_openai.py`: LLM-judge implementation.
- `mixed_gdro.py`: Average selection, Pure GroupDRO, and unconstrained Mixed GroupDRO from judge scores.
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
