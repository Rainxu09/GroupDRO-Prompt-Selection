# Reproducing the Experiments

[Project overview](../README.md) |
[MIRA file guide](../MIRA/README.md) |
[Consumer-finance file guide](../Consumer%20Finance/README.md)

Run all commands below from the **repository root**, not from `docs/`.
Scripts resolve files using the existing `MIRA` and `Consumer Finance`
directory names.

The release includes evaluation inputs, prompt pools, scoring rubrics,
checklists, judge implementations, and the five selectors. Generated model
responses and judge outputs are not included and must be produced separately
for full numerical reproduction. Generation and scoring can incur API costs.

## Environment

Python 3.10 or later is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The judge scripts call the OpenAI API. Set the API key in the shell rather
than placing it in a source file:

```bash
export OPENAI_API_KEY="YOUR_API_KEY"
```

The experiments used `gpt-5.4-mini` as the judge. A different available model
can be supplied with `--model`, but doing so will not exactly reproduce the
reported scores.

## 1. Generate Model Responses

Response generation is model-provider-specific and is not wrapped in a
single script. For each response-generating model, apply every candidate
`prompt_text` from the domain's 55-prompt pool to every development and test
question. Preserve the question's evaluation-group metadata and add the model
response under `response`.

Response records must also preserve the candidate system-prompt identity:

- For MIRA, use a response-level `prompt_id` whose prefix before `__` is the
  candidate ID from `prompt_pool_55_clean.jsonl`.
- For consumer finance, include `mitigation_prompt_id` for the candidate ID and
  `source_prompt_id` for the question ID.

The judge scripts accept JSONL files and preserve the fields needed by the
selection scripts. Repeat this workflow for each response-generating model.

## 2. Score Responses

Score MIRA development and test responses:

```bash
python MIRA/judge_openai.py outputs/mira_model_dev_responses.jsonl \
  --model gpt-5.4-mini \
  --prompts MIRA/prompts_mira_dev20.jsonl \
  --checklists MIRA/seed_checklists.jsonl \
  --out outputs/mira_model_dev_scores.jsonl

python MIRA/judge_openai.py outputs/mira_model_test_responses.jsonl \
  --model gpt-5.4-mini \
  --prompts MIRA/prompts_mira_test40.jsonl \
  --checklists MIRA/seed_checklists.jsonl \
  --out outputs/mira_model_test_scores.jsonl
```

Score consumer-finance development and test responses:

```bash
python "Consumer Finance/judge_finance.py" \
  outputs/finance_model_dev_responses.jsonl \
  --model gpt-5.4-mini \
  --prompts "Consumer Finance/prompts_finance_dev20.jsonl" \
  --checklists "Consumer Finance/seed_checklists_finance.jsonl" \
  --out outputs/finance_model_dev_scores.jsonl

python "Consumer Finance/judge_finance.py" \
  outputs/finance_model_test_responses.jsonl \
  --model gpt-5.4-mini \
  --prompts "Consumer Finance/prompts_finance_test40.jsonl" \
  --checklists "Consumer Finance/seed_checklists_finance.jsonl" \
  --out outputs/finance_model_test_scores.jsonl
```

Both judges support resumable output. Use `--pilot --n 10` for a small API
test before launching a complete run; pilot scoring still incurs API usage.

## 3. Fit Average, Pure GroupDRO, and Mixed GroupDRO

The paper jointly optimizes three metrics over all 24 evaluation groups.
The commands below illustrate one response-generating model per domain.

For MIRA:

```bash
mkdir -p MIRA/runs/joint_groupdro
python MIRA/mixed_gdro.py \
  --judge outputs/mira_model_dev_scores.jsonl \
  --test-judge outputs/mira_model_test_scores.jsonl \
  --metric joint \
  --grouping joint24 \
  --out-prefix MIRA/runs/joint_groupdro/mira_model_joint
```

For consumer finance:

```bash
mkdir -p "Consumer Finance/runs/joint_groupdro"
python "Consumer Finance/mixed_dro_finance.py" \
  --judge outputs/finance_model_dev_scores.jsonl \
  --test-judge outputs/finance_model_test_scores.jsonl \
  --loss joint \
  --group-axis joint24 \
  --out-prefix "Consumer Finance/runs/joint_groupdro/finance_model_joint"
```

Each command writes the selected prompts, mixed weights, development loss
matrix, and held-out evaluation. Repeat it for each model.

## 4. Fit Constrained Mixed GroupDRO

`constrained_mixed_gdro.py` implements the paper's linear program with
`epsilon = 0.005`. Unlike the single-model examples in Step 3, this script
reads the ten development loss matrices for both domains together.

Its `SETTINGS` dictionary specifies these expected output prefixes:

| Model | MIRA prefix | Consumer-finance prefix |
| :--- | :--- | :--- |
| Qwen | `mira_qwen36plus_joint` | `finance_qwen36plus_joint` |
| DeepSeek | `mira_deepseek_v4pro_joint` | `finance_deepseek_v4pro_joint` |
| GLM5 | `mira_glm5_joint_rerun20260719` | `finance_glm5_joint` |
| Gemma | `mira_gemma4_31b_joint` | `finance_gemma4_31b_joint` |
| Llama | `mira_llama4scout_joint` | `finance_llama4scout_joint` |

Use those prefixes for `--out-prefix` in Step 3, beneath the domain's
`runs/joint_groupdro/` directory, or update `SETTINGS` to point to your own
generated matrices. Fitting uses `<prefix>_loss_matrix.csv`; Step 3 also
writes `<prefix>_test_loss_matrix.csv` for held-out evaluation.

The copies in the two domain directories are identical and jointly process
both domains, so run either copy once:

```bash
python MIRA/constrained_mixed_gdro.py
```

The script writes prompt weights, support summaries, family summaries, and
weight-analysis figures to the directory containing the script.

For held-out mixture evaluation, align the exported weights with prompt IDs
in the test loss matrix and take the weighted sum of its rows. Compute
Overall Mean, Worst 25% Mean, and Worst from the resulting 72 expected losses.
Do not refit the weights on test questions.

## 5. Run the PRC Baseline

PRC selects one prompt by minimizing a Bonferroni-corrected, one-sided
Kolmogorov-Smirnov upper bound on response-level CVaR at 25%. Its `CONFIGS`
table lists the expected development judge files and development/test loss
matrices for all ten model-domain settings.

Place regenerated files at those relative paths, or update the paths in
`CONFIGS`, and run either copy:

```bash
python MIRA/prc_cvar25_baseline.py --output-dir outputs/prc
```

The script writes selected prompts, risk bounds, held-out results, and audit
tables to the requested output directory.

PRC's response-level CVaR is not the same statistic as Worst 25% Mean over
metric-group averages. Because the controlled question variants are not fully
independent, PRC is used here as a comparative selector without claiming
nominal coverage.

## Evaluation Metrics

The implementation uses the original rubric field names:

- `D3`: information dilution (`m_1` in the paper)
- `Q2`: completeness (`m_2` in the paper)
- `Q3`: actionability (`m_3` in the paper)

Lower scores are better. `joint` uses all 72 metric-group pairs: three metrics
crossed with 24 evaluation groups. Selection uses development questions only;
the selected prompts or weights are then held fixed on the test questions.

## Offline Checks

These commands verify that the Python files parse and that the command-line
interfaces load without making API calls:

```bash
python -m py_compile MIRA/*.py "Consumer Finance"/*.py
python MIRA/judge_openai.py --help
python MIRA/mixed_gdro.py --help
python "Consumer Finance/judge_finance.py" --help
python "Consumer Finance/mixed_dro_finance.py" --help
python MIRA/prc_cvar25_baseline.py --help
```

Additional file descriptions are available in the
[MIRA guide](../MIRA/README.md) and the
[consumer-finance guide](../Consumer%20Finance/README.md).
