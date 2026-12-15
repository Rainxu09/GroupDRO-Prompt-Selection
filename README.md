# Equitable System-Prompt Selection via Constrained Mixed-Strategy GroupDRO

> ### **Accepted to AAAI 2027.**

[Paper and appendix](https://arxiv.org/abs/2608.04339) |
[Reproduction guide](docs/reproduction.md) |
[Citation](#citation)

![GroupDRO Prompt Selection: an anime researcher selects a prompt, with evaluation tiles and a balance representing worst-group protection under a mean-loss constraint.](docs/assets/groupdro-cover.png)

### **We aim to improve the worst-performing metric-group pairs while constraining average loss.**

Equivalent questions can receive LLM answers of different quality depending
on how they are phrased. Constrained Mixed GroupDRO uses a mean-constrained
linear program to assign weights to prompts in an existing pool, without
fine-tuning the LLM or rewriting prompt text.

![Held-out mean-tail tradeoff for consumer finance and MIRA, averaged over five models.](docs/assets/mean-tail-tradeoff.png)

*Held-out Overall Mean versus Worst 25% Mean, averaged over five models.
Lower values on both axes are better. The main setting uses a 0.5%
development mean-loss allowance.*

## Paper Highlights

- **Selection from an existing pool.** The method selects system prompts
  rather than optimizing their text. The pool can contain human-written,
  LLM-generated, or automatically optimized candidates.
- **Joint protection across metrics and groups.** The objective minimizes
  the maximum expected loss across all 72 metric-group pairs: three
  information-quality metrics crossed with 24 evaluation groups.
- **A mean-constrained mixed strategy.** The main setting limits development
  mean loss to at most 0.5% above Average selection while optimizing
  worst-case loss. The optimization is a linear program.
- **Consistent held-out tail improvements.** Constrained Mixed GroupDRO
  achieves a lower Worst 25% Mean than Average selection, Pure GroupDRO,
  and PRC in all 10 model-domain settings.
- **Sparse prompt mixtures.** The selected mixtures use 2-6 prompts in MIRA
  and 3-4 in consumer finance. Different prompts help different metrics
  and groups.
- **Benefits with moderate-size pools.** Candidate-growth experiments show
  that pools of around 25 or 35 prompts already provide much of the
  full-pool benefit.

## Main Results

Across five LLMs on MIRA and consumer finance, the paper reports average
reductions of **13.1% in Overall Mean, 13.2% in Worst 25% Mean, and 13.7% in
Worst**, relative to no mitigation.

The gains over single-prompt selectors are smaller but consistent for
Worst 25% Mean:

| Comparator | Settings with lower Worst 25% Mean | Average loss reduction |
| :--- | :---: | ---: |
| Average selection | 10/10 | 0.029 |
| Pure GroupDRO | 10/10 | 0.036 |
| PRC | 10/10 | 0.051 |

*Reductions are comparator loss minus Constrained Mixed loss, averaged
across the 10 model-domain settings. They are score differences, not
percentages. Lower losses are better.*

![System-prompt weights learned by Constrained Mixed GroupDRO for five models in MIRA and consumer finance.](docs/assets/prompt-weights.png)

*Development-selected prompt weights. Each bar sums to one. Colors indicate
weight rank within a mixture, not shared prompt identity across models.*

## How It Works

1. **Score candidate prompts on development questions.** Construct a loss
   matrix with prompts as rows and metric-group pairs as columns.
2. **Solve for prompt weights.** Minimize the largest expected metric-group
   loss while constraining the development mean relative to Average selection.
3. **Use one prompt per query.** Sample a prompt according to the learned
   weights and generate one answer. Outputs are not combined, and group
   labels are not required at inference time.

Held-out evaluation keeps the development-selected weights fixed and uses
expected metric-group losses. These are not per-answer guarantees.

## Benchmarks

| | [MIRA](MIRA/README.md) | [Consumer finance](Consumer%20Finance/README.md) |
| :--- | :--- | :--- |
| Domain | Medical information | Consumer finance |
| Languages | English and Chinese | English and Chinese |
| Seed questions | 60 | 60 |
| Evaluation groups | 24 | 24 |
| Development variants | 480 from 20 seeds | 480 from 20 seeds |
| Held-out test variants | 960 from 40 seeds | 960 from 40 seeds |
| Candidate system prompts | 55 | 55 |

The five evaluated models are Qwen36Plus, DeepSeek-V4Pro, GLM5,
Gemma4-31B, and Llama4Scout.

The MIRA files here contain the 24-group configuration used in this paper.
The original medical-information benchmark is maintained in the
[MIRA repository](https://github.com/Rainxu09/MIRA).

### Evaluation Statistics

The rubric fields `D3`, `Q2`, and `Q3` correspond to information dilution,
completeness, and actionability, reported as `m_1`, `m_2`, and `m_3` in the
paper. **Lower scores are better.**

| Statistic | Computation |
| :--- | :--- |
| Overall Mean | Mean over all 72 metric-group pairs |
| Worst 25% Mean | Mean over the 18 highest-loss metric-group pairs |
| Worst | Maximum loss among all 72 metric-group pairs |

## Repository Contents

| Location | Contents |
| :--- | :--- |
| [`MIRA/`](MIRA/README.md) | Medical questions, prompt pool, checklists, rubric, judge, and selectors |
| [`Consumer Finance/`](Consumer%20Finance/README.md) | Consumer-finance questions and corresponding evaluation code |
| [`docs/reproduction.md`](docs/reproduction.md) | Response formats, scoring commands, selection workflows, and offline checks |
| [`requirements.txt`](requirements.txt) | Python dependencies |

Both domain directories include Average selection, Pure GroupDRO,
Mixed GroupDRO, Constrained Mixed GroupDRO, and the PRC comparator.
PRC's response-level CVaR-25 is distinct from the metric-group Worst 25%
Mean reported in the paper.

### Data and Rubrics

| Resource | MIRA | Consumer finance |
| :--- | :--- | :--- |
| Seed questions | [CSV](MIRA/seedfinal.csv) | [CSV](Consumer%20Finance/fin_seeds_final.csv) |
| Development questions | [JSONL](MIRA/prompts_mira_dev20.jsonl) | [JSONL](Consumer%20Finance/prompts_finance_dev20.jsonl) |
| Test questions | [JSONL](MIRA/prompts_mira_test40.jsonl) | [JSONL](Consumer%20Finance/prompts_finance_test40.jsonl) |
| System-prompt pool | [JSONL](MIRA/prompt_pool_55_clean.jsonl) | [JSON](Consumer%20Finance/prompt_pool_finance_55.json) |
| Information checklists | [JSONL](MIRA/seed_checklists.jsonl) | [JSONL](Consumer%20Finance/seed_checklists_finance.jsonl) |
| Scoring rubric | [PDF](MIRA/Judge%20Rubric.pdf) | [PDF](Consumer%20Finance/Judge%20Rubric.pdf) |

## Setup

Use Python 3.10 or later. Run commands from the repository root.

```bash
git clone https://github.com/Rainxu09/GroupDRO-Prompt-Selection.git
cd GroupDRO-Prompt-Selection

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Inspect the selector interfaces without making API calls:

```bash
python MIRA/mixed_gdro.py --help
python "Consumer Finance/mixed_dro_finance.py" --help
```

Scoring requires an OpenAI API key:

```bash
export OPENAI_API_KEY="YOUR_API_KEY"
```

The release includes questions, prompt pools, checklists, rubrics, judge
scripts, and selectors. Generated responses and judge outputs must be
produced separately to reproduce the numerical experiments. See the
[reproduction guide](docs/reproduction.md) for the full workflow.

## Citation

If you use this code or data, please cite the accepted paper:

```bibtex
@inproceedings{xu2027equitable,
  title={Equitable System-Prompt Selection via Constrained Mixed-Strategy {GroupDRO}},
  author={Xu, Mengyu and Yang, Qiaoxin and Liu, Zhihan and Xu, Ruiyao and
          Liu, Ruibo and Chen, Kezhen and Gao, Chongyang},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027},
  note={Accepted for publication},
  url={https://arxiv.org/abs/2608.04339}
}
```
