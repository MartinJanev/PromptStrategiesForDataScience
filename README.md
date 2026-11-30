# Prompting strategies for EDA and visualization

Which way of prompting makes AI chat models do a better exploratory data analysis (EDA)? Six AI models were given the same dataset description under three prompting strategies. Their code was run, they saw the results, and every conversation was graded against a reference analysis by an LLM judge.

## Design

**Dataset:** [Digital Insomnia: Screen Habits & Sleep](https://www.kaggle.com/datasets/beamhonor0911/digital-insomnia-screen-habits-sleep) (8,500 rows, 23 columns, CC BY-SA 4.0), in `digital-insomnia-screen-habits-sleep/` together with the script that generates it. The data contains six built-in traps a good analysis should catch: target leakage (`total_sleep_hours`), the order of the target classes, a 0.3% minority class, bedtimes that wrap around midnight, an ID column, and the fact that the data is simulated.

**Strategies** (`prompts/`):
- **A: zero-shot**: do the EDA.
- **B: explain before plot**: state the question and the reason before every chart.
- **C: questions + self-critique**: ask questions first, then critique your own plan.

**Models:** Claude Sonnet 5.5, Gemini 4 Hydrogen, DeepSeek-V3.1, GPT-6, Qwen3.7 Fast, Grok 4.5 Fast (exact versions and chat links in `results/runs_log.csv`). 6 models × 3 strategies = 18 conversations, plus strategy B repeated twice more for Claude and Gemini to check consistency: 22 conversations.

**Procedure:** each model got the data description (not the data). Its code was run on the real data; in step 2 it saw the printed output and figures and could change its decisions.

**Grading:** one LLM judge (Claude Opus 5.5) graded every conversation against `reference_eda.ipynb` (code and output), `prompts/reference_answer.md` and an answer key, on 6 decision points × 3 criteria (appropriateness, reasoning quality, correctness, 0–5) plus the 6 traps (0–2). The judge was blind to model and strategy (anonymous, shuffled conversations), got one fresh context per prompt, and had to copy a check code from the end of each conversation to prove it read everything. Everything was graded twice (pass 1 = the grades; pass 2 = consistency check).

## Results

Judge consistency (pass 1 vs pass 2, all 22 conversations): quadratic-weighted Cohen's kappa **0.88** (95% CI 0.86–0.90) for rubric scores, 69% identical and 99% within 1 point; **0.94** for traps.

Mean score (0–5) by strategy, 18 main conversations:

| Strategy | Pass 1 | Pass 2 | Traps caught in step 1 | Traps caught by end of step 2 |
|---|---|---|---|---|
| A: zero-shot | 2.96 | 3.10 | 47% | 69% |
| B: explain before plot | 3.30 | 3.31 | 53% | 64% |
| C: questions + self-critique | 3.32 | 3.20 | 58% | 72% |

- Zero-shot (A) scores lowest in both passes. B and C swap places between passes, so they cannot be told apart with this sample.
- Leakage was caught least under zero-shot; the synthetic nature of the data was almost never noticed.
- The model mattered more than the strategy: Claude scored 4.3–4.9, Qwen 1.9–2.1.

**Limitations:** the judge is from the same family as one graded model (Claude), which may favour it; the judge was not validated against a human grader; there are only 6 conversations per strategy.

## Repository

```
reference_eda.ipynb          reference analysis: the 5-point standard
prompt_strategies_eda.ipynb  the experiment: prompts, running the models' code, grading, reliability, analysis
prompts/                     strategy prompts, step-2 and fix messages, judge template, reference answer
runs/<model>_<strategy>/     each conversation: answers, code, printed output, figures
results/                     grades (grading.csv, traps.csv), both judge passes, reliability, runs log
results/ai_grading/          the exact judge prompts, its replies, and the key to the anonymous numbers
digital-insomnia-screen-habits-sleep/   dataset, generator script, dataset README
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Run `reference_eda.ipynb` top to bottom. In `prompt_strategies_eda.ipynb`, run sections 0–3 and then 5–7; section 4 re-runs the models' code and is only needed for new conversations.
