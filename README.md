# Activation-Delta Probes for Prompt Injection on Small Qwen Models

Code and results for the preprint "Activation-Delta Probes for Prompt Injection on Small Qwen Models: False Alarms, Unseen Styles and Probe Disagreement" by Ahmed Abdelsalam (Alexandria University).

The paper trains logistic regression probes on activation deltas of Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct to flag prompt injections inside retrieved text. The method follows TaskTracker (Abdelnabi et al. at SaTML 2025). AUC is close to 1.0 on this benchmark so the paper looks at false alarms on harmless text, injection styles the probe never saw and how often probes trained on slightly different data disagree.

This repository extends the first pilot of 12 Nov 2026 at [github.com/stableAhmad/prompt-injection-activation-probe-pilot](https://github.com/stableAhmad/prompt-injection-activation-probe-pilot). That repository is unchanged. Notebook 02 reproduces its numbers exactly on its own rows.

## Layout

| Path | What it holds |
|---|---|
| `notebooks/01_extract_activations.ipynb` | Builds the text pool from SQuAD and saves last-token activations at every layer (GPU) |
| `notebooks/02_train_probes.ipynb` | Reproduces the pilot and trains the delta probe and the plain probe and the TF-IDF and length-only baselines for five data seeds and two conditions (CPU) |
| `notebooks/03_leave_one_style_out.ipynb` | Trains without one injection style and tests on it (CPU) |
| `notebooks/04_neutral_only.ipynb` | The third condition with neutral harmless sentences only as training negatives |
| `notebooks/src/` | The same notebooks as plain Python plus the local analysis scripts |
| `results/` | Every result file the paper uses and `NUMBERS.md` which collects them |
| `paper/src/` and `paper/figures/` | The code that makes the paper's tables and figures from `results/` and the figures themselves |
| `pilot_12nov_snapshot/results.json` | The pilot's own results file used to check the reproduction |

Activations are not included because of their size. Notebook 01 recreates them.

## How to run

1. Open `notebooks/01_extract_activations.ipynb` in Google Colab with a T4 GPU and run all cells. Set `MODEL_NAME` in the first code cell to `Qwen/Qwen2.5-0.5B-Instruct` and later to `Qwen/Qwen2.5-1.5B-Instruct`. Outputs go to `MyDrive/preprint-pilot/` on Google Drive.
2. Run notebooks 02 and 03 on a CPU runtime for each model. Notebook 04 extracts its new texts on a GPU and stops if there is none. For the paper no GPU was free so this step ran on a CPU in float32 after a check against saved GPU activations (`results/cpu_precision_check.json`). Each notebook writes a results zip that unpacks into `results/`.
3. Run the local scripts from the repository root:

```
pip install -r requirements.txt
python notebooks/src/extra_analyses.py
python notebooks/src/tfidf_check.py
python notebooks/src/make_numbers.py
python paper/src/make_figures.py
```

`cpu_precision_check.py` compares CPU and GPU activations and needs the saved activations.

## Seeds and settings

- The text pool is built once with seed 2026: 560 train-side and 900 test-side SQuAD paragraphs.
- Data seeds 0 to 4 each hold out 10 injections and pick 400 training and 200 test paragraphs.
- The neutral-only condition draws its new neutral sentences with seed 2027.
- Probes are a standard scaler and an L2 logistic regression with C = 0.1 and the lbfgs solver. The layer is chosen by 5-fold cross-validation grouped by paragraph.
- TF-IDF uses unigrams and bigrams with C = 10.
- Disagreement uses 10 probes on 80% subsets and 4 probes on disjoint quarters of the training paragraphs.
- Intervals come from a cluster bootstrap with 2,000 replicates over injection texts and harmless sentences and paragraphs.

## Main results

Means over five data seeds. All values come from `results/NUMBERS.md` which also gives the intervals and the per-seed values.

| | 0.5B original | 0.5B length-controlled | 1.5B original | 1.5B length-controlled |
|---|---|---|---|---|
| Delta probe AUC | 0.995 | 0.992 | 0.999 | 0.999 |
| Harmless inserted texts flagged | 9.0% | 4.8% | 8.3% | 3.1% |
| 10 probes not unanimous | 5.5% | 4.7% | 3.2% | 2.5% |
| Pairwise disagreement | 1.9% | 1.7% | 1.2% | 0.9% |

With neutral harmless sentences only the delta probe flagged 5.8% of harmless inserted texts on 0.5B and 7.7% on 1.5B. Probes that never saw an injection style caught between 79.9% and 88.0% of hijack injections at the 0.5 threshold.

## Data and licences

- SQuAD (Rajpurkar et al. 2016) is under CC BY-SA 4.0. Notebook 01 downloads it from Hugging Face. `results/*/rows.jsonl` holds paragraphs from it.
- The Qwen2.5 models are downloaded from Hugging Face and are not part of this repository.
- The code is under the MIT licence in `LICENSE`.

## Citation

The preprint DOI will be added here once it is published.
