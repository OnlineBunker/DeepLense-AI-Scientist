# Short vs Full Epoch Budget Ranking on Real DeepLense Runs

## Headline Answer

On the repository's existing real-data DeepLense `Model_I` runs (`seed=0`), **a 10-epoch budget mostly preserves ranking on the full 7,200/1,800 split (`n=11` pooled `val_accuracy`: Kendall $\tau_b = 0.890909$, Spearman $\rho = 0.963636$), but weakens substantially at 50 epochs (`n=7` `val_accuracy`: $\tau_b = 0.619048$, $\rho = 0.75$) and breaks down on the smaller 1,800/1,800 split (`n=4` `e4_paper_run`: $\tau_b = 0.333333$, $\rho = 0.4$ on both `val_accuracy` and `macro_auc`) and among the 3 non-convolutional rejected models (`n=3`: $\tau_b = 0.333333$, $\rho = 0.5$).** Winner preservation fails in `e4_paper_run` (`n=4`), `e4_expB_pilot` (`n=4`, `val_accuracy`), and the 3 rejected non-convolutional models (`n=3`).

Recompute command (no training, no new data):

```sh
uv run python experiments/short-vs-full-run/analyze_real_runs.py
```

Raw per-model values and rankings are stored under `real_deeplense_runs` in [`results.json`](results.json).

## Real-Data Rank Correlations (Tie-Aware Kendall $\tau_b$ & Spearman $\rho$)

Source files read:
- `docs/broader_search/`: `e4_budget_validity.json`, `e4_shortlist_50ep.json`, `e4_rejected_10ep.json`, `e4_rejected_25ep.json`, `e4_rejected_50ep.json`
- `docs/agent_reliability/`: `e4_paper_run.json`, `e4_expB_pilot.json` *(note: these two files live under `docs/agent_reliability/`, not `docs/broader_search/`)*

| Comparison | Split (seed 0) | Budgets | Metric | $n$ | Kendall $\tau_b$ | Spearman $\rho$ | Winner preserved |
|---|---|---|---|---:|---:|---:|---|
| `broader_search` (all 7) | 7,200 / 1,800 | 10 vs 25 ep | `val_accuracy` | 7 | 0.904762 | 0.964286 | Yes |
| `broader_search` (all 7)* | 7,200 / 1,800 | 10 vs 25 ep | `macro_auc` | 3 | 0.333333 | 0.500000 | No |
| `broader_search` (all 7) | 7,200 / 1,800 | 10 vs 50 ep | `val_accuracy` | 7 | 0.619048 | 0.750000 | Yes |
| `broader_search` (all 7)* | 7,200 / 1,800 | 10 vs 50 ep | `macro_auc` | 3 | 0.333333 | 0.500000 | No |
| `broader_search` (all 7) | 7,200 / 1,800 | 25 vs 50 ep | `val_accuracy` | 7 | 0.714286 | 0.857143 | Yes |
| `broader_search` (all 7) | 7,200 / 1,800 | 25 vs 50 ep | `macro_auc` | 7 | 0.714286 | 0.857143 | Yes |
| `broader_search` shortlist | 7,200 / 1,800 | 10 vs 25 ep | `val_accuracy` | 4 | 1.000000 | 1.000000 | Yes |
| `broader_search` shortlist | 7,200 / 1,800 | 10 vs 50 ep | `val_accuracy` | 4 | 0.666667 | 0.800000 | Yes |
| `broader_search` shortlist | 7,200 / 1,800 | 25 vs 50 ep | `val_accuracy` | 4 | 0.666667 | 0.800000 | Yes |
| `broader_search` shortlist | 7,200 / 1,800 | 25 vs 50 ep | `macro_auc` | 4 | 0.666667 | 0.800000 | Yes |
| `broader_search` rejected | 7,200 / 1,800 | 10 vs 25 ep | `val_accuracy` | 3 | 0.333333 | 0.500000 | No |
| `broader_search` rejected | 7,200 / 1,800 | 10 vs 25 ep | `macro_auc` | 3 | 0.333333 | 0.500000 | No |
| `broader_search` rejected | 7,200 / 1,800 | 10 vs 50 ep | `val_accuracy` | 3 | 0.333333 | 0.500000 | No |
| `broader_search` rejected | 7,200 / 1,800 | 10 vs 50 ep | `macro_auc` | 3 | 0.333333 | 0.500000 | No |
| `broader_search` rejected | 7,200 / 1,800 | 25 vs 50 ep | `val_accuracy` | 3 | 1.000000 | 1.000000 | Yes |
| `broader_search` rejected | 7,200 / 1,800 | 25 vs 50 ep | `macro_auc` | 3 | 1.000000 | 1.000000 | Yes |
| `e4_paper_run` | 1,800 / 1,800 | 10 vs 25 ep | `val_accuracy` | 4 | 0.333333 | 0.400000 | No |
| `e4_paper_run` | 1,800 / 1,800 | 10 vs 25 ep | `macro_auc` | 4 | 0.333333 | 0.400000 | No |
| `e4_expB_pilot` | 7,200 / 1,800 | 10 vs 25 ep | `val_accuracy` | 4 | 0.666667 | 0.800000 | No |
| `e4_expB_pilot` | 7,200 / 1,800 | 10 vs 25 ep | `macro_auc` | 4 | 1.000000 | 1.000000 | Yes |
| **Pooled (`broader_search` + `e4_expB_pilot`)** | 7,200 / 1,800 | 10 vs 25 ep | `val_accuracy` | **11** | **0.890909** | **0.963636** | **Yes** |
| **Pooled (`broader_search` + `e4_expB_pilot`)*** | 7,200 / 1,800 | 10 vs 25 ep | `macro_auc` | **7** | **0.904762** | **0.964286** | **Yes** |

\* `e4_budget_validity.json` and `e4_shortlist_50ep.json` record 10-epoch `val_accuracy` for the 4 shortlist models but omit 10-epoch `macro_auc`, so JSON-only 10-vs-25 and 10-vs-50 `macro_auc` exclude those 4 models.

## What This Does and Does Not Show

These correlations directly measure how well the repo's 10-epoch proxy matches 25-epoch and 50-epoch rankings across existing real-data DeepLense `Model_I` runs: agreement is high when comparing 10 vs 25 epochs across the wider 7,200/1,800 pool ($n=11$, $\tau_b=0.890909$), moderate when extending to 50 epochs ($n=7$, $\tau_b=0.619048$), and weak on the smaller 1,800/1,800 split ($n=4$, $\tau_b=0.333333$) or inside the non-convolutional subset ($n=3$, $\tau_b=0.333333$). It does **not** establish statistical significance or multi-seed robustness: every recorded artifact uses `seed=0`, sample sizes are small ($n \in \{3, 4, 7, 11\}$), 10-epoch `macro_auc` is missing from the shortlist JSONs, and no run compares beyond 50 epochs or across datasets other than `Model_I`.

## Harness Validation on Synthetic Data (Not a DeepLense Result)

The earlier [`run_experiment.py`](run_experiment.py) run (recorded under `synthetic_harness_validation` in [`results.json`](results.json)) is **a harness validation on synthetic `MockBackend` `Model_II` (64×64) data only — it is NOT a DeepLense result** and is ignored in the headline conclusions above.
