# Findings: Training Entry Points, Datasets, Configs, and Existing Runs

Inspected on `main` (`1988d487cd940e3ba7a3c627726b4738699bc413`) before writing any experiment code.

## Training Entry Points

- **Classification / architecture search / budget validity:**
  - `src/dlens/tools/_torch_backends.py` — `TorchTrainBackend`, `TorchInferBackend`, `build_model` (PyTorch training/inference, seeded via `seed`, auto-selects MPS or CPU).
  - `src/dlens/tools/_arch_families.py` — 6 buildable families: `cnn`, `resnet`, `vit`, `equivariant`, `mlpmixer`, `hybrid`.
  - `scripts/run_budget_validity.py` — defines `SHORTLIST` (4 specs: `cnn_deeper_s4`, `resnet_deep_narrow`, `resnet_micro_4stage`, `equivariant_c4_mid`) and `REJECTED_NONCONV` (3 specs: `hybrid_conv2_attn6`, `vit_small_8b_d192`, `mlpmixer_small_8b_d256`), trains each with `TrainingConfig(loss="cross_entropy", epochs=..., batch_size=32)` and compares short vs full validation accuracy.
  - Other classification runners: `scripts/run_classification.py`, `scripts/run_experiment_loop.py`, `scripts/run_ai_scientist.py`, `scripts/run_paper_experiment.py`, `scripts/run_multi_seed.py`, `scripts/run_search_validity.py`, `scripts/finish_broader_search.py`, and `baselines/atal_gupta/iterative_train.py`.
- **Super-resolution:** `scripts/run_sr_scientist.py`, `scripts/run_sr_baseline.py`, `src/dlens/sr_training.py`.

## Datasets and Configs Shipped

- **No real DeepLense dataset ships with the repository**, and `~/GSoC/deeplense_data/model1` does not exist on this machine.
- `tests/data/` contains only two 16×16 pickled NumPy 1.26 loader-compatibility fixtures (`axion_np_float64_numpy126.npy`, `axion_python_float_numpy126.npy`), not a training dataset.
- `deeplense` (`DeepLenseSim`, `lenstronomy`, `pyHalo`) is not installed (`deeplense_available() == False`), so `scripts/gen_model1_dataset.py` cannot run without the external container.
- **Runnable offline data generator & configs that do ship with the repo:**
  - `dlens.tools._sim_backends.MockBackend` (selected automatically by `get_backend("auto")`) with `dlens.schemas._simulation.SimConfig` generates deterministic 3-class (`no_sub`, `cdm`, `vortex`) synthetic lensing images (`Model_I` 150×150 Poisson int counts; `Model_II`/`Model_III` 64×64 float64).
  - `scripts/prepare_deeplense_dataset.py` builds seeded `train/` and `val/` hard-linked splits from `<class>_*.npy` files.
  - `TrainingConfig` (`src/dlens/schemas/_model_design.py:135`) declares default `epochs=30` (`batch_size=64`, `lr=3e-4`, `optimizer="adamw"`, `lr_scheduler="cosine"`).
  - `scripts/run_budget_validity.py` defines 7 concrete `ArchitectureSpec` entries spanning all 6 buildable families (`SHORTLIST` + `REJECTED_NONCONV`) with `batch_size=32`, `loss="cross_entropy"`.
  - `dlens.tools._rank_validity` provides tie-aware `kendall_tau_b` and `spearman_rho`.

## Existing Committed Run Outputs (Real DeepLense Data)

- `docs/broader_search/e4_budget_validity.json` (4 shortlist specs at 10 vs 25 epochs), `docs/broader_search/e4_shortlist_50ep.json` (4 shortlist specs at 10 vs 50 epochs), and `docs/broader_search/e4_rejected_{10,25,50}ep.json` (3 non-conv specs at 10, 25, 50 epochs) — recorded on 7,200 train / 1,800 val real `DeepLenseSim` Model_I data (`seed=0`). Note: `e4_budget_validity.json` and `e4_shortlist_50ep.json` record 10-epoch `val_accuracy` but omit 10-epoch `macro_auc` for the 4 shortlist models.
- `docs/agent_reliability/e4_paper_run.json` (1,800 train / 1,800 val, `train_small`, `seed=0`) and `docs/agent_reliability/e4_expB_pilot.json` (7,200 train / 1,800 val, `seed=0`) — recorded on real `DeepLenseSim` Model_I data and include both 10-epoch and 25-epoch `val_accuracy` and `macro_auc`. (These two files live under `docs/agent_reliability/`, not `docs/broader_search/`.)
- These JSONs cannot be re-trained locally without the raw `.npy` dataset, so their rank correlations are computed directly via `experiments/short-vs-full-run/analyze_real_runs.py` using `dlens.tools._rank_validity.{kendall_tau_b, spearman_rho}`.

## Earlier `MockBackend` Run (Synthetic Harness Validation Only — NOT a DeepLense Result)

The earlier `run_experiment.py` run generated 192 train / 48 val synthetic `Model_II` (64×64) images via `MockBackend` and trained all 7 specs for 8 vs 30 epochs on MPS. **That run is a harness validation on synthetic data only — it is NOT a DeepLense result** and should not be cited as evidence about real strong-lensing architecture ranking. (`Model_I` 150×150 timed out at epoch 23/30 on `equivariant_c4_mid` after 34m16s on MPS.)
