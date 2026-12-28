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

## Existing Committed Run Outputs

- `docs/broader_search/e4_budget_validity.json` (4 shortlist specs at 10 vs 25 epochs), `e4_shortlist_50ep.json` (4 shortlist specs at 10 vs 50 epochs), and `e4_rejected_{10,25,50}ep.json` (3 non-conv specs at 10, 25, 50 epochs) — recorded on 7,200 train / 1,800 val real `DeepLenseSim` Model_I data (`seed=0`).
- `docs/agent_reliability/e4_paper_run.json` (1,800/1,800) and `e4_expB_pilot.json` (7,200/1,800) — recorded on real `DeepLenseSim` Model_I data (`seed=0`).
- These JSONs cannot be re-run locally without the raw `.npy` dataset, though their published accuracies can be cross-checked with `dlens.tools._rank_validity.{kendall_tau_b, spearman_rho}`.

## Chosen Experiment

Using only shipped, unmodified repo code:
1. Generate a deterministic synthetic `Model_II` (64×64) 3-class dataset (`no_sub`, `cdm`, `vortex`; 80 images/class = 240 total) via `MockBackend` and split it 80/20 via `scripts/prepare_deeplense_dataset.py --seed 0` (192 train / 48 val) inside a temporary directory (no binaries committed). (`Model_II` 64×64 was used for the completed 7-model run after `equivariant_c4_mid` on `Model_I` 150×150 timed out at epoch 23/30 after 34m16s on MPS.)
2. Train all 7 architecture specs from `scripts/run_budget_validity.py` (`SHORTLIST` + `REJECTED_NONCONV`, all 6 families) twice with `seed=0` using `TorchTrainBackend` + `TorchInferBackend` + `compute_analysis`:
   - **Full run:** `TrainingConfig(loss="cross_entropy", epochs=30, batch_size=32)` (`TrainingConfig` default `epochs=30`).
   - **Short run:** `TrainingConfig(loss="cross_entropy", epochs=8, batch_size=32)` (~1/4 of 30 epochs).
3. Measure `val_accuracy` and `macro_auc` at both budgets and compute tie-aware `kendall_tau_b` and `spearman_rho` between the 8-epoch and 30-epoch rankings.
4. Separately record the recomputed `kendall_tau_b` and `spearman_rho` across the repo's existing published 7-model real-data E4 JSONs (clearly separated from the newly trained synthetic run).
