"""Reproducible short-vs-full epoch budget ranking experiment.

Generates a deterministic synthetic 3-class Model_II (64x64) dataset using the
shipped offline ``MockBackend``, splits it 80/20 via ``prepare_deeplense_dataset.py``,
trains all 7 architecture specs from ``scripts/run_budget_validity.py`` at 8 epochs
(~1/4 of default) and 30 epochs (``TrainingConfig`` default) with ``seed=0``, and
reports tie-aware Kendall's tau-b and Spearman's rho on ``val_accuracy`` and
``macro_auc``.

Also records (in a separate ``published_e4_reference`` block) tie-aware rank
correlations recomputed from the repository's existing real-data E4 JSON artifacts.

    uv run python experiments/short-vs-full-run/run_experiment.py
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from dlens.agents._architecture_search import _params_m
from dlens.schemas._model_design import ArchitectureSpec, TrainingConfig
from dlens.schemas._simulation import SimConfig, SimModelConfig, SubstructureType
from dlens.tools._analysis import compute_analysis
from dlens.tools._rank_validity import kendall_tau_b, spearman_rho
from dlens.tools._sim_backends import MockBackend
from dlens.tools._torch_backends import TorchInferBackend, TorchTrainBackend
from dlens.tools._training import build_dataset_ref

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = Path(__file__).resolve().parent / "results.json"

CLASSES = ("no_sub", "cdm", "vortex")
IMAGES_PER_CLASS = 80
VAL_FRAC = 0.2
SEED = 0
BATCH_SIZE = 32
SHORT_EPOCHS = 8
FULL_EPOCHS = TrainingConfig(loss="cross_entropy").epochs  # default: 30


def _finite_or_none(value: float) -> float | None:
    return round(value, 6) if math.isfinite(value) else None


def _generate_split(root: Path) -> tuple[Path, Path]:
    raw_dir = root / "raw"
    split_dir = root / "split"
    raw_dir.mkdir(parents=True)

    specs = (
        ("no_sub", SubstructureType.NO_SUBSTRUCTURE, 0, None),
        ("cdm", SubstructureType.CDM, 1, None),
        ("vortex", SubstructureType.VORTEX, 2, 1e-23),
    )
    for cls, sub_type, seed, axion_mass in specs:
        cfg = SimConfig(
            substructure_type=sub_type,
            model_config_name=SimModelConfig.MODEL_II,
            num_images=IMAGES_PER_CLASS,
            axion_mass=axion_mass,
        )
        images = MockBackend(seed=seed).generate(cfg)
        for idx, img in enumerate(images):
            np.save(raw_dir / f"{cls}_{idx:05d}.npy", img.astype(np.float32))

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "prepare_deeplense_dataset.py"),
            "--src", str(raw_dir),
            "--out", str(split_dir),
            "--classes", ",".join(CLASSES),
            "--val-frac", str(VAL_FRAC),
            "--seed", str(SEED),
        ],
        check=True,
    )
    return split_dir / "train", split_dir / "val"


def _published_e4_reference() -> dict:
    broader = REPO_ROOT / "docs" / "broader_search"
    short_25 = json.loads((broader / "e4_budget_validity.json").read_text())
    short_50 = json.loads((broader / "e4_shortlist_50ep.json").read_text())
    rej_10 = json.loads((broader / "e4_rejected_10ep.json").read_text())
    rej_25 = json.loads((broader / "e4_rejected_25ep.json").read_text())
    rej_50 = json.loads((broader / "e4_rejected_50ep.json").read_text())

    by_10 = {r["name"]: r["short_val_accuracy"] for r in short_25["results"]}
    by_10 |= {r["name"]: r["full_val_accuracy"] for r in rej_10["results"]}
    by_25 = {r["name"]: r["full_val_accuracy"] for r in short_25["results"]}
    by_25 |= {r["name"]: r["full_val_accuracy"] for r in rej_25["results"]}
    by_50 = {r["name"]: r["full_val_accuracy"] for r in short_50["results"]}
    by_50 |= {r["name"]: r["full_val_accuracy"] for r in rej_50["results"]}

    names = sorted(by_10)
    a10 = [by_10[n] for n in names]
    a25 = [by_25[n] for n in names]
    a50 = [by_50[n] for n in names]
    return {
        "note": "Recomputed from existing real-data JSONs in docs/broader_search/ (not re-trained).",
        "models": names,
        "10_vs_25_epochs": {
            "kendall_tau_b": _finite_or_none(kendall_tau_b(a10, a25)),
            "spearman_rho": _finite_or_none(spearman_rho(a10, a25)),
        },
        "10_vs_50_epochs": {
            "kendall_tau_b": _finite_or_none(kendall_tau_b(a10, a50)),
            "spearman_rho": _finite_or_none(spearman_rho(a10, a50)),
        },
    }


def _rank_names(rows: list[dict], key: str) -> list[str]:
    return [r["name"] for r in sorted(rows, key=lambda r: (-r[key], r["name"]))]


def main() -> int:
    import torch

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts.run_budget_validity import REJECTED_NONCONV, SHORTLIST

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    git_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()

    all_specs = [(n, fam, d, w) for n, fam, d, w, _, _ in (*SHORTLIST, *REJECTED_NONCONV)]
    t_total = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="dlens_short_vs_full_") as tmp:
        tmp_path = Path(tmp)
        train_dir, val_dir = _generate_split(tmp_path)
        train_ref = build_dataset_ref(str(train_dir), list(CLASSES))
        val_ref = build_dataset_ref(str(val_dir), list(CLASSES))

        print(
            f"=== Short ({SHORT_EPOCHS} ep) vs Full ({FULL_EPOCHS} ep) | "
            f"{train_ref.num_samples} train / {val_ref.num_samples} val | "
            f"device={device} | seed={SEED} ===",
            flush=True,
        )

        rows: list[dict] = []
        for name, family, depths, widths in all_specs:
            spec = ArchitectureSpec.model_validate({
                "name": name,
                "family": family,
                "input_shape": list(train_ref.image_shape),
                "channels": 1,
                "num_classes": len(CLASSES),
                "depths": depths,
                "widths": widths,
                "physics_informed": family == "equivariant",
                "rationale": "",
            })
            entry: dict = {"name": name, "family": family, "params_m": _params_m(spec)}
            for label, epochs in (("short", SHORT_EPOCHS), ("full", FULL_EPOCHS)):
                cfg = TrainingConfig(loss="cross_entropy", epochs=epochs, batch_size=BATCH_SIZE)
                train_backend = TorchTrainBackend(
                    output_root=str(tmp_path / f"runs_{label}"),
                    device=device,
                    seed=SEED,
                )
                infer_backend = TorchInferBackend(device=device)
                t0 = time.monotonic()
                tr = train_backend.train(train_ref, spec, cfg)
                ir = infer_backend.infer(tr.weights_path, val_ref)
                ar = compute_analysis(ir, val_ref.class_names)
                dt = round(time.monotonic() - t0, 2)
                entry[f"{label}_val_accuracy"] = float(ir.accuracy)
                entry[f"{label}_train_accuracy"] = float(tr.metrics["train_accuracy"])
                entry[f"{label}_macro_auc"] = float(ar.macro_auc) if ar.macro_auc is not None else float("nan")
                entry[f"{label}_train_seconds"] = dt
            entry["val_accuracy_delta"] = round(
                entry["full_val_accuracy"] - entry["short_val_accuracy"], 6
            )
            rows.append(entry)
            print(
                f"  {name:<24} {family:<12} {entry['params_m']:>6.3f}M  "
                f"@{SHORT_EPOCHS}ep val={entry['short_val_accuracy']:.4f} auc={entry['short_macro_auc']:.4f} ({entry['short_train_seconds']:.1f}s)  "
                f"@{FULL_EPOCHS}ep val={entry['full_val_accuracy']:.4f} auc={entry['full_macro_auc']:.4f} ({entry['full_train_seconds']:.1f}s)  "
                f"delta={entry['val_accuracy_delta']:+.4f}",
                flush=True,
            )

    s_acc = [r["short_val_accuracy"] for r in rows]
    f_acc = [r["full_val_accuracy"] for r in rows]
    s_auc = [r["short_macro_auc"] for r in rows]
    f_auc = [r["full_macro_auc"] for r in rows]

    short_rank_acc = _rank_names(rows, "short_val_accuracy")
    full_rank_acc = _rank_names(rows, "full_val_accuracy")
    short_rank_auc = _rank_names(rows, "short_macro_auc")
    full_rank_auc = _rank_names(rows, "full_macro_auc")

    mean_short_acc = sum(s_acc) / len(s_acc)
    mean_full_acc = sum(f_acc) / len(f_acc)
    mean_short_auc = sum(s_auc) / len(s_auc)
    mean_full_auc = sum(f_auc) / len(f_auc)

    summary = {
        "mean_short_val_accuracy": round(mean_short_acc, 6),
        "mean_full_val_accuracy": round(mean_full_acc, 6),
        "top1_short_val_accuracy": round(max(s_acc), 6),
        "top1_full_val_accuracy": round(max(f_acc), 6),
        "short_rank_by_val_accuracy": short_rank_acc,
        "full_rank_by_val_accuracy": full_rank_acc,
        "winner_preserved_val_accuracy": short_rank_acc[0] == full_rank_acc[0],
        "kendall_tau_b_val_accuracy": _finite_or_none(kendall_tau_b(s_acc, f_acc)),
        "spearman_rho_val_accuracy": _finite_or_none(spearman_rho(s_acc, f_acc)),
        "mean_short_macro_auc": round(mean_short_auc, 6),
        "mean_full_macro_auc": round(mean_full_auc, 6),
        "short_rank_by_macro_auc": short_rank_auc,
        "full_rank_by_macro_auc": full_rank_auc,
        "winner_preserved_macro_auc": short_rank_auc[0] == full_rank_auc[0],
        "kendall_tau_b_macro_auc": _finite_or_none(kendall_tau_b(s_auc, f_auc)),
        "spearman_rho_macro_auc": _finite_or_none(spearman_rho(s_auc, f_auc)),
    }

    payload = {
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "device": device,
            "git_head": git_head,
            "total_wall_seconds": round(time.monotonic() - t_total, 2),
        },
        "setup": {
            "dataset_backend": "MockBackend (synthetic offline data)",
            "model_config": SimModelConfig.MODEL_II.value,
            "image_shape": list(train_ref.image_shape),
            "classes": list(CLASSES),
            "images_per_class": IMAGES_PER_CLASS,
            "val_frac": VAL_FRAC,
            "n_train": train_ref.num_samples,
            "n_val": val_ref.num_samples,
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "loss": "cross_entropy",
            "short_epochs": SHORT_EPOCHS,
            "full_epochs": FULL_EPOCHS,
        },
        "results": rows,
        "summary": summary,
        "published_e4_reference": _published_e4_reference(),
    }

    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n  mean val_accuracy : short={summary['mean_short_val_accuracy']:.4f} | full={summary['mean_full_val_accuracy']:.4f}")
    print(f"  val_accuracy corr : kendall_tau_b={summary['kendall_tau_b_val_accuracy']} | spearman_rho={summary['spearman_rho_val_accuracy']}")
    print(f"  mean macro_auc    : short={summary['mean_short_macro_auc']:.4f} | full={summary['mean_full_macro_auc']:.4f}")
    print(f"  macro_auc corr    : kendall_tau_b={summary['kendall_tau_b_macro_auc']} | spearman_rho={summary['spearman_rho_macro_auc']}")
    print(f"  total wall time   : {payload['environment']['total_wall_seconds']}s")
    print(f"  wrote -> {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
