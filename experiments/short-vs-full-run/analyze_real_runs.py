"""Compute tie-aware rank correlations from existing real-data E4 JSON artifacts.

No training and no new data are generated. Reads only the committed JSON outputs
under ``docs/broader_search/`` and ``docs/agent_reliability/``, computes tie-aware
Kendall's tau-b and Spearman's rho separately on ``val_accuracy`` and ``macro_auc``
for every same-data epoch-budget pair, and updates ``results.json`` with those
real-data numbers as the headline while preserving the earlier ``MockBackend`` run
explicitly labeled as synthetic harness validation only.

    uv run python experiments/short-vs-full-run/analyze_real_runs.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from dlens.tools._rank_validity import kendall_tau_b, spearman_rho

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = Path(__file__).resolve().parent / "results.json"


def _finite_or_none(value: float) -> float | None:
    return round(value, 6) if math.isfinite(value) else None


def _compare_pair(
    short_map: dict[str, float],
    long_map: dict[str, float],
    *,
    short_epochs: int,
    long_epochs: int,
) -> dict:
    names = sorted(set(short_map) & set(long_map))
    if len(names) < 2:
        return {
            "short_epochs": short_epochs,
            "long_epochs": long_epochs,
            "n": len(names),
            "models": names,
            "kendall_tau_b": None,
            "spearman_rho": None,
            "winner_preserved": None,
        }
    s = [short_map[n] for n in names]
    l_ = [long_map[n] for n in names]
    short_rank = [n for n in sorted(names, key=lambda name: (-short_map[name], name))]
    long_rank = [n for n in sorted(names, key=lambda name: (-long_map[name], name))]
    return {
        "short_epochs": short_epochs,
        "long_epochs": long_epochs,
        "n": len(names),
        "models": names,
        "kendall_tau_b": _finite_or_none(kendall_tau_b(s, l_)),
        "spearman_rho": _finite_or_none(spearman_rho(s, l_)),
        "short_ranking": short_rank,
        "long_ranking": long_rank,
        "winner_preserved": short_rank[0] == long_rank[0],
        "per_model": {
            n: {
                f"ep{short_epochs}": round(short_map[n], 6),
                f"ep{long_epochs}": round(long_map[n], 6),
                "delta": round(long_map[n] - short_map[n], 6),
            }
            for n in long_rank
        },
    }


def _load_json(rel_path: str) -> dict:
    return json.loads((REPO_ROOT / rel_path).read_text(encoding="utf-8"))


def _split_label(*datasets: dict, sources: str = "") -> str:
    """
    Describe a group's data split from the fields its run files record.

    The label used to be typed in by hand. A typed label is a claim and a derived one is a fact, and a group whose
    files disagree is refused here rather than described by whichever one was read last.
    """
    splits = {(d["n_train"], d["n_val"], d["seed"], d.get("train_dir", "train")) for d in datasets}
    if len(splits) != 1:
        details = "; ".join(
            f"{d['n_train']} train / {d['n_val']} val, seed {d['seed']}, train_dir {d.get('train_dir', 'train')}"
            for d in datasets
        )
        raise SystemExit(f"the run files in this group record different data splits: {details}")
    n_train, n_val, seed, train_dir = splits.pop()
    directory = "" if train_dir == "train" else f"{train_dir}, "
    label = f"{n_train} train / {n_val} val ({directory}seed {seed})"
    return f"{label}: {sources}" if sources else label


def main() -> int:
    short_25 = _load_json("docs/broader_search/e4_budget_validity.json")
    short_50 = _load_json("docs/broader_search/e4_shortlist_50ep.json")
    rej_10 = _load_json("docs/broader_search/e4_rejected_10ep.json")
    rej_25 = _load_json("docs/broader_search/e4_rejected_25ep.json")
    rej_50 = _load_json("docs/broader_search/e4_rejected_50ep.json")
    paper = _load_json("docs/agent_reliability/e4_paper_run.json")
    expb = _load_json("docs/agent_reliability/e4_expB_pilot.json")

    # Broader search (7,200 train / 1,800 val, seed 0)
    bs_short_val_10 = {r["name"]: r["short_val_accuracy"] for r in short_25["results"]}
    bs_short_val_25 = {r["name"]: r["full_val_accuracy"] for r in short_25["results"]}
    bs_short_val_50 = {r["name"]: r["full_val_accuracy"] for r in short_50["results"]}
    bs_short_auc_25 = {r["name"]: r["macro_auc"] for r in short_25["results"]}
    bs_short_auc_50 = {r["name"]: r["macro_auc"] for r in short_50["results"]}

    bs_rej_val_10 = {r["name"]: r["full_val_accuracy"] for r in rej_10["results"]}
    bs_rej_val_25 = {r["name"]: r["full_val_accuracy"] for r in rej_25["results"]}
    bs_rej_val_50 = {r["name"]: r["full_val_accuracy"] for r in rej_50["results"]}
    bs_rej_auc_10 = {r["name"]: r["macro_auc"] for r in rej_10["results"]}
    bs_rej_auc_25 = {r["name"]: r["macro_auc"] for r in rej_25["results"]}
    bs_rej_auc_50 = {r["name"]: r["macro_auc"] for r in rej_50["results"]}

    bs_all_val_10 = bs_short_val_10 | bs_rej_val_10
    bs_all_val_25 = bs_short_val_25 | bs_rej_val_25
    bs_all_val_50 = bs_short_val_50 | bs_rej_val_50
    # Note: e4_budget_validity.json and e4_shortlist_50ep.json do not record 10ep macro_auc.
    bs_all_auc_10 = dict(bs_rej_auc_10)
    bs_all_auc_25 = bs_short_auc_25 | bs_rej_auc_25
    bs_all_auc_50 = bs_short_auc_50 | bs_rej_auc_50

    # e4_paper_run (1,800 train / 1,800 val, seed 0)
    paper_val_10 = {r["name"]: r["val_accuracy"] for r in paper["shortlist_recorded"]}
    paper_auc_10 = {r["name"]: r["macro_auc"] for r in paper["shortlist_recorded"]}
    paper_val_25 = {r["name"]: r["val_accuracy"] for r in paper["results"]}
    paper_auc_25 = {r["name"]: r["macro_auc"] for r in paper["results"]}

    # e4_expB_pilot (7,200 train / 1,800 val, seed 0)
    expb_val_10 = {r["name"]: r["val_accuracy"] for r in expb["shortlist_recorded"]}
    expb_auc_10 = {r["name"]: r["macro_auc"] for r in expb["shortlist_recorded"]}
    expb_val_25 = {r["name"]: r["val_accuracy"] for r in expb["results"]}
    expb_auc_25 = {r["name"]: r["macro_auc"] for r in expb["results"]}

    # Pooled 7,200/1,800 seed-0 comparison (broader search all 7 + e4_expB_pilot 4)
    pooled_val_10 = bs_all_val_10 | expb_val_10
    pooled_val_25 = bs_all_val_25 | expb_val_25
    pooled_auc_10 = bs_all_auc_10 | expb_auc_10
    pooled_auc_25 = bs_all_auc_25 | expb_auc_25

    real_runs = {
        "source_files": [
            "docs/broader_search/e4_budget_validity.json",
            "docs/broader_search/e4_shortlist_50ep.json",
            "docs/broader_search/e4_rejected_10ep.json",
            "docs/broader_search/e4_rejected_25ep.json",
            "docs/broader_search/e4_rejected_50ep.json",
            "docs/agent_reliability/e4_paper_run.json",
            "docs/agent_reliability/e4_expB_pilot.json",
        ],
        "notes": [
            "e4_paper_run.json and e4_expB_pilot.json live under docs/agent_reliability/ (not docs/broader_search/).",
            "e4_budget_validity.json and e4_shortlist_50ep.json record 10-epoch val_accuracy but omit 10-epoch macro_auc for the 4 shortlist models, so JSON-only 10-vs-25 and 10-vs-50 macro_auc cover only the n=3 rejected models (and n=7 when pooled with e4_expB_pilot).",
        ],
        "comparisons": {
            "broader_search_all_7_7200_1800": {
                "split": _split_label(short_25, short_50, rej_10, rej_25, rej_50),
                "10_vs_25_epochs": {
                    "val_accuracy": _compare_pair(bs_all_val_10, bs_all_val_25, short_epochs=10, long_epochs=25),
                    "macro_auc": _compare_pair(bs_all_auc_10, bs_all_auc_25, short_epochs=10, long_epochs=25),
                },
                "10_vs_50_epochs": {
                    "val_accuracy": _compare_pair(bs_all_val_10, bs_all_val_50, short_epochs=10, long_epochs=50),
                    "macro_auc": _compare_pair(bs_all_auc_10, bs_all_auc_50, short_epochs=10, long_epochs=50),
                },
                "25_vs_50_epochs": {
                    "val_accuracy": _compare_pair(bs_all_val_25, bs_all_val_50, short_epochs=25, long_epochs=50),
                    "macro_auc": _compare_pair(bs_all_auc_25, bs_all_auc_50, short_epochs=25, long_epochs=50),
                },
            },
            "broader_search_shortlist_4_7200_1800": {
                "split": _split_label(short_25, short_50),
                "10_vs_25_epochs": {
                    "val_accuracy": _compare_pair(bs_short_val_10, bs_short_val_25, short_epochs=10, long_epochs=25),
                },
                "10_vs_50_epochs": {
                    "val_accuracy": _compare_pair(bs_short_val_10, bs_short_val_50, short_epochs=10, long_epochs=50),
                },
                "25_vs_50_epochs": {
                    "val_accuracy": _compare_pair(bs_short_val_25, bs_short_val_50, short_epochs=25, long_epochs=50),
                    "macro_auc": _compare_pair(bs_short_auc_25, bs_short_auc_50, short_epochs=25, long_epochs=50),
                },
            },
            "broader_search_rejected_3_7200_1800": {
                "split": _split_label(rej_10, rej_25, rej_50),
                "10_vs_25_epochs": {
                    "val_accuracy": _compare_pair(bs_rej_val_10, bs_rej_val_25, short_epochs=10, long_epochs=25),
                    "macro_auc": _compare_pair(bs_rej_auc_10, bs_rej_auc_25, short_epochs=10, long_epochs=25),
                },
                "10_vs_50_epochs": {
                    "val_accuracy": _compare_pair(bs_rej_val_10, bs_rej_val_50, short_epochs=10, long_epochs=50),
                    "macro_auc": _compare_pair(bs_rej_auc_10, bs_rej_auc_50, short_epochs=10, long_epochs=50),
                },
                "25_vs_50_epochs": {
                    "val_accuracy": _compare_pair(bs_rej_val_25, bs_rej_val_50, short_epochs=25, long_epochs=50),
                    "macro_auc": _compare_pair(bs_rej_auc_25, bs_rej_auc_50, short_epochs=25, long_epochs=50),
                },
            },
            "e4_paper_run_1800_1800": {
                "split": _split_label(paper),
                "10_vs_25_epochs": {
                    "val_accuracy": _compare_pair(paper_val_10, paper_val_25, short_epochs=10, long_epochs=25),
                    "macro_auc": _compare_pair(paper_auc_10, paper_auc_25, short_epochs=10, long_epochs=25),
                },
            },
            "e4_expB_pilot_7200_1800": {
                "split": _split_label(expb),
                "10_vs_25_epochs": {
                    "val_accuracy": _compare_pair(expb_val_10, expb_val_25, short_epochs=10, long_epochs=25),
                    "macro_auc": _compare_pair(expb_auc_10, expb_auc_25, short_epochs=10, long_epochs=25),
                },
            },
            "pooled_7200_1800_10_vs_25": {
                "split": _split_label(short_25, short_50, rej_10, rej_25, rej_50, expb, sources="broader_search_all_7 + e4_expB_pilot"),
                "10_vs_25_epochs": {
                    "val_accuracy": _compare_pair(pooled_val_10, pooled_val_25, short_epochs=10, long_epochs=25),
                    "macro_auc": _compare_pair(pooled_auc_10, pooled_auc_25, short_epochs=10, long_epochs=25),
                },
            },
        },
    }

    existing = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    if "synthetic_harness_validation" in existing:
        synthetic_block = existing["synthetic_harness_validation"]
    else:
        synthetic_block = {
            "label": "Harness validation on synthetic MockBackend data only — NOT a DeepLense result.",
            "environment": existing.get("environment"),
            "setup": existing.get("setup"),
            "results": existing.get("results"),
            "summary": existing.get("summary"),
        }

    updated = {
        "real_deeplense_runs": real_runs,
        "synthetic_harness_validation": synthetic_block,
    }
    RESULTS_PATH.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")

    for group_name, group in real_runs["comparisons"].items():
        print(f"=== {group_name} ({group['split']}) ===")
        for pair_name, metrics in group.items():
            if pair_name == "split":
                continue
            for metric_name, m in metrics.items():
                print(
                    f"  {pair_name:<16} {metric_name:<13} n={m['n']:<2} "
                    f"tau_b={m['kendall_tau_b']}  rho={m['spearman_rho']}  "
                    f"winner_preserved={m['winner_preserved']}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
