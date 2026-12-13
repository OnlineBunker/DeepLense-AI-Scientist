"""Offline regression tests for scripts/run_budget_validity.py."""

from __future__ import annotations

import json
import types

import numpy as np

from dlens.tools._inference import MockInferBackend
from dlens.tools._rank_validity import kendall_tau_b
from dlens.tools._training import MockTrainBackend

CLASSES = ("no_sub", "cdm", "axion")


class _StubTrain:
    """Mock training backend avoiding torch execution during offline tests."""

    def __init__(self, output_root=None):
        pass

    def train(self, dataset, architecture, config):
        result = MockTrainBackend().train(dataset, architecture, config)
        return result.model_copy(update={
            "weights_path": architecture.name,
            "metrics": {"train_accuracy": 0.95},
        })


class _StubInfer:
    """Mock inference backend returning deterministic per-candidate accuracies."""

    def __init__(self, full_accs: dict[str, float]):
        self._full_accs = full_accs

    def infer(self, weights_path, dataset):
        result = MockInferBackend().infer(weights_path, dataset)
        return result.model_copy(update={"accuracy": self._full_accs[weights_path]})


def _run_budget_validity(tmp_path, monkeypatch, capsys, short_accs, full_accs):
    """Run scripts/run_budget_validity.py's main() offline with stubbed backends."""
    import dlens.tools._torch_backends as torch_backends
    from scripts import run_budget_validity as script

    for split in ("train", "val"):
        (tmp_path / split).mkdir(exist_ok=True)
        for cls in CLASSES:
            for i in range(2):
                np.save(tmp_path / split / f"{cls}_{i}.npy", np.zeros((150, 150), dtype="float32"))

    shortlist = [
        (name, family, depths, widths, short_acc, short_s)
        for (name, family, depths, widths, _, short_s), short_acc in zip(
            script.SHORTLIST, short_accs, strict=True
        )
    ]
    full_map = {name: acc for (name, *_), acc in zip(shortlist, full_accs, strict=True)}

    monkeypatch.setattr(script, "SHORTLIST", shortlist)
    monkeypatch.setattr(torch_backends, "TorchTrainBackend", _StubTrain)
    monkeypatch.setattr(torch_backends, "TorchInferBackend", lambda: _StubInfer(full_map))
    monkeypatch.setattr(script, "time", types.SimpleNamespace(monotonic=lambda: 0.0))

    out = tmp_path / "e4_budget_validity.json"
    monkeypatch.setattr("sys.argv", [
        "run_budget_validity.py",
        "--data-root", str(tmp_path),
        "--epochs", "1",
        "--out", str(out),
    ])
    code = script.main()
    stdout = capsys.readouterr().out
    return code, stdout, json.loads(out.read_text())


def test_budget_validity_reports_tie_aware_kendall_tau_b(tmp_path, monkeypatch, capsys):
    """Tied short-budget accuracies must use tie-aware Kendall's tau-b, not tau-a."""
    short_accs = [0.9, 0.9, 0.8, 0.7]
    full_accs = [0.95, 0.90, 0.85, 0.70]
    expected = round(kendall_tau_b(short_accs, full_accs), 4)

    code, stdout, payload = _run_budget_validity(
        tmp_path, monkeypatch, capsys, short_accs, full_accs
    )

    assert code == 0
    assert expected == 0.9129
    assert payload["comparison"]["kendall_tau"] == expected
    assert f"{expected:+.4f}" in stdout


def test_budget_validity_untied_ranking_matches_tau_b(tmp_path, monkeypatch, capsys):
    """Without ties, Kendall's tau-b equals the exact reversed-order correlation (-1.0)."""
    short_accs = [0.9, 0.8, 0.7, 0.6]
    full_accs = [0.6, 0.7, 0.8, 0.9]

    code, stdout, payload = _run_budget_validity(
        tmp_path, monkeypatch, capsys, short_accs, full_accs
    )

    assert code == 0
    assert payload["comparison"]["kendall_tau"] == -1.0
    assert "-1.0000" in stdout
