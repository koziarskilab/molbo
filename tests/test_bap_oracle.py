import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from molbo.oracles.boltz import BoltzOracle
from molbo.oracles.flashbind import FlashBindOracle
from molbo.oracles.nesso import NessoOracle


@pytest.fixture
def pipelines(monkeypatch):
    factories = {name: Mock() for name in ("boltz", "nesso", "flashbind")}
    targets = {name: Mock(return_value=SimpleNamespace(name_tag=name)) for name in ("A", "B")}
    monkeypatch.setitem(
        sys.modules,
        "bap.benchmark.registers.pipelines",
        SimpleNamespace(PIPELINE_REGISTRY=factories),
    )
    monkeypatch.setitem(
        sys.modules, "bap.benchmark.registers.targets", SimpleNamespace(TARGET_REGISTRY=targets)
    )
    monkeypatch.setitem(
        sys.modules,
        "bap.pipeline.results_caches.disk_results_cache",
        SimpleNamespace(GlobalDatasetDiskResultsCache=Mock()),
    )
    return factories


@pytest.mark.parametrize(
    "oracle, name, expected",
    [
        (BoltzOracle, "boltz", 2.5),
        (NessoOracle, "nesso", 2.5),
        (FlashBindOracle, "flashbind", -3.5),
    ],
)
def test_oracle_scores_and_failures(pipelines, oracle, name, expected):
    pipeline = pipelines[name].return_value
    pipeline.run.return_value = [
        SimpleNamespace(score_dict={"affinity_pred_value": 2.5, "flashbind_pred_value": 3.5}),
        SimpleNamespace(score_dict={}),
    ]
    values = oracle("A")(["CC", "CO"])
    assert values[0].item() == expected
    assert torch.isnan(values[1])


def test_selectivity_before_size_normalization(pipelines):
    target, decoy = Mock(), Mock()
    pipelines["flashbind"].side_effect = [target, decoy]
    target.run.return_value = [SimpleNamespace(score_dict={"flashbind_pred_value": -4})] * 2
    decoy.run.return_value = [
        SimpleNamespace(score_dict={"flashbind_pred_value": -2}),
        SimpleNamespace(score_dict={}),
    ]
    oracle = FlashBindOracle("A", decoy_target_name="B", decoy_weight=0.5, sile_power=0.5)
    values = oracle(["CCCC", "CO"])
    assert values[0].item() == 1.5
    assert torch.isnan(values[1])


def test_oracle_rejects_misaligned_results(pipelines):
    pipelines["boltz"].return_value.run.return_value = []
    with pytest.raises(RuntimeError, match="different number"):
        BoltzOracle("A")(["CC"])
