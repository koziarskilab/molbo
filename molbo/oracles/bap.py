import math
from pathlib import Path

import torch
from rdkit import Chem

from molbo.oracles.molecular import MolecularOracle


def _resolve_target(name: str, directory: str | Path | None):
    if directory is None:
        from bap.benchmark.registers.targets import TARGET_REGISTRY

        if name not in TARGET_REGISTRY:
            raise ValueError(f"Unknown BAP target {name!r}")
        return TARGET_REGISTRY[name]()

    from bap.pipeline.api.target import Target

    directory = Path(directory)
    if directory.name != name:
        raise ValueError("BAP target directory basename must match target_name")
    return Target(target_dir=directory)


class BAPOracle(MolecularOracle):
    """Evaluate SMILES with a registered BAP pipeline.

    BAP is an optional lab dependency, imported only when constructing an oracle.
    Pipelines supply the larger-is-better objective; non-finite scores become NaNs.
    """

    def __init__(
        self,
        target_name: str,
        pipeline_name: str,
        results_cache_dir: str | Path,
        results_cache_override: str = "failed",
        target_dir: str | Path | None = None,
        sile_power: float | None = None,
        decoy_target_name: str | None = None,
        decoy_target_dir: str | Path | None = None,
        decoy_weight: float = 1.0,
        **pipeline_options,
    ):
        """Construct a registered target and pipeline with a disk results cache.

        Args:
            target_name: Target key in BAP's TARGET_REGISTRY.
            pipeline_name: Pipeline key in BAP's PIPELINE_REGISTRY.
            results_cache_dir: Directory for cached prediction results.
            results_cache_override: "failed" retries cached failures, "none" retains cached results, and "all" recomputes results. Cache misses are always re-evaluated.
            target_dir: Optional BAP-format directory for a locally prepared target.
            sile_power: If set, divide the oriented objective by heavy-atom count raised to this power.
            decoy_target_name: Optional second target scored by the same pipeline.
            decoy_target_dir: Optional BAP-format directory for a locally prepared decoy.
            decoy_weight: Nonnegative coefficient subtracted times the oriented decoy score.
            pipeline_options: Options forwarded to the registered pipeline, such as model environments, GPUs, batch sizes, and aggregation.
        """
        super().__init__()

        if results_cache_override not in {"all", "none", "failed"}:
            raise ValueError("results_cache_override must be one of 'all', 'none', or 'failed'")
        if sile_power is not None and not (math.isfinite(sile_power) and sile_power >= 0):
            raise ValueError("SILE requires a finite, nonnegative power")
        if not (math.isfinite(decoy_weight) and decoy_weight >= 0):
            raise ValueError("decoy_weight must be finite and nonnegative")
        if decoy_target_name is None and (decoy_target_dir is not None or decoy_weight != 1):
            raise ValueError("A decoy directory or weight requires decoy_target_name")
        if decoy_target_name is not None and (
            not decoy_target_name or decoy_target_name == target_name
        ):
            raise ValueError("Selectivity requires a distinct decoy target")

        from bap.benchmark.registers.pipelines import PIPELINE_REGISTRY
        from bap.pipeline.results_caches.disk_results_cache import GlobalDatasetDiskResultsCache

        if pipeline_name not in PIPELINE_REGISTRY:
            raise ValueError(f"Unknown BAP pipeline {pipeline_name!r}")
        target = _resolve_target(target_name, target_dir)
        decoy = None
        if decoy_target_name is not None:
            decoy = _resolve_target(decoy_target_name, decoy_target_dir)
            if target.name_tag == decoy.name_tag:
                raise ValueError("Selectivity requires distinct BAP target identifiers")

        factory = PIPELINE_REGISTRY[pipeline_name]
        self.pipeline = factory(targets=[target], **pipeline_options)
        self.decoy_pipeline = (
            factory(targets=[decoy], **pipeline_options) if decoy is not None else None
        )
        self.decoy_weight = decoy_weight
        self.results_cache = GlobalDatasetDiskResultsCache(results_cache_dir)
        self.results_cache_override = results_cache_override
        self.sile_power = sile_power

    def _objective(self, score_dict: dict) -> float:
        return score_dict.get("affinity_pred_value", float("nan"))

    def _score_pipeline(self, pipeline, smiles: list[str]) -> torch.Tensor:
        results = pipeline.run(
            smiles_list=smiles,
            results_cache=self.results_cache,
            results_cache_override=self.results_cache_override,
            progress_bar=False,
        )
        if len(results) != len(smiles):
            raise RuntimeError("BAP returned a different number of results than input SMILES")

        return torch.tensor(
            [self._objective(result.score_dict or {}) for result in results], dtype=torch.float64
        ).unsqueeze(-1)

    def _evaluate(self, smiles: list[str]) -> torch.Tensor:
        if not smiles:
            return torch.empty((0, 1), dtype=torch.float64)

        # BAP subprocesses need the GPU memory left idle after acquisition.
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        values = self._score_pipeline(self.pipeline, smiles)
        if self.decoy_pipeline is not None:
            values = values - self.decoy_weight * self._score_pipeline(self.decoy_pipeline, smiles)

        if self.sile_power is not None:
            counts = []
            for smi in smiles:
                molecule = Chem.MolFromSmiles(smi)
                counts.append(molecule.GetNumHeavyAtoms() if molecule is not None else 0)
            heavy_atoms = torch.tensor(counts, dtype=values.dtype).unsqueeze(-1)
            values = (values / heavy_atoms.pow(self.sile_power)).masked_fill(
                heavy_atoms == 0, float("nan")
            )

        return values.masked_fill(~torch.isfinite(values), float("nan"))
