from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

import torch

from molbo.acqf_optimizer.base import OptimizationResult
from molbo.bo.logger import Logger
from molbo.bo.metrics import MetricsList


def _concat(a: Any, b: Any) -> Any:
    """Append b onto a in whatever representation a uses.

    Tensors are concatenated (with b detached and moved to CPU); lists (e.g. SMILES strings) are extended.
    """
    if torch.is_tensor(a):
        return torch.cat([a, b.detach().cpu()])
    return list(a) + list(b)


class History:
    """Stores and manages the history of a BO run.

    Handles observation storage, metrics computation, logging, and checkpointing.

    Metric objects compute from recorded observations or the latest prediction
    record. MetricsList combines their values; History records and logs them.

    Candidate inputs (X_init, X_observed) are representation-agnostic: feature tensors
    for continuous domains, or lists of general representations (e.g. SMILES).

    Args:
        X_init: (n_init, d) initial training inputs
        y_init: (n_init, 1) initial training targets
        observed_indices: Pool indices of initial observations (pool setting only)
        metrics: Optional MetricsList containing Metric instances.
        logger: Logger instance for live logging
        checkpoint_path: If set, save history to this path every checkpoint_freq iterations
        checkpoint_freq: How often to checkpoint (in iterations)
        successful_indices: Pool indices aligned with y_init. Inferred when all initial attempts succeeded.
    """

    def __init__(
        self,
        X_init: Any,
        y_init: torch.Tensor,
        observed_indices: Optional[List[int]] = None,
        metrics: Optional[MetricsList] = None,
        logger: Optional[Logger] = None,
        checkpoint_path: Optional[Path] = None,
        checkpoint_freq: int = 1,
        successful_indices: Optional[List[int]] = None,
    ):
        self.X_init = X_init
        self.y_init = y_init
        self.observed_indices = list(observed_indices) if observed_indices else []
        if successful_indices is None and len(self.observed_indices) == len(y_init):
            successful_indices = self.observed_indices
        self.successful_indices = list(successful_indices) if successful_indices else []
        self.n_initial_attempts = len(self.observed_indices)
        self.metrics = metrics if metrics is not None else MetricsList()
        self.logger = logger
        self.checkpoint_path = checkpoint_path
        self.checkpoint_freq = checkpoint_freq

        # Accumulated during run. X_observed mirrors the representation of X_init.
        self.X_observed = [] if isinstance(X_init, list) else torch.tensor([], dtype=X_init.dtype)
        self.y_observed = torch.tensor([], dtype=y_init.dtype)
        self.acq_vals = []
        self.iteration = []
        self.surrogate_loss = []
        self.optimization_time = []
        self.metrics_history = []
        self.predictions = None
        self.termination_reason = None

    # ------------------------------------------------------------------
    # Core update
    # ------------------------------------------------------------------

    def update(
        self,
        result: OptimizationResult,
        new_y: torch.Tensor,
        surrogate_loss: float,
        iteration: int,
        observed_indices: Optional[List[int]] = None,
    ) -> None:
        """Update history with the results of one BO iteration.

        Args:
            result: Output of AcqfOptimizer.optimize()
            new_y: (q, 1) successful oracle evaluations for the proposed candidates
            surrogate_loss: Current surrogate model loss
            iteration: Current iteration index
            observed_indices: Indices of evaluated candidates (pool setting only), including failed attempts.
        """
        # The supplied loss belongs to the model fit before this batch.
        fit_n_attempted = self.n_attempted
        n_train = self.n_successful

        # Append observations
        self.X_observed = _concat(self.X_observed, result.new_X)
        self.y_observed = _concat(self.y_observed, new_y)

        # Scalar bookkeeping
        self.acq_vals.extend(result.acq_val.reshape(-1).tolist())
        self.iteration.append(iteration)
        self.surrogate_loss.append(surrogate_loss)
        self.optimization_time.append(result.optimization_time)

        # Pool-setting indices
        if observed_indices is not None:
            self.observed_indices.extend(observed_indices)
            if self.successful_indices is not None:
                self.successful_indices.extend(result.observed_indices)

        # Compute metrics
        metrics_dict = {
            "n_attempted": self.n_attempted,
            "n_successful": self.n_successful,
            "fit_n_attempted": fit_n_attempted,
            "n_train": n_train,
            "iteration": iteration,
            "n_observed": self.n_observed,
            "optimization_time": result.optimization_time,
            "surrogate/loss": surrogate_loss,
        }
        metrics_dict.update(self.metrics.compute_metrics(self))
        self.metrics_history.append(metrics_dict)

        # Log metrics
        if self.logger is not None:
            self.logger.log(metrics_dict)

        # Checkpoint
        if self.checkpoint_path is not None and (iteration + 1) % self.checkpoint_freq == 0:
            self.save(self.checkpoint_path)

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def start_iteration(self) -> int:
        """Iteration to resume from. Zero for a fresh history, correct on resume."""
        return len(self.iteration)

    @property
    def n_observed(self) -> int:
        """Total observations so far (not including initialization)."""
        return self.y_observed.shape[0]

    @property
    def n_attempted(self) -> int:
        """Pool attempts including initialization/failures; observations otherwise."""
        return len(self.observed_indices) if self.observed_indices else self.n_successful

    @property
    def n_successful(self) -> int:
        return len(self.y_init) + self.n_observed

    @property
    def X_all(self) -> Any:
        """All observed inputs: init + BO iterations."""
        return _concat(self.X_init, self.X_observed)

    @property
    def y_all(self) -> torch.Tensor:
        """All observed targets: init + BO iterations."""
        return torch.cat([self.y_init, self.y_observed])

    @property
    def best_observed(self) -> float:
        """Best target value seen so far."""
        return self.y_all.max().item()

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save(self, path: Path) -> None:
        """Save history and RNG state to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(
            {
                "X_init": self.X_init,
                "y_init": self.y_init,
                "X_observed": self.X_observed,
                "y_observed": self.y_observed,
                "observed_indices": self.observed_indices,
                "acq_vals": self.acq_vals,
                "iteration": self.iteration,
                "surrogate_loss": self.surrogate_loss,
                "optimization_time": self.optimization_time,
                "metrics_history": self.metrics_history,
                "successful_indices": self.successful_indices,
                "n_initial_attempts": self.n_initial_attempts,
                "predictions": self.predictions,
                "termination_reason": self.termination_reason,
                "rng_state": torch.get_rng_state(),
                "cuda_rng_state": (
                    torch.cuda.get_rng_state() if torch.cuda.is_available() else None
                ),
            },
            temporary,
        )
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path, **kwargs) -> Optional[History]:
        """Load history from disk and restore RNG state.

        Additional keyword arguments are forwarded to __init__ (e.g. metrics, logger).
        Returns None if the checkpoint does not exist.
        """
        path = Path(path)
        if not path.exists():
            return None

        data = torch.load(path, weights_only=False)

        torch.set_rng_state(data["rng_state"])
        if data.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(data["cuda_rng_state"])

        history = cls(
            X_init=data["X_init"],
            y_init=data["y_init"],
            observed_indices=data["observed_indices"],
            **kwargs,
        )
        history.X_observed = data["X_observed"]
        history.y_observed = data["y_observed"]
        history.acq_vals = data["acq_vals"]
        history.iteration = data["iteration"]
        # Was model_loss in checkpoints saved before v0.4.0
        history.surrogate_loss = data.get("surrogate_loss", data.get("model_loss", []))
        history.optimization_time = data["optimization_time"]
        history.metrics_history = data.get("metrics_history", [])
        history.successful_indices = data.get("successful_indices")
        history.n_initial_attempts = data.get("n_initial_attempts")

        # Backward compatibility; infer pool identities only when all attempts succeeded.
        if (
            "successful_indices" not in data
            and len(history.observed_indices) == history.n_successful
        ):
            history.successful_indices = list(history.observed_indices)
            history.n_initial_attempts = len(history.y_init)

        history.predictions = data.get("predictions")
        history.termination_reason = data.get("termination_reason")

        return history
