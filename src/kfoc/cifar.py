"""Chunked prequential evaluation on CIFAR-100 features (Sec. 4.2, App. F)."""
import os

import numpy as np

from kfoc.data import make_cifar_stream
from kfoc.kalman import KalmanClassifier, _log_softmax
from kfoc.tracking import log

SETTINGS = ("stationary", "non_stationary")


def load_features(features_dir: str, seed: int):
    """Load the fixed backbone features and labels written by scripts/extract_features.py."""
    d = np.load(os.path.join(features_dir, f"train_seed{seed}.npz"))
    return d["x"].astype(np.float64), d["y"].astype(np.int64)


def preprocess(x: np.ndarray, bias: bool, normalize: bool) -> np.ndarray:
    """Apply the per-benchmark feature options of Table 3.

    Args:
        x: Raw features, shape (N, m).
        bias: Append a constant 1 feature.
        normalize: Divide the feature vector by the square root of its dimensionality.

    Returns:
        Processed features.
    """
    if normalize:
        x = x / np.sqrt(x.shape[1])
    if bias:
        x = np.hstack([x, np.ones((len(x), 1))])
    return x


class LinearSGD:
    """Baseline: softmax linear readout on the fixed features, one SGD step per chunk."""

    def __init__(self, dim: int, num_classes: int, lr: float):
        """
        Args:
            dim: Feature dimension.
            num_classes: Number of classes.
            lr: SGD learning rate.
        """
        self.W = np.zeros((dim, num_classes))
        self.lr = lr

    def predict_proba(self, Phi: np.ndarray) -> np.ndarray:
        """Class probabilities for a batch of features, shape (B, K)."""
        return np.exp(_log_softmax(Phi @ self.W))

    def update_chunk(self, Phi: np.ndarray, Y: np.ndarray, always_markov: bool = True) -> None:
        """One SGD step on the mean cross-entropy of the chunk."""
        G = self.predict_proba(Phi)
        G[np.arange(len(Y)), Y] -= 1.0
        self.W -= self.lr * Phi.T @ G / len(Y)


def build_learner(variant: dict, hp: dict, dim: int, num_classes: int, seed: int):
    """Instantiate a learner from a variant entry of the config and its hyperparameters."""
    if variant["method"] == "sgd":
        return LinearSGD(dim, num_classes, hp["lr"])
    learn = variant["learn_gamma"]
    return KalmanClassifier(dim, num_classes, hp["s2_w"], hp["s2"],
                            gamma_init=hp["gamma_init"] if learn else variant["gamma_init"],
                            lr_gamma=hp.get("lr_gamma", 0.0), learn_gamma=learn,
                            lr_alpha=hp.get("lr_alpha", 0.0), seed=seed)


def run_stream(x, y, order, learner, chunk_size: int, always_markov: bool,
               run=None, log_every: int = 50, num_tasks: int = 10) -> dict:
    """Test-then-train over the stream in chunks and collect metrics.

    Args:
        x: Processed features, shape (N, m).
        y: Labels, shape (N,).
        order: Stream order of example indices.
        learner: Object with ``predict_proba`` and ``update_chunk``.
        chunk_size: Examples revealed per step.
        always_markov: Transition type of App. F.2 (ignored by the SGD baseline).
        run: Optional W&B run.
        log_every: Log every this many chunks.
        num_tasks: Number of equal stream segments for per-task accuracy.

    Returns:
        Dict with the final average online accuracy, average log-probability and
        per-chunk curves (online accuracy, gamma).
    """
    correct, logp_sum, seen = 0, 0.0, 0
    acc_curve, gamma_curve, hits = [], [], np.zeros(len(order), dtype=bool)
    for c, start in enumerate(range(0, len(order), chunk_size)):
        idx = order[start : start + chunk_size]
        Phi, Y = x[idx], y[idx]
        P = learner.predict_proba(Phi)
        hit = P.argmax(axis=1) == Y
        hits[start : start + len(idx)] = hit
        correct += int(hit.sum())
        logp_sum += float(np.log(np.maximum(P[np.arange(len(Y)), Y], 1e-12)).sum())
        seen += len(idx)
        learner.update_chunk(Phi, Y, always_markov)
        acc_curve.append(correct / seen)
        gamma_curve.append(getattr(learner, "gamma", np.nan))
        if run is not None and (c + 1) % log_every == 0:
            log(run, {"avg_online_accuracy": correct / seen, "avg_log_prob": logp_sum / seen,
                      "gamma": gamma_curve[-1], "data_seen": seen}, step=seen)
    task_acc = [float(t.mean()) for t in np.array_split(hits, num_tasks)]
    return {"avg_online_accuracy": correct / seen, "avg_log_prob": logp_sum / seen,
            "acc_curve": np.array(acc_curve), "gamma_curve": np.array(gamma_curve),
            "task_accuracy": task_acc, "hits": hits}


def prepare(cfg: dict, setting: str, seed: int):
    """Load and preprocess features and build the stream order for one setting and seed."""
    x, y = load_features(cfg["data"]["features_dir"], seed)
    opts = cfg["features"][setting]
    x = preprocess(x, opts["bias"], opts["normalize"])
    order = make_cifar_stream(y, setting == "stationary", cfg["data"]["num_tasks"], seed)
    return x, y, order, opts["always_markov"]
