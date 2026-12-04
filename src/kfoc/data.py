from typing import Iterator, Tuple

import numpy as np


def drifting_linear_stream(
    num_steps: int,
    dim: int,
    num_classes: int = 2,
    drift: str = "gradual",
    drift_scale: float = 0.05,
    switch_every: int = 1000,
    seed: int = 0,
) -> Iterator[Tuple[np.ndarray, int]]:
    """Yield (x, y) pairs whose labels come from a softmax-linear model with drifting weights.

    Args:
        num_steps: Length of the stream.
        dim: Input dimension.
        num_classes: Number of classes.
        drift: "gradual" (random walk on the weights), "abrupt" (weights resampled
            every ``switch_every`` steps) or "none" (stationary).
        drift_scale: Standard deviation of the per-step random-walk increment.
        switch_every: Period of abrupt weight changes.
        seed: Seed of the generator.

    Yields:
        x of shape (dim,) and an integer label y.
    """
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(num_classes, dim))
    for t in range(num_steps):
        if drift == "gradual":
            W = W + drift_scale * rng.normal(size=W.shape)
        elif drift == "abrupt" and t > 0 and t % switch_every == 0:
            W = rng.normal(size=W.shape)
        x = rng.normal(size=dim)
        logits = W @ x
        p = np.exp(logits - logits.max())
        p /= p.sum()
        y = int(rng.choice(num_classes, p=p))
        yield x, y


TIME_SERIES_MEANS = (1.3, 1.0, 1.3, 0.95, 0.6, 0.25, 0.8, 0.5)
TIME_SERIES_CHANGE_POINTS = (451, 709, 958, 1547, 2147, 2769, 2957)


def piecewise_constant_series(length: int = 3058, noise_var: float = 0.01, seed: int = 0):
    """Piecewise-constant noisy time series of App. E of the paper.

    Args:
        length: Number of observations (3058 in the paper).
        noise_var: Variance of the additive Gaussian noise.
        seed: Seed of the noise.

    Returns:
        Tuple (y, mean) of arrays of shape (length,): observations and true segment means.
    """
    bounds = (0,) + TIME_SERIES_CHANGE_POINTS + (length,)
    mean = np.concatenate([np.full(b - a, mu) for a, b, mu in
                           zip(bounds[:-1], bounds[1:], TIME_SERIES_MEANS)])
    rng = np.random.default_rng(seed)
    return mean + np.sqrt(noise_var) * rng.standard_normal(length), mean


def make_cifar_stream(labels: np.ndarray, stationary: bool, num_tasks: int = 10, seed: int = 0):
    """Order CIFAR-100 training indices into a stationary or class-incremental stream.

    Args:
        labels: Integer fine labels, shape (N,).
        stationary: If True, a random permutation of all examples (one pass).
            If False, task-agnostic Split-CIFAR100: classes are split into ``num_tasks``
            consecutive groups (label order 0-9, 10-19, ...), each group shuffled internally.
        num_tasks: Number of tasks for the non-stationary stream.
        seed: Seed of the shuffling.

    Returns:
        Index array of shape (N,) giving the order of the stream.
    """
    rng = np.random.default_rng(seed)
    if stationary:
        return rng.permutation(len(labels))
    per_task = (labels.max() + 1) // num_tasks
    order = []
    for t in range(num_tasks):
        idx = np.flatnonzero(labels // per_task == t)
        order.append(rng.permutation(idx))
    return np.concatenate(order)


def partial_shift_stream(labels: np.ndarray, num_new_tasks: int, seed: int):
    """Order CIFAR-100 indices so that even labels are always present and odd labels arrive in tasks.

    Args:
        labels: Integer fine labels, shape (N,).
        num_new_tasks: Number of segments; the 50 odd labels are split into this many
            consecutive groups (1, 3, ..., 19 first).
        seed: Seed of the shuffling.

    Returns:
        Tuple (order, stable): index array of shape (N,) and a boolean array of shape (N,)
        telling, for each stream position, whether the example belongs to a stable class.
    """
    rng = np.random.default_rng(seed)
    stable_parts = [[] for _ in range(num_new_tasks)]
    for c in np.arange(0, labels.max() + 1, 2):          # stratified: 1/num_new_tasks of each class
        for t, part in enumerate(np.array_split(rng.permutation(np.flatnonzero(labels == c)), num_new_tasks)):
            stable_parts[t].append(part)
    stable_parts = [np.concatenate(p) for p in stable_parts]
    new_labels = np.arange(1, labels.max() + 1, 2)
    new_groups = np.array_split(new_labels, num_new_tasks)
    order = []
    for t in range(num_new_tasks):
        seg = np.concatenate([stable_parts[t], np.flatnonzero(np.isin(labels, new_groups[t]))])
        order.append(rng.permutation(seg))
    order = np.concatenate(order)
    return order, labels[order] % 2 == 0


def load_cifar100(hf_dataset: str = "uoft-cs/cifar100", split: str = "train"):
    """Download CIFAR-100 from Hugging Face.

    Args:
        hf_dataset: Dataset id on the Hugging Face Hub.
        split: "train" or "test".

    Returns:
        A ``datasets.Dataset`` with an ``img`` column and label columns.
    """
    from datasets import load_dataset

    return load_dataset(hf_dataset, split=split)
