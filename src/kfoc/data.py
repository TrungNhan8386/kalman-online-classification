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


def linear_regression_stream(num_steps: int, dim: int, frac_drift: float = 0.0,
                             switch_every: int = 400, noise_var: float = 1.0,
                             s2_w: float = 1.0, seed: int = 0):
    """Linear-Gaussian stream whose weights drift on only part of the coordinates.

    The first ``round(frac_drift * dim)`` weight coordinates are redrawn from the prior
    N(0, s2_w) every ``switch_every`` steps; the others never change. ``frac_drift = 0``
    gives a stationary stream.

    Args:
        num_steps: Length of the stream.
        dim: Feature dimension.
        frac_drift: Fraction of coordinates that drift.
        switch_every: Period of the abrupt changes of the drifting coordinates.
        noise_var: Variance of the observation noise.
        s2_w: Prior variance of the weights.
        seed: Seed of the generator.

    Returns:
        Tuple (X, y, f) with features (N, dim), targets (N,) and noiseless targets (N,).
    """
    rng = np.random.default_rng(seed)
    n_drift = int(round(frac_drift * dim))
    w = np.sqrt(s2_w) * rng.standard_normal(dim)
    X = rng.standard_normal((num_steps, dim))
    f = np.empty(num_steps)
    for t in range(num_steps):
        if n_drift and t > 0 and t % switch_every == 0:
            w[:n_drift] = np.sqrt(s2_w) * rng.standard_normal(n_drift)
        f[t] = X[t] @ w
    return X, f + np.sqrt(noise_var) * rng.standard_normal(num_steps), f


def make_partial_drift_stream(labels: np.ndarray, num_stable: int = 50, num_tasks: int = 5,
                              seed: int = 0):
    """CIFAR-100 stream where half of the classes are stationary and half arrive as tasks.

    Classes ``< num_stable`` are spread uniformly over the whole stream; the other classes
    are split into ``num_tasks`` consecutive tasks. Each position of the stream draws from
    the stable pool or the current task in proportion to their remaining sizes.

    Args:
        labels: Integer labels, shape (N,).
        num_stable: Number of stationary classes.
        num_tasks: Number of tasks for the remaining classes.
        seed: Seed of the shuffling.

    Returns:
        Index array giving the order of the stream.
    """
    rng = np.random.default_rng(seed)
    stable = list(rng.permutation(np.flatnonzero(labels < num_stable)))
    drifting = labels.max() + 1 - num_stable
    per_task = drifting // num_tasks
    tasks = [list(rng.permutation(np.flatnonzero((labels >= num_stable + t * per_task) &
                                                 (labels < num_stable + (t + 1) * per_task))))
             for t in range(num_tasks)]
    order = []
    stable_per_task = len(stable) // num_tasks
    for t in range(num_tasks):
        pool_s = [stable.pop() for _ in range(stable_per_task if t < num_tasks - 1 else len(stable))]
        pool_t = tasks[t]
        mix = np.array([0] * len(pool_s) + [1] * len(pool_t))
        rng.shuffle(mix)
        order += [pool_t.pop() if k else pool_s.pop() for k in mix]
    return np.array(order)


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
