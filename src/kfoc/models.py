import numpy as np


def softmax(z: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis."""
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class OnlineSGDClassifier:
    """Baseline: multinomial logistic regression trained with one SGD step per example."""

    def __init__(self, dim: int, num_classes: int, lr: float = 0.1):
        """
        Args:
            dim: Input dimension.
            num_classes: Number of classes.
            lr: SGD learning rate.
        """
        self.W = np.zeros((num_classes, dim))
        self.b = np.zeros(num_classes)
        self.lr = lr

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Return class probabilities for a single input x of shape (dim,)."""
        return softmax(self.W @ x + self.b)

    def update(self, x: np.ndarray, y: int) -> None:
        """Take one SGD step on the cross-entropy loss of (x, y)."""
        g = self.predict_proba(x)
        g[y] -= 1.0
        self.W -= self.lr * np.outer(g, x)
        self.b -= self.lr * g


def build_model(method: str, dim: int, num_classes: int, **kwargs):
    """Instantiate a per-example online learner by name (only "sgd"; the Kalman filter lives in kfoc.kalman)."""
    if method == "sgd":
        return OnlineSGDClassifier(dim, num_classes, lr=kwargs.get("lr", 0.1))
    raise ValueError(f"Unknown method: {method}")
