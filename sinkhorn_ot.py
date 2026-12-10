"""
Minimal Sinkhorn-Knopp optimal transport solver for 2D point-cloud matching.
"""
import numpy as np


def sinkhorn(cost: np.ndarray, reg: float = 0.05, n_iters: int = 50) -> np.ndarray:
    K = np.exp(-cost / reg)
    u = np.ones(cost.shape[0]) / cost.shape[0]
    v = np.ones(cost.shape[1]) / cost.shape[1]
    for _ in range(n_iters):
        u = (1.0 / cost.shape[0]) / (K @ v + 1e-12)
        v = (1.0 / cost.shape[1]) / (K.T @ u + 1e-12)
    return np.diag(u) @ K @ np.diag(v)


def main():
    rng = np.random.default_rng(42)
    src = rng.normal(0.0, 1.0, size=(20, 2))
    tgt = src + np.array([1.5, -0.5]) + rng.normal(0.0, 0.05, size=(20, 2))
    cost = np.sum((src[:, None, :] - tgt[None, :, :]) ** 2, axis=-1)
    plan = sinkhorn(cost)
    ot_loss = float(np.sum(plan * cost))
    print(f"Sinkhorn OT transport cost: {ot_loss:.4f}")


if __name__ == "__main__":
    main()
