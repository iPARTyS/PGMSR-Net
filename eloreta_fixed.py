import numpy as np


def make_eloreta_filter(gain, regu=0.05, max_iter=200, tol=1e-06):
    g = np.asarray(gain, dtype=np.float64)
    if g.ndim != 2 or min(g.shape) < 1 or (not np.isfinite(g).all()):
        raise ValueError("gain must be a finite, nonempty [sensors, sources] matrix")
    if (
        not np.isfinite(regu)
        or regu <= 0
        or max_iter < 1
        or (not np.isfinite(tol))
        or (tol <= 0)
    ):
        raise ValueError("regu, max_iter and tol must be positive")
    norms = np.linalg.norm(g, axis=0)
    if np.any(norms <= np.finfo(np.float64).tiny):
        raise ValueError("gain includes a zero-sensitivity source")
    n_sensors = g.shape[0]
    identity = np.eye(n_sensors)
    weights = np.ones(g.shape[1], dtype=np.float64)

    def inverse_for(w):
        inverse_weights = 1.0 / (w * (1.0 + 1e-06))
        weighted_transpose = inverse_weights[:, None] * g.T
        gram = g @ weighted_transpose
        alpha = float(regu * np.trace(gram) / n_sensors)
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("invalid regularization; check gain scaling")
        matrix = np.linalg.solve(gram + alpha * identity, identity)
        return (weighted_transpose, matrix, alpha)

    for iteration in range(1, max_iter + 1):
        previous = weights.copy()
        _, matrix, _ = inverse_for(previous)
        quadratic = np.einsum("mn,mn->n", g, matrix @ g)
        if np.any(quadratic <= 0) or not np.isfinite(quadratic).all():
            raise FloatingPointError(
                "invalid source weights; check gain and regularization"
            )
        weights = np.sqrt(quadratic)
        delta = float(np.linalg.norm(weights - previous) / np.linalg.norm(previous))
        if delta < tol:
            break
    weighted_transpose, matrix, alpha = inverse_for(weights)
    inverse = weighted_transpose @ matrix
    if not np.isfinite(inverse).all():
        raise FloatingPointError("non-finite eLORETA filter")
    return (
        inverse.astype(np.float32),
        {
            "method": "fixed-orientation eLORETA, trace-scaled regularization",
            "regu": float(regu),
            "max_iter": int(max_iter),
            "tol": float(tol),
            "iterations": iteration,
            "relative_weight_change": delta,
            "converged": bool(delta < tol),
            "final_alpha": alpha,
        },
    )
