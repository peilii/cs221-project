"""A small numpy MLP regressor whose weights export to the router plugin's YAML format."""

from __future__ import annotations

import numpy as np


def _init(sizes: list[int], rng: np.random.Generator) -> list[dict]:
    layers = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        layers.append(
            {
                "W": rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_out, fan_in)),
                "b": np.zeros(fan_out),
            }
        )
    return layers


def _forward(layers, x):
    """Return the activations of every layer; ReLU on all but the last."""
    acts = [x]
    h = x
    for i, layer in enumerate(layers):
        z = h @ layer["W"].T + layer["b"]
        h = np.maximum(z, 0.0) if i < len(layers) - 1 else z
        acts.append(h)
    return acts


def fit(
    x: np.ndarray,
    y: np.ndarray,
    *,
    hidden: tuple[int, ...] = (32, 32),
    epochs: int = 60,
    batch_size: int = 256,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    val_frac: float = 0.15,
    seed: int = 0,
    on_epoch=None,
) -> tuple[dict, dict]:
    """Fit y ~ MLP(standardize(x)) with Adam on squared error.

    Returns (plugin_params, history). `y` should already be in the space the router minimizes
    (here log TTFT), so the plugin's argmin picks the worker with the lowest predicted TTFT.
    `on_epoch(epoch, train_mse, val_mse)`, if given, is called after every epoch.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-6] = 1.0
    xs = (x - mean) / std

    idx = rng.permutation(len(xs))
    n_val = int(len(xs) * val_frac)
    val, tr = idx[:n_val], idx[n_val:]

    layers = _init([x.shape[1], *hidden, 1], rng)
    # Start the output bias at the target mean so early epochs learn structure, not offset.
    layers[-1]["b"][:] = y[tr].mean()
    m = [{k: np.zeros_like(v) for k, v in l.items()} for l in layers]
    v = [{k: np.zeros_like(v) for k, v in l.items()} for l in layers]
    b1, b2, eps, step = 0.9, 0.999, 1e-8, 0
    history = {"train_mse": [], "val_mse": []}

    for _ in range(epochs):
        rng.shuffle(tr)
        for start in range(0, len(tr), batch_size):
            batch = tr[start : start + batch_size]
            acts = _forward(layers, xs[batch])
            grad = 2.0 * (acts[-1] - y[batch]) / len(batch)
            step += 1
            for i in reversed(range(len(layers))):
                gW = grad.T @ acts[i] + weight_decay * layers[i]["W"]
                gb = grad.sum(axis=0)
                if i > 0:
                    grad = (grad @ layers[i]["W"]) * (acts[i] > 0)
                for key, g in (("W", gW), ("b", gb)):
                    m[i][key] = b1 * m[i][key] + (1 - b1) * g
                    v[i][key] = b2 * v[i][key] + (1 - b2) * g * g
                    mhat = m[i][key] / (1 - b1**step)
                    vhat = v[i][key] / (1 - b2**step)
                    layers[i][key] -= lr * mhat / (np.sqrt(vhat) + eps)
        history["train_mse"].append(float(np.mean((_forward(layers, xs[tr])[-1] - y[tr]) ** 2)))
        history["val_mse"].append(float(np.mean((_forward(layers, xs[val])[-1] - y[val]) ** 2)))
        if on_epoch is not None:  # progress display, e.g. scripts/demo.py
            on_epoch(len(history["train_mse"]), history["train_mse"][-1], history["val_mse"][-1])

    # Baseline: predicting the mean. R^2 tells whether the features explain TTFT at all.
    var = float(np.var(y[val])) or 1.0
    history["val_r2"] = 1.0 - history["val_mse"][-1] / var
    params = {
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "layers": [{"weight": l["W"].tolist(), "bias": l["b"].tolist()} for l in layers],
    }
    return params, history


def predict(params: dict, x: np.ndarray) -> np.ndarray:
    """Same computation as the Rust plugin, for checks and explanations."""
    width = len(params["feature_mean"])  # Models read a prefix of the feature vector.
    xs = (np.asarray(x, dtype=np.float64)[:, :width] - np.array(params["feature_mean"])) / np.array(
        params["feature_std"]
    )
    layers = [{"W": np.array(l["weight"]), "b": np.array(l["bias"])} for l in params["layers"]]
    return _forward(layers, xs)[-1].ravel()
