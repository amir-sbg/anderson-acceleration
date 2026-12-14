from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Optional

import numpy as np

from .ml import solve_tanh_equilibrium, tanh_equilibrium_diagnostics
from .solver import AndersonResult, anderson_accelerate, residual_diagnostics


@dataclass(frozen=True)
class EquilibriumWeights:
    recurrent_weight: np.ndarray
    input_weight: np.ndarray
    bias: np.ndarray


@dataclass(frozen=True)
class EquilibriumFeatureResult:
    hidden_states: np.ndarray
    iterations: tuple[int, ...]
    residuals: tuple[float, ...]
    convergence_rate: float


@dataclass(frozen=True)
class ReadoutResult:
    weights: np.ndarray
    bias: np.ndarray
    loss_history: tuple[float, ...]
    train_accuracy: float


@dataclass(frozen=True)
class SolverSweepRow:
    memory: int
    convergence_rate: float
    mean_iterations: float
    median_iterations: float
    max_residual: float
    hidden_state_std: float


@dataclass(frozen=True)
class RidgeFixedPointResult:
    weights: np.ndarray
    bias: float
    solver: AndersonResult
    residual_report: dict[str, float | int | bool]
    learning_rate: float


@dataclass(frozen=True)
class StandardizedFeatures:
    values: np.ndarray
    mean: np.ndarray
    scale: np.ndarray


def make_two_moons(
    n_samples: int = 160,
    noise: float = 0.08,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(n_samples, bool) or not isinstance(n_samples, Integral) or n_samples < 4:
        raise ValueError("n_samples must be an integer of at least 4")
    if not np.isfinite(noise) or noise < 0:
        raise ValueError("noise must be finite and non-negative")

    generator = np.random.default_rng(seed)
    outer_count = (n_samples + 1) // 2
    inner_count = n_samples // 2
    outer_angles = np.linspace(0.0, np.pi, outer_count)
    inner_angles = np.linspace(0.0, np.pi, inner_count)

    outer = np.column_stack([np.cos(outer_angles), np.sin(outer_angles)])
    inner = np.column_stack([1.0 - np.cos(inner_angles), 0.5 - np.sin(inner_angles)])
    inputs = np.vstack([outer, inner])
    labels = np.concatenate([np.zeros(outer_count, dtype=int), np.ones(inner_count, dtype=int)])
    inputs = inputs + generator.normal(0.0, noise, size=inputs.shape)

    order = generator.permutation(n_samples)
    return inputs[order], labels[order]


def make_equilibrium_weights(
    input_dim: int,
    hidden_dim: int = 24,
    recurrent_scale: float = 0.65,
    input_scale: float = 0.9,
    seed: int = 0,
) -> EquilibriumWeights:
    if input_dim < 1 or hidden_dim < 1:
        raise ValueError("input_dim and hidden_dim must be positive")
    if not np.isfinite(recurrent_scale) or recurrent_scale <= 0 or recurrent_scale >= 1:
        raise ValueError("recurrent_scale should stay in (0, 1) for a contraction-like map")
    if not np.isfinite(input_scale) or input_scale <= 0:
        raise ValueError("input_scale must be positive and finite")

    generator = np.random.default_rng(seed)
    recurrent = generator.normal(0.0, 1.0, size=(hidden_dim, hidden_dim))
    spectral_norm = np.linalg.svd(recurrent, compute_uv=False)[0]
    recurrent = recurrent / max(spectral_norm, 1e-8) * recurrent_scale
    input_weight = generator.normal(0.0, input_scale / np.sqrt(input_dim), size=(hidden_dim, input_dim))
    bias = generator.normal(0.0, 0.05, size=hidden_dim)
    return EquilibriumWeights(
        recurrent_weight=recurrent,
        input_weight=input_weight,
        bias=bias,
    )


def equilibrium_features(
    inputs: np.ndarray,
    weights: EquilibriumWeights,
    *,
    memory: int = 5,
    beta: float = 1.0,
    tol: float = 1e-7,
    max_iter: int = 80,
    residual_guard: bool = False,
    guard_factor: float = 1.25,
) -> EquilibriumFeatureResult:
    inputs = np.asarray(inputs, dtype=float)
    if inputs.ndim != 2 or 0 in inputs.shape:
        raise ValueError("inputs must be a non-empty two-dimensional matrix")
    if not np.all(np.isfinite(inputs)):
        raise ValueError("inputs must contain only finite values")
    _validate_equilibrium_weights(weights, input_dim=inputs.shape[1])

    hidden_states = []
    iterations = []
    residuals = []
    converged = 0
    for row in inputs:
        result = solve_tanh_equilibrium(
            row,
            weights.recurrent_weight,
            weights.input_weight,
            weights.bias,
            memory=memory,
            beta=beta,
            tol=tol,
            max_iter=max_iter,
            residual_guard=residual_guard,
            guard_factor=guard_factor,
        )
        hidden_states.append(result.hidden_state)
        iterations.append(result.solver.iterations)
        residuals.append(result.solver.residual_norm)
        converged += int(result.solver.converged)

    return EquilibriumFeatureResult(
        hidden_states=np.vstack(hidden_states),
        iterations=tuple(int(value) for value in iterations),
        residuals=tuple(float(value) for value in residuals),
        convergence_rate=float(converged / len(inputs)),
    )


def solver_memory_sweep(
    inputs: np.ndarray,
    weights: EquilibriumWeights,
    *,
    memories: tuple[int, ...] = (0, 1, 3, 5),
    beta: float = 1.0,
    tol: float = 1e-7,
    max_iter: int = 80,
    residual_guard: bool = False,
    guard_factor: float = 1.25,
) -> tuple[SolverSweepRow, ...]:
    if not memories:
        raise ValueError("memories must contain at least one value")
    if any(not isinstance(memory, Integral) or memory < 0 for memory in memories):
        raise ValueError("memories must be non-negative integers")

    rows = []
    for memory in memories:
        result = equilibrium_features(
            inputs,
            weights,
            memory=int(memory),
            beta=beta,
            tol=tol,
            max_iter=max_iter,
            residual_guard=residual_guard,
            guard_factor=guard_factor,
        )
        rows.append(
            SolverSweepRow(
                memory=int(memory),
                convergence_rate=result.convergence_rate,
                mean_iterations=float(np.mean(result.iterations)),
                median_iterations=float(np.median(result.iterations)),
                max_residual=float(max(result.residuals)),
                hidden_state_std=float(result.hidden_states.std()),
            )
        )
    return tuple(rows)


def equilibrium_stability_summary(
    hidden_states: np.ndarray,
    recurrent_weight: np.ndarray,
) -> dict[str, float | int]:
    """Aggregate local contraction diagnostics over a batch of equilibria."""

    states = np.asarray(hidden_states, dtype=float)
    recurrent = np.asarray(recurrent_weight, dtype=float)
    if states.ndim != 2 or 0 in states.shape:
        raise ValueError("hidden_states must be a non-empty matrix")
    if recurrent.shape != (states.shape[1], states.shape[1]):
        raise ValueError("recurrent_weight must match the hidden dimension")
    if not np.all(np.isfinite(states)) or not np.all(np.isfinite(recurrent)):
        raise ValueError("stability inputs must contain only finite values")

    diagnostics = [
        tanh_equilibrium_diagnostics(state, recurrent)
        for state in states
    ]
    local_norms = np.asarray([row.local_jacobian_norm for row in diagnostics])
    spectral_radii = np.asarray(
        [row.local_jacobian_spectral_radius for row in diagnostics]
    )
    margins = 1.0 - local_norms
    return {
        "samples": len(diagnostics),
        "mean_local_jacobian_norm": float(local_norms.mean()),
        "max_local_jacobian_norm": float(local_norms.max()),
        "mean_spectral_radius": float(spectral_radii.mean()),
        "max_spectral_radius": float(spectral_radii.max()),
        "minimum_contraction_margin": float(margins.min()),
        "norm_contractive_fraction": float(np.mean(local_norms < 1.0)),
        "spectral_radius_stable_fraction": float(np.mean(spectral_radii < 1.0)),
    }


def standardize_features(
    features: np.ndarray,
    *,
    mean: np.ndarray | None = None,
    scale: np.ndarray | None = None,
) -> StandardizedFeatures:
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or 0 in x.shape:
        raise ValueError("features must be a non-empty two-dimensional matrix")
    if not np.all(np.isfinite(x)):
        raise ValueError("features must contain only finite values")

    fitted_mean = x.mean(axis=0) if mean is None else np.asarray(mean, dtype=float)
    fitted_scale = x.std(axis=0) if scale is None else np.asarray(scale, dtype=float)
    if fitted_mean.shape != (x.shape[1],) or fitted_scale.shape != (x.shape[1],):
        raise ValueError("mean and scale must match the feature dimension")
    if not np.all(np.isfinite(fitted_mean)) or not np.all(np.isfinite(fitted_scale)):
        raise ValueError("mean and scale must contain only finite values")
    if np.any(fitted_scale < 0):
        raise ValueError("scale must be non-negative")

    safe_scale = np.where(fitted_scale > 0, fitted_scale, 1.0)
    return StandardizedFeatures(
        values=(x - fitted_mean) / safe_scale,
        mean=fitted_mean.copy(),
        scale=safe_scale.copy(),
    )


def fit_ridge_fixed_point(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    l2_penalty: float = 1e-3,
    learning_rate: float | None = None,
    memory: int = 5,
    beta: float = 1.0,
    tol: float = 1e-8,
    max_iter: int = 100,
) -> RidgeFixedPointResult:
    x, y = _regression_arrays(features, targets)
    if not np.isfinite(l2_penalty) or l2_penalty < 0:
        raise ValueError("l2_penalty must be finite and non-negative")

    design = np.column_stack([x, np.ones(len(x), dtype=float)])
    penalty = np.ones(design.shape[1], dtype=float)
    penalty[-1] = 0.0
    if learning_rate is None:
        lipschitz = np.linalg.svd(design, compute_uv=False)[0] ** 2 / len(x)
        learning_rate = 0.9 / max(float(lipschitz + l2_penalty), 1e-12)
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")

    def fixed_point(theta: np.ndarray) -> np.ndarray:
        residual = design @ theta - y
        gradient = design.T @ residual / len(x) + l2_penalty * penalty * theta
        return theta - learning_rate * gradient

    solver = anderson_accelerate(
        fixed_point,
        np.zeros(design.shape[1], dtype=float),
        memory=memory,
        beta=beta,
        tol=tol,
        max_iter=max_iter,
        residual_guard=True,
    )
    return RidgeFixedPointResult(
        weights=solver.solution[:-1].copy(),
        bias=float(solver.solution[-1]),
        solver=solver,
        residual_report=residual_diagnostics(solver.residual_history),
        learning_rate=float(learning_rate),
    )


def fit_softmax_readout(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    num_classes: Optional[int] = None,
    learning_rate: float = 0.25,
    epochs: int = 350,
    weight_decay: float = 1e-3,
    seed: int = 0,
) -> ReadoutResult:
    x, y, classes = _classification_arrays(features, labels, num_classes)
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if not np.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")

    generator = np.random.default_rng(seed)
    weights = generator.normal(0.0, 0.02, size=(x.shape[1], classes))
    bias = np.zeros(classes, dtype=float)
    targets = np.eye(classes)[y]
    loss_history = []

    for _ in range(epochs):
        logits = x @ weights + bias
        probabilities = _softmax(logits)
        loss = -np.mean(np.log(probabilities[np.arange(len(y)), y] + 1e-12))
        loss += 0.5 * weight_decay * float(np.sum(weights**2))
        loss_history.append(float(loss))

        gradient = (probabilities - targets) / len(y)
        weights -= learning_rate * (x.T @ gradient + weight_decay * weights)
        bias -= learning_rate * gradient.sum(axis=0)

    accuracy = readout_accuracy(x, y, weights, bias)
    return ReadoutResult(
        weights=weights,
        bias=bias,
        loss_history=tuple(loss_history),
        train_accuracy=accuracy,
    )


def readout_predict(features: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=float)
    weights = np.asarray(weights, dtype=float)
    bias = np.asarray(bias, dtype=float)
    if features.ndim != 2:
        raise ValueError("features must be two-dimensional")
    if weights.ndim != 2 or bias.ndim != 1:
        raise ValueError("weights must be a matrix and bias must be a vector")
    if features.shape[1] != weights.shape[0] or weights.shape[1] != bias.shape[0]:
        raise ValueError("readout shapes are inconsistent")
    if not (
        np.all(np.isfinite(features))
        and np.all(np.isfinite(weights))
        and np.all(np.isfinite(bias))
    ):
        raise ValueError("readout inputs must contain only finite values")
    return np.argmax(features @ weights + bias, axis=1)


def readout_probabilities(
    features: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
) -> np.ndarray:
    features = np.asarray(features, dtype=float)
    weights = np.asarray(weights, dtype=float)
    bias = np.asarray(bias, dtype=float)
    readout_predict(features, weights, bias)
    return _softmax(features @ weights + bias)


def readout_probability_metrics(
    features: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    *,
    calibration_bins: int = 10,
) -> dict[str, float]:
    if calibration_bins < 2:
        raise ValueError("calibration_bins must be at least 2")
    probabilities = readout_probabilities(features, weights, bias)
    raw_labels = np.asarray(labels)
    if not np.issubdtype(raw_labels.dtype, np.integer):
        raise ValueError("labels must contain integer class ids")
    labels = raw_labels.astype(int, copy=False)
    if labels.ndim != 1 or labels.shape[0] != probabilities.shape[0]:
        raise ValueError("labels must be one-dimensional and match features")
    if np.any(labels < 0) or np.any(labels >= probabilities.shape[1]):
        raise ValueError("labels are outside the readout class range")

    predictions = np.argmax(probabilities, axis=1)
    confidence = np.max(probabilities, axis=1)
    targets = np.eye(probabilities.shape[1])[labels]
    entropy = -np.sum(
        probabilities * np.log(np.clip(probabilities, 1e-12, 1.0)),
        axis=1,
    )
    edges = np.linspace(0.0, 1.0, calibration_bins + 1)
    assignments = np.minimum(
        np.digitize(confidence, edges[1:-1]),
        calibration_bins - 1,
    )
    calibration_error = 0.0
    for index in range(calibration_bins):
        mask = assignments == index
        if np.any(mask):
            calibration_error += float(np.mean(mask)) * abs(
                float(np.mean(predictions[mask] == labels[mask]))
                - float(np.mean(confidence[mask]))
            )
    return {
        "accuracy": float(np.mean(predictions == labels)),
        "negative_log_likelihood": float(
            -np.mean(np.log(np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1.0)))
        ),
        "multiclass_brier_score": float(np.mean(np.sum((probabilities - targets) ** 2, axis=1))),
        "mean_confidence": float(np.mean(confidence)),
        "mean_entropy": float(np.mean(entropy)),
        "expected_calibration_error": float(calibration_error),
    }


def readout_accuracy(
    features: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
) -> float:
    predictions = readout_predict(features, weights, bias)
    labels = np.asarray(labels, dtype=int)
    if predictions.shape != labels.shape:
        raise ValueError("predictions and labels must have the same shape")
    return float(np.mean(predictions == labels))


def _validate_equilibrium_weights(weights: EquilibriumWeights, input_dim: int) -> None:
    recurrent = np.asarray(weights.recurrent_weight, dtype=float)
    input_weight = np.asarray(weights.input_weight, dtype=float)
    bias = np.asarray(weights.bias, dtype=float)
    if recurrent.ndim != 2 or recurrent.shape[0] != recurrent.shape[1]:
        raise ValueError("recurrent_weight must be a square matrix")
    if input_weight.shape != (recurrent.shape[0], input_dim):
        raise ValueError("input_weight shape does not match hidden and input dimensions")
    if bias.shape != (recurrent.shape[0],):
        raise ValueError("bias length must match hidden dimension")
    if not (
        np.all(np.isfinite(recurrent))
        and np.all(np.isfinite(input_weight))
        and np.all(np.isfinite(bias))
    ):
        raise ValueError("equilibrium weights must contain only finite values")


def _classification_arrays(
    features: np.ndarray,
    labels: np.ndarray,
    num_classes: Optional[int],
) -> tuple[np.ndarray, np.ndarray, int]:
    x = np.asarray(features, dtype=float)
    raw_labels = np.asarray(labels)
    if not np.issubdtype(raw_labels.dtype, np.integer):
        raise ValueError("labels must contain integer class ids")
    y = raw_labels.astype(int, copy=False)
    if x.ndim != 2 or 0 in x.shape:
        raise ValueError("features must be a non-empty two-dimensional matrix")
    if y.ndim != 1 or y.shape[0] != x.shape[0]:
        raise ValueError("labels must be one-dimensional and match features")
    if y.size == 0 or np.any(y < 0):
        raise ValueError("labels must be non-negative")
    classes = int(y.max() + 1) if num_classes is None else int(num_classes)
    if classes < 2:
        raise ValueError("num_classes must be at least 2")
    if np.any(y >= classes):
        raise ValueError("labels must be smaller than num_classes")
    return x, y, classes


def _regression_arrays(features: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(features, dtype=float)
    y = np.asarray(targets, dtype=float)
    if x.ndim != 2 or 0 in x.shape:
        raise ValueError("features must be a non-empty two-dimensional matrix")
    if y.ndim != 1 or y.shape[0] != x.shape[0]:
        raise ValueError("targets must be one-dimensional and match features")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("features and targets must contain only finite values")
    return x, y


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)
