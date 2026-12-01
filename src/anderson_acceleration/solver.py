from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Callable, Sequence, Union

import numpy as np


ArrayLike = Union[Sequence[float], np.ndarray]
FixedPointMap = Callable[[np.ndarray], ArrayLike]


@dataclass(frozen=True)
class AndersonResult:
    """Result returned by :func:`anderson_accelerate`."""

    solution: np.ndarray
    converged: bool
    iterations: int
    residual_norm: float
    residual_history: tuple[float, ...]
    accelerated_steps: int
    guard_rejections: int
    history_restarts: int


def residual_diagnostics(
    residual_history: Sequence[float],
    *,
    stagnation_window: int = 5,
    improvement_tol: float = 1e-3,
) -> dict[str, float | int | bool]:
    values = _as_float_array(residual_history, "residual_history").reshape(-1)
    if np.any(values < 0):
        raise ValueError("residual_history norms must be non-negative")
    if stagnation_window < 1:
        raise ValueError("stagnation_window must be at least 1")
    if not np.isfinite(improvement_tol) or improvement_tol < 0:
        raise ValueError("improvement_tol must be finite and not negative")

    best_index = int(np.argmin(values))
    initial = float(values[0])
    final = float(values[-1])
    ratios = _residual_ratios(values)
    recent = values[-min(stagnation_window, len(values)) :]
    monotone = bool(np.all(np.diff(values) <= 1e-12))
    return {
        "iterations": int(len(values)),
        "initial_residual": initial,
        "final_residual": final,
        "best_residual": float(values[best_index]),
        "best_iteration": best_index + 1,
        "residual_reduction": float(initial / max(final, 1e-300)),
        "log10_residual_reduction": float(np.log10(max(initial, 1e-300) / max(final, 1e-300))),
        "last_residual_ratio": float(ratios[-1]) if ratios.size else 1.0,
        "median_residual_ratio": float(np.median(ratios)) if ratios.size else 1.0,
        "residual_increase_steps": int(np.count_nonzero(np.diff(values) > 0)),
        "worst_residual_growth": float(np.max(ratios)) if ratios.size else 1.0,
        "monotone_nonincreasing": monotone,
        "stagnated": bool(
            (recent[0] - recent[-1]) <= improvement_tol * max(recent[0], 1e-300)
        ),
    }


def project_iterations_to_tolerance(
    residual_history: Sequence[float],
    target: float,
    window: int = 5,
) -> dict[str, float | int | None]:
    values = _as_float_array(residual_history, "residual_history").reshape(-1)
    if np.any(values < 0):
        raise ValueError("residual_history norms must be non-negative")
    if target <= 0 or not np.isfinite(target):
        raise ValueError("target must be positive and finite")
    if window < 1:
        raise ValueError("window must be positive")
    ratios = _residual_ratios(values)
    factor = float(np.median(ratios[-window:])) if ratios.size else 1.0
    current = float(values[-1])
    if current <= target:
        projected: int | None = 0
    elif not 0.0 < factor < 1.0:
        projected = None
    else:
        projected = int(np.ceil(np.log(target / current) / np.log(factor)))
    return {
        "current_residual": current,
        "target_residual": float(target),
        "empirical_convergence_factor": factor,
        "projected_additional_iterations": projected,
    }


def mixing_diagnostics(
    residuals: Sequence[ArrayLike],
    regularization: float = 1e-12,
) -> dict[str, float | int]:
    if not residuals:
        raise ValueError("residuals must not be empty")
    if regularization < 0 or not np.isfinite(regularization):
        raise ValueError("regularization must be finite and non-negative")
    vectors = [_as_float_array(value, "residual").reshape(-1) for value in residuals]
    if len({vector.size for vector in vectors}) != 1:
        raise ValueError("residuals must have the same size")

    matrix = np.column_stack(vectors)
    gram = matrix.T @ matrix
    stabilized = gram + regularization * np.eye(len(vectors))
    coefficients = _mixing_coefficients(vectors, regularization)
    return {
        "history_size": len(vectors),
        "gram_condition_number": float(np.linalg.cond(stabilized)),
        "coefficient_sum": float(coefficients.sum()),
        "coefficient_l1_norm": float(np.linalg.norm(coefficients, ord=1)),
        "max_abs_coefficient": float(np.max(np.abs(coefficients))),
        "negative_coefficient_mass": float(np.abs(coefficients[coefficients < 0]).sum()),
        "residual_subspace_rank": int(np.linalg.matrix_rank(matrix)),
        "effective_history_size": float(
            1.0 / max(float(np.sum(coefficients**2)), 1e-300)
        ),
    }


def anderson_accelerate(
    fixed_point: FixedPointMap,
    x0: ArrayLike,
    *,
    memory: int = 5,
    beta: float = 1.0,
    regularization: float = 1e-12,
    tol: float = 1e-8,
    rtol: float = 0.0,
    max_iter: int = 100,
    residual_guard: bool = False,
    guard_factor: float = 1.25,
    restart_on_rejection: bool = True,
) -> AndersonResult:
    """Solve ``x = fixed_point(x)`` with Anderson acceleration.

    Parameters
    ----------
    fixed_point:
        Function that evaluates one ordinary fixed-point update.
    x0:
        Initial iterate. Scalars, vectors, and small dense arrays are accepted.
    memory:
        Number of previous residuals used in the least-squares mixing problem.
        ``memory=0`` falls back to ordinary fixed-point iteration.
    beta:
        Damping applied to the accelerated update. ``1.0`` uses the full
        Anderson step, while smaller positive values blend toward the current
        iterates.
    regularization:
        Small diagonal stabilizer for the residual Gram matrix.
    tol:
        Absolute residual tolerance.
    rtol:
        Relative residual tolerance. The stopping threshold is ``tol + rtol``
        times the larger norm of the current iterate and mapped iterate.
    max_iter:
        Maximum number of fixed-point evaluations.
    residual_guard:
        When true, one extra fixed-point evaluation is used to reject an
        accelerated candidate whose residual is much worse than the current
        Picard update.
    guard_factor:
        Allowed residual-growth factor for guarded accelerated candidates.
    restart_on_rejection:
        Clear the Anderson history after a guarded candidate is rejected. This
        prevents the same unstable residual subspace from immediately
        proposing another bad step.
    """

    _validate_options(
        memory,
        beta,
        regularization,
        tol,
        rtol,
        max_iter,
        guard_factor,
        residual_guard,
        restart_on_rejection,
    )

    x = _as_float_array(x0, "x0")
    original_shape = x.shape
    x_flat = x.reshape(-1)

    x_history: list[np.ndarray] = []
    g_history: list[np.ndarray] = []
    f_history: list[np.ndarray] = []
    residual_history: list[float] = []
    accelerated_steps = 0
    guard_rejections = 0
    history_restarts = 0
    last_evaluated = x_flat.copy()

    for iteration in range(1, max_iter + 1):
        last_evaluated = x_flat.copy()
        g = _evaluate_fixed_point(fixed_point, x_flat.reshape(original_shape), original_shape)
        g_flat = g.reshape(-1)
        residual = g_flat - x_flat
        residual_norm = float(np.linalg.norm(residual))
        residual_history.append(residual_norm)

        scale = max(float(np.linalg.norm(x_flat)), float(np.linalg.norm(g_flat)))
        if residual_norm <= tol + rtol * scale:
            return AndersonResult(
                solution=g.copy(),
                converged=True,
                iterations=iteration,
                residual_norm=residual_norm,
                residual_history=tuple(residual_history),
                accelerated_steps=accelerated_steps,
                guard_rejections=guard_rejections,
                history_restarts=history_restarts,
            )

        x_history.append(x_flat.copy())
        g_history.append(g_flat.copy())
        f_history.append(residual.copy())

        window = min(memory + 1, len(f_history))
        if memory == 0 or window == 1:
            x_flat = g_flat
        else:
            alpha = _mixing_coefficients(f_history[-window:], regularization)
            recent_x = np.column_stack(x_history[-window:])
            recent_g = np.column_stack(g_history[-window:])
            candidate = (1.0 - beta) * (recent_x @ alpha) + beta * (recent_g @ alpha)

            if not np.all(np.isfinite(candidate)):
                x_flat = g_flat
            elif residual_guard:
                x_flat, rejected = _guarded_candidate(
                    fixed_point,
                    candidate,
                    g_flat,
                    residual_norm,
                    original_shape,
                    guard_factor,
                )
                guard_rejections += int(rejected)
                accelerated_steps += int(not rejected)
                if rejected and restart_on_rejection:
                    x_history.clear()
                    g_history.clear()
                    f_history.clear()
                    history_restarts += 1
            else:
                x_flat = candidate
                accelerated_steps += 1

    return AndersonResult(
        solution=last_evaluated.reshape(original_shape).copy(),
        converged=False,
        iterations=max_iter,
        residual_norm=residual_history[-1],
        residual_history=tuple(residual_history),
        accelerated_steps=accelerated_steps,
        guard_rejections=guard_rejections,
        history_restarts=history_restarts,
    )


def _mixing_coefficients(residuals: Sequence[np.ndarray], regularization: float) -> np.ndarray:
    residual_matrix = np.column_stack(residuals)
    count = residual_matrix.shape[1]

    gram = residual_matrix.T @ residual_matrix
    if regularization:
        gram = gram + regularization * np.eye(count)

    augmented = np.empty((count + 1, count + 1), dtype=float)
    augmented[:count, :count] = gram
    augmented[:count, count] = 1.0
    augmented[count, :count] = 1.0
    augmented[count, count] = 0.0

    rhs = np.zeros(count + 1, dtype=float)
    rhs[count] = 1.0

    try:
        return np.linalg.solve(augmented, rhs)[:count]
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(augmented, rhs, rcond=None)[0][:count]


def _residual_ratios(values: np.ndarray) -> np.ndarray:
    if values.size < 2:
        return np.empty(0, dtype=float)
    previous = np.maximum(values[:-1], 1e-300)
    return values[1:] / previous


def _evaluate_fixed_point(
    fixed_point: FixedPointMap,
    x: np.ndarray,
    expected_shape: tuple[int, ...],
) -> np.ndarray:
    value = _as_float_array(fixed_point(x.copy()), "fixed_point(x)")

    if value.shape != expected_shape:
        raise ValueError(
            "fixed_point must return the same shape as x0: "
            f"expected {expected_shape}, got {value.shape}"
        )

    return value


def _guarded_candidate(
    fixed_point: FixedPointMap,
    candidate_flat: np.ndarray,
    fallback_flat: np.ndarray,
    current_residual_norm: float,
    original_shape: tuple[int, ...],
    guard_factor: float,
) -> tuple[np.ndarray, bool]:
    candidate = candidate_flat.reshape(original_shape)
    mapped = _evaluate_fixed_point(fixed_point, candidate, original_shape).reshape(-1)
    candidate_residual_norm = float(np.linalg.norm(mapped - candidate_flat))
    if candidate_residual_norm <= guard_factor * current_residual_norm:
        return candidate_flat, False
    return fallback_flat.copy(), True


def _as_float_array(value: ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.size == 0:
        raise ValueError(f"{name} must contain at least one value")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _validate_options(
    memory: int,
    beta: float,
    regularization: float,
    tol: float,
    rtol: float,
    max_iter: int,
    guard_factor: float,
    residual_guard: bool,
    restart_on_rejection: bool,
) -> None:
    if not isinstance(memory, Integral):
        raise ValueError("memory must be an integer")
    for name, value in (
        ("beta", beta),
        ("regularization", regularization),
        ("tol", tol),
        ("rtol", rtol),
        ("guard_factor", guard_factor),
    ):
        if not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if memory < 0:
        raise ValueError("memory must be non-negative")
    if not 0.0 < beta <= 1.0:
        raise ValueError("beta must be in the interval (0, 1]")
    if regularization < 0:
        raise ValueError("regularization must be non-negative")
    if tol <= 0:
        raise ValueError("tol must be positive")
    if rtol < 0:
        raise ValueError("rtol must be non-negative")
    if isinstance(max_iter, bool) or not isinstance(max_iter, Integral) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if guard_factor < 1.0:
        raise ValueError("guard_factor must be at least 1")
    if not isinstance(residual_guard, bool):
        raise ValueError("residual_guard must be a boolean")
    if not isinstance(restart_on_rejection, bool):
        raise ValueError("restart_on_rejection must be a boolean")
