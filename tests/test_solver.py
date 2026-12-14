import numpy as np
import pytest

from anderson_acceleration import (
    anderson_accelerate,
    check_tanh_input_gradient,
    mixing_diagnostics,
    project_iterations_to_tolerance,
    residual_diagnostics,
    solve_tanh_adjoint,
    solve_tanh_equilibrium,
    tanh_equilibrium_diagnostics,
    tanh_equilibrium_jvp,
    tanh_implicit_input_gradient,
    tanh_implicit_parameter_gradients,
)
from anderson_acceleration.experiments import (
    EquilibriumWeights,
    equilibrium_features,
    equilibrium_stability_summary,
    fit_ridge_fixed_point,
    fit_softmax_readout,
    make_equilibrium_weights,
    make_two_moons,
    readout_accuracy,
    readout_probabilities,
    readout_probability_metrics,
    readout_predict,
    solver_memory_sweep,
    standardize_features,
)


@pytest.mark.parametrize("noise", [float("nan"), float("inf"), -0.1])
def test_two_moons_rejects_invalid_noise(noise: float) -> None:
    with pytest.raises(ValueError, match="noise"):
        make_two_moons(noise=noise)


@pytest.mark.parametrize("n_samples", [3, 4.5, True])
def test_two_moons_rejects_invalid_sample_counts(n_samples: object) -> None:
    with pytest.raises(ValueError, match="n_samples"):
        make_two_moons(n_samples=n_samples)  # type: ignore[arg-type]


@pytest.mark.parametrize("setting,value", [
    ("recurrent_scale", float("nan")),
    ("input_scale", float("inf")),
])
def test_equilibrium_weight_init_rejects_nonfinite_scales(setting: str, value: float) -> None:
    with pytest.raises(ValueError, match=setting):
        make_equilibrium_weights(input_dim=2, **{setting: value})


def test_equilibrium_feature_batch_rejects_nonfinite_inputs() -> None:
    weights = make_equilibrium_weights(input_dim=2, hidden_dim=3)
    with pytest.raises(ValueError, match="inputs must contain only finite values"):
        equilibrium_features(np.array([[0.1, 0.2], [float("nan"), 0.3]]), weights)


@pytest.mark.parametrize("setting,value", [
    ("l2_penalty", float("nan")),
    ("learning_rate", float("inf")),
])
def test_ridge_fixed_point_rejects_nonfinite_optimizer_settings(setting: str, value: float) -> None:
    with pytest.raises(ValueError, match=setting):
        fit_ridge_fixed_point(np.array([[1.0], [2.0]]), np.array([1.0, 2.0]), **{setting: value})


@pytest.mark.parametrize("setting,value", [
    ("learning_rate", float("nan")),
    ("weight_decay", float("inf")),
])
def test_softmax_readout_rejects_nonfinite_optimizer_settings(setting: str, value: float) -> None:
    with pytest.raises(ValueError, match=setting):
        fit_softmax_readout(
            np.array([[0.0], [1.0]]), np.array([0, 1]), **{setting: value}
        )


def test_softmax_readout_rejects_fractional_class_labels() -> None:
    with pytest.raises(ValueError, match="integer"):
        fit_softmax_readout(
            np.array([[0.0], [1.0]]), np.array([0.5, 1.0])
        )


def test_cosine_fixed_point_needs_fewer_steps_than_picard() -> None:
    plain = anderson_accelerate(
        np.cos,
        np.array([1.0]),
        memory=0,
        tol=1e-10,
        max_iter=100,
    )
    result = anderson_accelerate(
        np.cos,
        np.array([1.0]),
        memory=4,
        tol=1e-10,
        max_iter=50,
    )

    assert plain.converged
    assert result.converged
    assert result.iterations < plain.iterations
    assert result.solution[0] == pytest.approx(0.7390851332, abs=1e-8)


def test_iteration_budget_returns_state_whose_residual_was_measured() -> None:
    fixed_point = lambda x: 0.5 * x + 1.0
    result = anderson_accelerate(fixed_point, np.array([0.0]), memory=0, max_iter=2)

    assert not result.converged
    assert result.solution[0] == pytest.approx(1.0)
    assert result.residual_norm == pytest.approx(np.linalg.norm(fixed_point(result.solution) - result.solution))


def test_residual_diagnostics_flag_unstable_steps() -> None:
    report = residual_diagnostics([1.0, 0.5, 1.5, 0.25])
    assert report["residual_increase_steps"] == 1
    assert report["worst_residual_growth"] == pytest.approx(3.0)


def test_residual_reports_reject_negative_norms() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        residual_diagnostics([1.0, -0.1])
    with pytest.raises(ValueError, match="non-negative"):
        project_iterations_to_tolerance([1.0, -0.1], target=0.01)


def test_mixing_diagnostics_detect_dependent_history() -> None:
    report = mixing_diagnostics([np.array([1.0, 0.0]), np.array([2.0, 0.0])])
    assert report["residual_subspace_rank"] == 1
    assert report["negative_coefficient_mass"] >= 0.0


def test_linear_fixed_point_matches_closed_form_solution() -> None:
    matrix = np.array([[0.55, 0.10], [0.05, 0.40]])
    offset = np.array([1.0, -0.5])
    expected = np.linalg.solve(np.eye(2) - matrix, offset)

    result = anderson_accelerate(
        lambda x: matrix @ x + offset,
        np.zeros(2),
        memory=3,
        tol=1e-11,
        max_iter=20,
    )

    assert result.converged
    np.testing.assert_allclose(result.solution, expected, atol=1e-8)


def test_memory_zero_runs_plain_fixed_point_iteration() -> None:
    result = anderson_accelerate(
        lambda x: 0.5 * x + 1.0,
        np.array([0.0]),
        memory=0,
        tol=1e-12,
        max_iter=5,
    )

    assert not result.converged
    assert result.iterations == 5
    assert result.solution[0] == pytest.approx(1.875)
    assert len(result.residual_history) == 5


@pytest.mark.parametrize("budget", [2.5, True])
def test_solver_requires_integer_iteration_budget(budget: object) -> None:
    with pytest.raises(ValueError, match="max_iter must be a positive integer"):
        anderson_accelerate(lambda x: x / 2, np.array([1.0]), max_iter=budget)


def test_relative_tolerance_scales_with_large_equilibrium() -> None:
    fixed_point = lambda x: 0.5 * x + 500_000.0

    absolute_only = anderson_accelerate(
        fixed_point, np.array([0.0]), memory=0, tol=1e-8, max_iter=25
    )
    scale_aware = anderson_accelerate(
        fixed_point, np.array([0.0]), memory=0, tol=1e-8, rtol=1e-6, max_iter=25
    )

    assert not absolute_only.converged
    assert scale_aware.converged
    assert scale_aware.iterations < absolute_only.iterations


def test_residual_diagnostics_report_solver_progress() -> None:
    report = residual_diagnostics([1.0, 0.5, 0.2, 0.21], stagnation_window=2)

    assert report["iterations"] == 4
    assert report["best_iteration"] == 3
    assert report["best_residual"] == pytest.approx(0.2)
    assert report["residual_reduction"] == pytest.approx(1.0 / 0.21)
    assert report["log10_residual_reduction"] == pytest.approx(np.log10(1.0 / 0.21))
    assert report["last_residual_ratio"] == pytest.approx(1.05)
    assert report["median_residual_ratio"] == pytest.approx(0.5)
    assert not report["monotone_nonincreasing"]


def test_residual_diagnostics_reject_bad_history() -> None:
    with pytest.raises(ValueError, match="at least one"):
        residual_diagnostics([])
    with pytest.raises(ValueError, match="stagnation_window"):
        residual_diagnostics([1.0], stagnation_window=0)
    with pytest.raises(ValueError, match="finite"):
        residual_diagnostics([1.0, 0.5], improvement_tol=np.nan)


def test_iteration_projection_uses_empirical_linear_rate() -> None:
    report = project_iterations_to_tolerance(
        [1.0, 0.5, 0.25, 0.125],
        target=0.015625,
    )

    assert report["empirical_convergence_factor"] == pytest.approx(0.5)
    assert report["projected_additional_iterations"] == 3


def test_iteration_projection_marks_noncontractive_history() -> None:
    report = project_iterations_to_tolerance([1.0, 1.1, 1.2], target=1e-3)

    assert report["projected_additional_iterations"] is None


def test_mixing_diagnostics_expose_history_conditioning() -> None:
    report = mixing_diagnostics(
        [np.array([1.0, 0.0]), np.array([0.9, 0.1]), np.array([0.8, 0.2])],
        regularization=1e-8,
    )

    assert report["history_size"] == 3
    assert report["coefficient_sum"] == pytest.approx(1.0)
    assert report["coefficient_l1_norm"] >= 1.0
    assert report["gram_condition_number"] > 1.0
    assert 0 < report["effective_history_size"] <= 3.0


def test_residual_guard_rejects_unstable_accelerated_steps() -> None:
    def fixed_point(x: np.ndarray) -> np.ndarray:
        return np.tanh(3.0 * x)

    unguarded = anderson_accelerate(
        fixed_point,
        np.array([0.2]),
        memory=3,
        max_iter=8,
        residual_guard=False,
    )
    guarded = anderson_accelerate(
        fixed_point,
        np.array([0.2]),
        memory=3,
        max_iter=8,
        residual_guard=True,
        guard_factor=1.0,
    )

    assert max(guarded.residual_history) < max(unguarded.residual_history)
    assert guarded.residual_norm < unguarded.residual_norm
    assert guarded.guard_rejections > 0
    assert guarded.history_restarts == guarded.guard_rejections
    assert unguarded.guard_rejections == 0
    assert unguarded.history_restarts == 0
    assert unguarded.accelerated_steps > 0


def test_preserves_input_shape() -> None:
    target = np.array([[1.0, -2.0], [0.5, 3.0]])

    result = anderson_accelerate(
        lambda x: 0.25 * x + 0.75 * target,
        np.zeros_like(target),
        memory=2,
        tol=1e-10,
        max_iter=20,
    )

    assert result.solution.shape == target.shape
    np.testing.assert_allclose(result.solution, target, atol=1e-8)


def test_tanh_equilibrium_layer_solves_fixed_point() -> None:
    x = np.array([0.5, -0.25])
    recurrent = np.array([[0.20, -0.05, 0.02], [0.03, 0.18, 0.00], [0.01, -0.04, 0.15]])
    input_weight = np.array([[0.4, -0.1], [0.2, 0.3], [-0.3, 0.2]])
    bias = np.array([0.01, -0.02, 0.03])
    readout = np.array([[0.6, -0.2, 0.1], [-0.1, 0.2, 0.4]])

    result = solve_tanh_equilibrium(
        x,
        recurrent,
        input_weight,
        bias,
        readout_weight=readout,
        memory=3,
        tol=1e-10,
        max_iter=40,
    )

    expected_hidden = np.tanh(recurrent @ result.hidden_state + input_weight @ x + bias)
    assert result.solver.converged
    np.testing.assert_allclose(result.hidden_state, expected_hidden, atol=1e-8)
    assert result.logits.shape == (2,)


def test_tanh_equilibrium_exposes_guarded_restarts() -> None:
    result = solve_tanh_equilibrium(
        np.array([0.0]),
        np.array([[3.0]]),
        np.array([[0.0]]),
        np.array([0.0]),
        initial_state=np.array([0.2]),
        memory=3,
        max_iter=8,
        residual_guard=True,
        guard_factor=1.0,
    )

    assert result.solver.guard_rejections > 0
    assert result.solver.history_restarts == result.solver.guard_rejections


def test_tanh_equilibrium_can_require_convergence() -> None:
    with pytest.raises(RuntimeError, match="did not converge"):
        solve_tanh_equilibrium(
            np.array([1.0]),
            np.array([[0.9]]),
            np.array([[1.0]]),
            np.array([0.0]),
            max_iter=1,
            tol=1e-12,
            require_convergence=True,
        )


def test_tanh_equilibrium_diagnostics_report_local_contraction() -> None:
    diagnostics = tanh_equilibrium_diagnostics(
        hidden_state=np.zeros(3),
        recurrent_weight=0.4 * np.eye(3),
    )

    assert diagnostics.recurrent_spectral_norm == pytest.approx(0.4)
    assert diagnostics.local_jacobian_norm == pytest.approx(0.4)
    assert diagnostics.local_jacobian_spectral_radius == pytest.approx(0.4)
    assert diagnostics.contraction_margin == pytest.approx(0.6)
    assert diagnostics.implicit_inverse_norm_bound == pytest.approx(1 / 0.6)


def test_equilibrium_diagnostics_flag_unbounded_contraction_gain() -> None:
    diagnostics = tanh_equilibrium_diagnostics(
        hidden_state=np.zeros(2),
        recurrent_weight=1.1 * np.eye(2),
    )

    assert diagnostics.contraction_margin < 0
    assert np.isinf(diagnostics.implicit_inverse_norm_bound)


def test_tanh_equilibrium_diagnostics_reject_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="recurrent_weight"):
        tanh_equilibrium_diagnostics(np.zeros(2), np.eye(3))


def test_tanh_adjoint_matches_diagonal_closed_form() -> None:
    result = solve_tanh_adjoint(
        hidden_state=np.zeros(3),
        recurrent_weight=0.2 * np.eye(3),
        hidden_gradient=np.ones(3),
    )

    np.testing.assert_allclose(result.adjoint, np.full(3, 1.25))
    assert result.linear_residual_norm < 1e-12
    assert result.system_condition_number == pytest.approx(1.0)
    assert result.smallest_system_singular_value == pytest.approx(0.8)
    assert result.gradient_amplification == pytest.approx(1.25)


def test_tanh_adjoint_rejects_gradient_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="hidden_gradient"):
        solve_tanh_adjoint(np.zeros(3), 0.2 * np.eye(3), np.ones(2))


def test_implicit_input_gradient_matches_finite_difference() -> None:
    x = np.array([0.3, -0.2])
    recurrent = np.array([[0.20, -0.04], [0.03, 0.15]])
    input_weight = np.array([[0.5, -0.1], [0.2, 0.4]])
    bias = np.array([0.01, -0.02])
    hidden_gradient = np.array([0.7, -0.3])
    equilibrium = solve_tanh_equilibrium(
        x, recurrent, input_weight, bias, tol=1e-12, max_iter=60
    )

    result = tanh_implicit_input_gradient(
        equilibrium.hidden_state, recurrent, input_weight, hidden_gradient
    )
    finite_difference = np.zeros_like(x)
    epsilon = 1e-5
    for index in range(len(x)):
        plus = x.copy()
        minus = x.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        plus_hidden = solve_tanh_equilibrium(
            plus, recurrent, input_weight, bias, tol=1e-12, max_iter=60
        ).hidden_state
        minus_hidden = solve_tanh_equilibrium(
            minus, recurrent, input_weight, bias, tol=1e-12, max_iter=60
        ).hidden_state
        finite_difference[index] = hidden_gradient @ (plus_hidden - minus_hidden) / (2 * epsilon)

    np.testing.assert_allclose(result.input_gradient, finite_difference, rtol=1e-5, atol=1e-7)


def test_implicit_parameter_gradients_match_finite_difference() -> None:
    x = np.array([0.3, -0.2])
    recurrent = np.array([[0.20, -0.04], [0.03, 0.15]])
    input_weight = np.array([[0.5, -0.1], [0.2, 0.4]])
    bias = np.array([0.01, -0.02])
    hidden_gradient = np.array([0.7, -0.3])
    hidden = solve_tanh_equilibrium(
        x, recurrent, input_weight, bias, tol=1e-12, max_iter=60
    ).hidden_state
    result = tanh_implicit_parameter_gradients(
        hidden, x, recurrent, input_weight, hidden_gradient
    )

    epsilon = 1e-5
    numerical_bias = np.zeros_like(bias)
    for index in range(len(bias)):
        plus = bias.copy()
        minus = bias.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        plus_hidden = solve_tanh_equilibrium(
            x, recurrent, input_weight, plus, tol=1e-12, max_iter=60
        ).hidden_state
        minus_hidden = solve_tanh_equilibrium(
            x, recurrent, input_weight, minus, tol=1e-12, max_iter=60
        ).hidden_state
        numerical_bias[index] = hidden_gradient @ (plus_hidden - minus_hidden) / (2 * epsilon)

    np.testing.assert_allclose(result.bias_gradient, numerical_bias, rtol=1e-5, atol=1e-7)
    assert result.recurrent_gradient.shape == recurrent.shape
    assert result.input_weight_gradient.shape == input_weight.shape


def test_equilibrium_jvp_matches_directional_finite_difference() -> None:
    x = np.array([0.3, -0.2])
    direction = np.array([0.6, -0.8])
    recurrent = np.array([[0.20, -0.04], [0.03, 0.15]])
    input_weight = np.array([[0.5, -0.1], [0.2, 0.4]])
    bias = np.array([0.01, -0.02])
    hidden = solve_tanh_equilibrium(
        x, recurrent, input_weight, bias, tol=1e-12, max_iter=60
    ).hidden_state

    result = tanh_equilibrium_jvp(hidden, recurrent, input_weight, direction)
    epsilon = 1e-5
    plus = solve_tanh_equilibrium(
        x + epsilon * direction,
        recurrent,
        input_weight,
        bias,
        tol=1e-12,
        max_iter=60,
    ).hidden_state
    minus = solve_tanh_equilibrium(
        x - epsilon * direction,
        recurrent,
        input_weight,
        bias,
        tol=1e-12,
        max_iter=60,
    ).hidden_state

    np.testing.assert_allclose(
        result.hidden_tangent,
        (plus - minus) / (2 * epsilon),
        rtol=1e-5,
        atol=1e-7,
    )
    assert result.linear_residual_norm < 1e-12


def test_input_gradient_check_reports_small_error() -> None:
    report = check_tanh_input_gradient(
        np.array([0.3, -0.2]),
        np.array([[0.20, -0.04], [0.03, 0.15]]),
        np.array([[0.5, -0.1], [0.2, 0.4]]),
        np.array([0.01, -0.02]),
        np.array([0.7, -0.3]),
    )

    assert report.max_absolute_error < 1e-7
    assert report.relative_l2_error < 1e-6
    assert report.cosine_similarity == pytest.approx(1.0)


def test_input_gradient_check_rejects_bad_step_size() -> None:
    with pytest.raises(ValueError, match="epsilon"):
        check_tanh_input_gradient(
            np.ones(1), np.eye(1) * 0.1, np.ones((1, 1)), np.zeros(1), np.ones(1), epsilon=0
        )


def test_tanh_equilibrium_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="input_weight"):
        solve_tanh_equilibrium(
            np.array([1.0, 2.0]),
            np.eye(3) * 0.1,
            np.ones((2, 2)),
            np.zeros(3),
        )


def test_readout_predict_accepts_array_like_parameters() -> None:
    predictions = readout_predict(
        [[1.0, 0.0], [0.0, 1.0]],
        [[2.0, -1.0], [-1.0, 2.0]],
        [0.0, 0.0],
    )

    np.testing.assert_array_equal(predictions, np.array([0, 1]))


def test_readout_predict_rejects_non_finite_inputs() -> None:
    with pytest.raises(ValueError, match="finite"):
        readout_predict(
            [[1.0, np.nan]],
            [[1.0], [0.0]],
            [0.0],
        )


def test_rejects_shape_changing_maps() -> None:
    with pytest.raises(ValueError, match="same shape"):
        anderson_accelerate(
            lambda x: np.array([1.0, 2.0]),
            np.array([0.0]),
            max_iter=1,
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"memory": -1}, "memory"),
        ({"beta": 0.0}, "beta"),
        ({"regularization": -1.0}, "regularization"),
        ({"tol": 0.0}, "tol"),
        ({"max_iter": 0}, "max_iter"),
        ({"memory": 1.5}, "memory"),
        ({"beta": np.nan}, "beta"),
        ({"regularization": np.inf}, "regularization"),
        ({"tol": np.inf}, "tol"),
        ({"rtol": -1e-3}, "rtol"),
        ({"guard_factor": 0.9}, "guard_factor"),
        ({"residual_guard": 1}, "residual_guard"),
        ({"restart_on_rejection": 1}, "restart_on_rejection"),
    ],
)
def test_rejects_invalid_solver_options(kwargs: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        anderson_accelerate(lambda x: x, np.array([1.0]), **kwargs)


def test_two_moons_generator_is_deterministic() -> None:
    first_x, first_y = make_two_moons(n_samples=20, noise=0.03, seed=9)
    second_x, second_y = make_two_moons(n_samples=20, noise=0.03, seed=9)

    np.testing.assert_allclose(first_x, second_x)
    np.testing.assert_array_equal(first_y, second_y)
    assert first_x.shape == (20, 2)
    assert set(first_y.tolist()) == {0, 1}


def test_equilibrium_features_return_solver_diagnostics() -> None:
    inputs, _ = make_two_moons(n_samples=8, noise=0.0, seed=2)
    weights = make_equilibrium_weights(input_dim=2, hidden_dim=6, seed=4)
    result = equilibrium_features(inputs, weights, memory=3, tol=1e-8, max_iter=60)

    assert result.hidden_states.shape == (8, 6)
    assert len(result.iterations) == 8
    assert result.convergence_rate == 1.0
    assert max(result.residuals) < 1e-6

    stability = equilibrium_stability_summary(
        result.hidden_states,
        weights.recurrent_weight,
    )
    assert stability["samples"] == 8
    assert stability["norm_contractive_fraction"] == 1.0
    assert stability["spectral_radius_stable_fraction"] == 1.0
    assert stability["max_spectral_radius"] < 1.0


def test_solver_memory_sweep_compares_equilibrium_settings() -> None:
    inputs, _ = make_two_moons(n_samples=8, noise=0.0, seed=5)
    weights = make_equilibrium_weights(input_dim=2, hidden_dim=6, seed=6)

    rows = solver_memory_sweep(inputs, weights, memories=(0, 2), max_iter=60)

    assert [row.memory for row in rows] == [0, 2]
    assert all(row.convergence_rate == 1.0 for row in rows)
    assert all(row.mean_iterations > 0 for row in rows)
    assert all(row.hidden_state_std > 0 for row in rows)


def test_standardize_features_can_reuse_train_statistics() -> None:
    train = np.array([[1.0, 2.0], [3.0, 2.0], [5.0, 2.0]])
    test = np.array([[7.0, 2.0]])

    fitted = standardize_features(train)
    transformed = standardize_features(test, mean=fitted.mean, scale=fitted.scale)

    np.testing.assert_allclose(fitted.values.mean(axis=0), np.zeros(2), atol=1e-8)
    assert fitted.scale[1] == 1.0
    assert transformed.values.shape == (1, 2)
    assert transformed.values[0, 0] > fitted.values[:, 0].max()


def test_standardize_features_rejects_bad_statistics() -> None:
    with pytest.raises(ValueError, match="feature dimension"):
        standardize_features(np.ones((2, 3)), mean=np.zeros(2))
    with pytest.raises(ValueError, match="non-negative"):
        standardize_features(np.ones((2, 2)), scale=np.array([1.0, -1.0]))


def test_equilibrium_features_reject_malformed_weights() -> None:
    inputs = np.zeros((3, 2))
    weights = EquilibriumWeights(
        recurrent_weight=np.eye(4),
        input_weight=np.ones((3, 2)),
        bias=np.zeros(4),
    )

    with pytest.raises(ValueError, match="input_weight"):
        equilibrium_features(inputs, weights)


def test_softmax_readout_learns_simple_boundary() -> None:
    features = np.array(
        [
            [-2.0, 0.0],
            [-1.0, 0.2],
            [1.0, -0.1],
            [2.0, 0.0],
        ]
    )
    labels = np.array([0, 0, 1, 1])

    result = fit_softmax_readout(
        features,
        labels,
        learning_rate=0.2,
        epochs=120,
        weight_decay=0.0,
        seed=1,
    )

    assert result.train_accuracy == 1.0
    assert result.loss_history[-1] < result.loss_history[0]
    assert readout_accuracy(features, labels, result.weights, result.bias) == 1.0
    probabilities = readout_probabilities(features, result.weights, result.bias)
    np.testing.assert_allclose(probabilities.sum(axis=1), np.ones(len(features)))
    metrics = readout_probability_metrics(
        features,
        labels,
        result.weights,
        result.bias,
        calibration_bins=3,
    )
    assert metrics["accuracy"] == 1.0
    assert metrics["negative_log_likelihood"] < 0.2
    assert 0.0 <= metrics["expected_calibration_error"] <= 1.0


def test_probability_metrics_reject_fractional_labels() -> None:
    features = np.array([[-1.0, 0.0], [1.0, 0.0]])
    weights = np.zeros((2, 2))
    bias = np.zeros(2)

    with pytest.raises(ValueError, match="integer"):
        readout_probability_metrics(features, np.array([0.5, 1.0]), weights, bias)


def test_ridge_fixed_point_matches_closed_form_solution() -> None:
    features = np.array([[0.0], [1.0], [2.0], [3.0]])
    targets = 1.0 + 2.0 * features[:, 0]

    result = fit_ridge_fixed_point(
        features,
        targets,
        l2_penalty=0.0,
        memory=4,
        tol=1e-10,
        max_iter=50,
    )

    assert result.solver.converged
    assert result.weights[0] == pytest.approx(2.0, abs=1e-7)
    assert result.bias == pytest.approx(1.0, abs=1e-7)
    assert result.residual_report["best_iteration"] >= 1


def test_ridge_fixed_point_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError, match="targets"):
        fit_ridge_fixed_point(np.ones((3, 2)), np.ones(2))
    with pytest.raises(ValueError, match="l2_penalty"):
        fit_ridge_fixed_point(np.ones((3, 2)), np.ones(3), l2_penalty=-0.1)
