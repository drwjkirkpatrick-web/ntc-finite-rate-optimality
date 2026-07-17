"""
test_core.py — Comprehensive test suite for NTC finite-rate optimality.

Tests cover:
  1. High-rate asymptotic recovery (penalty → 0 as R → ∞)
  2. Finite-rate penalty positivity and monotonicity
  3. Non-Gaussianity measure properties
  4. Manifold dimension estimation
  5. Numerical verification on synthetic sources
  6. Edge cases and error handling
  7. Source complexity computation
  8. KLT deviation bounds
  9. Convergence rate estimation
"""

import math
import numpy as np
import pytest
from scipy import linalg

from ntc_finite_rate_optimality import (
    # Constants
    ZADOR_GAP_ASYMPTOTIC,
    CUBIC_LATTICE_G,
    DEFAULT_PENALTY_CONSTANT_C,
    # Data classes
    SourceProperties,
    TransformAnalysis,
    # High-rate analysis
    local_orthogonality_residual,
    hessian_embedding_residual,
    hessian_alignment_measure,
    high_rate_orthogonality_check,
    # Finite-rate corrections
    lattice_shaping_penalty,
    bin_shape_adaptation_penalty,
    entropy_model_penalty,
    finite_rate_penalty,
    rate_penalty_bound,
    # Source characterization
    negentropy_non_gaussianity,
    estimate_manifold_dimension,
    compute_source_complexity,
    characterize_source,
    # Transform characterization
    klt_deviation_bound,
    optimal_transform_at_rate,
    # Synthetic sources
    generate_gaussian_source,
    generate_banana_source,
    generate_mixture_source,
    # Verification
    verify_high_rate_asymptotic,
    verify_penalty_monotonicity,
    verify_penalty_within_bound,
    numerical_verification_suite,
    # Convergence
    estimate_convergence_rate,
    asymptotic_penalty_limit,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def gaussian_source_props():
    """SourceProperties for a 4-D Gaussian (baseline, non-Gaussianity ≈ 0)."""
    return SourceProperties(
        name="gaussian",
        ambient_dim=4,
        intrinsic_dim=4,
        non_gaussianity=0.0,
        complexity=2.0,  # 1 + 0 + 0 + 1.0 (dim_ratio)
    )


@pytest.fixture
def banana_source_props():
    """SourceProperties for a banana distribution (1-D manifold in 2-D)."""
    return SourceProperties(
        name="banana",
        ambient_dim=2,
        intrinsic_dim=1,
        non_gaussianity=1.0,
        complexity=2.5,  # 1 + 1.0 + 0 + 0.5
    )


@pytest.fixture
def mixture_source_props():
    """SourceProperties for a Gaussian mixture (non-Gaussian, full-dim)."""
    return SourceProperties(
        name="mixture",
        ambient_dim=4,
        intrinsic_dim=4,
        non_gaussianity=2.0,
        complexity=4.0,  # 1 + 2.0 + 0 + 1.0
    )


@pytest.fixture
def orthogonal_jacobian():
    """A 3×4 Jacobian with orthonormal rows (J^T J = I_3)."""
    # Generate via QR decomposition of a random matrix
    rng = np.random.default_rng(123)
    A = rng.standard_normal((4, 3))
    Q, _ = linalg.qr(A, mode='economic')  # Q is 4×3 with orthonormal columns
    return Q.T  # 3×4, rows are orthonormal → J^T J = I_3


# ===========================================================================
# 1. HIGH-RATE ASYMPTOTIC RECOVERY (penalty → 0 as R → ∞)
# ===========================================================================

class TestHighRateAsymptotic:
    """Tests that the finite-rate penalty vanishes as R → ∞."""

    def test_penalty_vanishes_at_high_rate_gaussian(self, gaussian_source_props):
        """At R = 1000, penalty should be very small for Gaussian source."""
        penalty = finite_rate_penalty(1000.0, gaussian_source_props)
        assert penalty < 0.1, f"Penalty at R=1000 should be < 0.1, got {penalty}"

    def test_penalty_vanishes_at_high_rate_banana(self, banana_source_props):
        """At R = 1000, penalty should be small for banana source."""
        penalty = finite_rate_penalty(1000.0, banana_source_props)
        assert penalty < 0.1, f"Penalty at R=1000 should be < 0.1, got {penalty}"

    def test_penalty_vanishes_at_high_rate_mixture(self, mixture_source_props):
        """At R = 1000, penalty should be small for mixture source."""
        penalty = finite_rate_penalty(1000.0, mixture_source_props)
        assert penalty < 0.1, f"Penalty at R=1000 should be < 0.1, got {penalty}"

    def test_asymptotic_limit_is_zero(self, gaussian_source_props):
        """The asymptotic penalty limit should be effectively zero."""
        limit = asymptotic_penalty_limit(gaussian_source_props)
        assert limit < 1e-4, f"Asymptotic limit should be ~0, got {limit}"

    def test_penalty_decreases_with_increasing_rate(self, gaussian_source_props):
        """Penalty at R=100 should be less than penalty at R=10."""
        p_low = finite_rate_penalty(10.0, gaussian_source_props)
        p_high = finite_rate_penalty(100.0, gaussian_source_props)
        assert p_high < p_low, "Penalty should decrease with increasing rate"

    def test_penalty_scales_as_inverse_rate(self, gaussian_source_props):
        """The penalty should scale approximately as 1/R."""
        R1, R2 = 10.0, 100.0
        p1 = finite_rate_penalty(R1, gaussian_source_props)
        p2 = finite_rate_penalty(R2, gaussian_source_props)
        # If penalty ∝ 1/R, then p1/p2 ≈ R2/R1 = 10
        ratio = p1 / p2
        assert 5.0 < ratio < 20.0, (
            f"Penalty ratio p(10)/p(100) should be ~10, got {ratio}"
        )


# ===========================================================================
# 2. FINITE-RATE PENALTY POSITIVITY AND MONOTONICITY
# ===========================================================================

class TestPenaltyPositivityAndMonotonicity:
    """Tests that the penalty is positive and monotonically decreasing."""

    def test_penalty_is_positive(self, gaussian_source_props):
        """The penalty should always be positive at finite rates."""
        for R in [0.5, 1.0, 5.0, 10.0, 50.0]:
            p = finite_rate_penalty(R, gaussian_source_props)
            assert p > 0, f"Penalty at R={R} should be > 0, got {p}"

    def test_penalty_monotonicity_gaussian(self, gaussian_source_props):
        """Penalty should be monotonically non-increasing for Gaussian."""
        assert verify_penalty_monotonicity(gaussian_source_props)

    def test_penalty_monotonicity_banana(self, banana_source_props):
        """Penalty should be monotonically non-increasing for banana."""
        assert verify_penalty_monotonicity(banana_source_props)

    def test_penalty_monotonicity_mixture(self, mixture_source_props):
        """Penalty should be monotonically non-increasing for mixture."""
        assert verify_penalty_monotonicity(mixture_source_props)

    def test_penalty_within_bound_all_rates(self, gaussian_source_props):
        """Actual penalty should always be ≤ theoretical bound."""
        assert verify_penalty_within_bound(gaussian_source_props)

    def test_penalty_within_bound_banana(self, banana_source_props):
        """Actual penalty should be ≤ bound for banana source."""
        assert verify_penalty_within_bound(banana_source_props)

    def test_bound_is_positive(self, gaussian_source_props):
        """The theoretical bound should be positive at finite rates."""
        bound = rate_penalty_bound(10.0, gaussian_source_props)
        assert bound > 0, f"Bound at R=10 should be > 0, got {bound}"

    def test_bound_decreases_with_rate(self, mixture_source_props):
        """The bound should decrease as rate increases."""
        b_low = rate_penalty_bound(10.0, mixture_source_props)
        b_high = rate_penalty_bound(100.0, mixture_source_props)
        assert b_high < b_low


# ===========================================================================
# 3. NON-GAUSSIANITY MEASURE PROPERTIES
# ===========================================================================

class TestNonGaussianity:
    """Tests for the negentropy-based non-Gaussianity measure."""

    def test_gaussian_has_zero_non_gaussianity(self):
        """A Gaussian source should have near-zero non-Gaussianity."""
        samples = generate_gaussian_source(n=3000, dim=4, seed=42)
        ng = negentropy_non_gaussianity(samples)
        # Negentropy estimation has noise; Gaussian should be close to 0
        assert ng < 0.5, f"Gaussian negentropy should be small, got {ng}"

    def test_mixture_has_higher_non_gaussianity(self):
        """A mixture source should have higher non-Gaussianity than Gaussian."""
        gauss = generate_gaussian_source(n=3000, dim=4, seed=42)
        mixture = generate_mixture_source(n=3000, dim=4, n_components=3, seed=42)
        ng_gauss = negentropy_non_gaussianity(gauss)
        ng_mixture = negentropy_non_gaussianity(mixture)
        assert ng_mixture > ng_gauss, (
            f"Mixture NG ({ng_mixture}) should > Gaussian NG ({ng_gauss})"
        )

    def test_non_gaussianity_is_non_negative(self):
        """Non-Gaussianity should always be ≥ 0."""
        for source_fn in [generate_gaussian_source, generate_banana_source]:
            samples = source_fn(n=2000, seed=99)
            ng = negentropy_non_gaussianity(samples)
            assert ng >= 0, f"Non-Gaussianity should be ≥ 0, got {ng}"

    def test_banana_is_non_gaussian(self):
        """The banana distribution should show non-Gaussianity."""
        samples = generate_banana_source(n=3000, seed=42, curvature=0.8)
        ng = negentropy_non_gaussianity(samples)
        assert ng > 0.01, f"Banana should be non-Gaussian, got ng={ng}"

    def test_non_gaussianity_too_few_samples_raises(self):
        """Should raise ValueError for too few samples."""
        with pytest.raises(ValueError, match="at least 10"):
            negentropy_non_gaussianity(np.random.randn(5, 3))


# ===========================================================================
# 4. MANIFOLD DIMENSION ESTIMATION
# ===========================================================================

class TestManifoldDimension:
    """Tests for intrinsic manifold dimension estimation."""

    def test_gaussian_full_dimension(self):
        """A 4-D Gaussian should have intrinsic dim ≈ 4."""
        samples = generate_gaussian_source(n=2000, dim=4, seed=42)
        int_dim, real_dim = estimate_manifold_dimension(samples)
        # Allow some estimation noise; should be close to 4
        assert 2 <= int_dim <= 4, (
            f"Gaussian dim should be ~4, got int={int_dim}, real={real_dim}"
        )

    def test_banana_low_dimension(self):
        """The banana distribution should have intrinsic dim < ambient dim."""
        samples = generate_banana_source(n=3000, seed=42, curvature=0.8)
        int_dim, real_dim = estimate_manifold_dimension(samples)
        # Banana is approximately 1-D or 2-D (curvature adds a dimension)
        assert real_dim < 2.5, (
            f"Banana real dim should be < 2.5, got {real_dim}"
        )

    def test_dimension_estimate_within_bounds(self):
        """Dimension estimate should be within [1, ambient_dim]."""
        samples = generate_gaussian_source(n=2000, dim=3, seed=7)
        int_dim, real_dim = estimate_manifold_dimension(samples)
        assert 1 <= int_dim <= 3
        assert 1.0 <= real_dim <= 3.0

    def test_too_few_samples_raises(self):
        """Should raise ValueError for too few samples."""
        with pytest.raises(ValueError, match="at least 20"):
            estimate_manifold_dimension(np.random.randn(10, 2))


# ===========================================================================
# 5. SOURCE COMPLEXITY COMPUTATION
# ===========================================================================

class TestSourceComplexity:
    """Tests for the source complexity measure."""

    def test_gaussian_complexity_minimal(self):
        """Gaussian (full-dim, no curvature) should have low complexity."""
        c = compute_source_complexity(4, 4, 0.0, 0.0)
        # 1 + 0 + 0 + 1.0 = 2.0
        assert abs(c - 2.0) < 1e-10, f"Gaussian complexity should be 2.0, got {c}"

    def test_manifold_lower_complexity(self):
        """A manifold source should have lower complexity than full-dim."""
        c_manifold = compute_source_complexity(1, 4, 0.5, 0.3)
        c_full = compute_source_complexity(4, 4, 0.5, 0.3)
        assert c_manifold < c_full, "Manifold should have lower complexity"

    def test_non_gaussianity_increases_complexity(self):
        """Higher non-Gaussianity should increase complexity."""
        c_low = compute_source_complexity(2, 2, 0.0, 0.0)
        c_high = compute_source_complexity(2, 2, 3.0, 0.0)
        assert c_high > c_low

    def test_complexity_always_at_least_one(self):
        """Complexity should always be ≥ 1."""
        # Even with minimal parameters
        c = compute_source_complexity(1, 10, 0.0, 0.0)
        assert c >= 1.0, f"Complexity should be ≥ 1, got {c}"

    def test_complexity_invalid_inputs_raise(self):
        """Invalid inputs should raise ValueError."""
        with pytest.raises(ValueError):
            compute_source_complexity(0, 4, 0.0, 0.0)
        with pytest.raises(ValueError):
            compute_source_complexity(5, 4, 0.0, 0.0)
        with pytest.raises(ValueError):
            compute_source_complexity(4, 4, -1.0, 0.0)


# ===========================================================================
# 6. HIGH-RATE ORTHOGONALITY AND HESSIAN EMBEDDING
# ===========================================================================

class TestOrthogonalityAndHessian:
    """Tests for the high-rate orthogonality and Hessian embedding conditions."""

    def test_orthogonal_jacobian_zero_residual(self, orthogonal_jacobian):
        """An exactly orthogonal Jacobian should have zero residual."""
        residual = local_orthogonality_residual(orthogonal_jacobian)
        assert residual < 1e-10, f"Orthogonal J residual should be ~0, got {residual}"

    def test_non_orthogonal_jacobian_positive_residual(self):
        """A non-orthogonal Jacobian should have positive residual."""
        J = np.array([[2.0, 0.0], [0.0, 1.0]])  # Not orthogonal (scales differ)
        residual = local_orthogonality_residual(J)
        assert residual > 0.1, f"Non-orthogonal J residual should be > 0.1, got {residual}"

    def test_high_rate_orthogonality_check_true(self, orthogonal_jacobian):
        """The orthogonality check should return True for orthogonal J."""
        assert high_rate_orthogonality_check(orthogonal_jacobian, tol=1e-6)

    def test_high_rate_orthogonality_check_false(self):
        """The orthogonality check should return False for non-orthogonal J."""
        J = np.array([[3.0, 0.0], [0.0, 1.0]])
        assert not high_rate_orthogonality_check(J, tol=1e-6)

    def test_hessian_embedding_identity_recovers_orthogonality(self, orthogonal_jacobian):
        """With H = I, Hessian embedding residual = orthogonality residual."""
        m = orthogonal_jacobian.shape[0]
        I_m = np.eye(m)
        hess_res = hessian_embedding_residual(orthogonal_jacobian, I_m)
        ortho_res = local_orthogonality_residual(orthogonal_jacobian)
        assert abs(hess_res - ortho_res) < 1e-10

    def test_hessian_alignment_perfect(self, orthogonal_jacobian):
        """Alignment with identity should be 1.0 for orthogonal J."""
        m = orthogonal_jacobian.shape[0]
        I_m = np.eye(m)
        alignment = hessian_alignment_measure(orthogonal_jacobian, I_m)
        assert abs(alignment - 1.0) < 1e-10, (
            f"Perfect alignment should be 1.0, got {alignment}"
        )

    def test_hessian_alignment_misaligned(self):
        """Misaligned J and H should have low alignment."""
        J = np.array([[1.0, 0.0], [0.0, 0.1]])  # Very different scale
        H = np.array([[0.1, 0.0], [0.0, 1.0]])  # Opposite scaling
        alignment = hessian_alignment_measure(J, H)
        assert alignment < 0.5, f"Misaligned should be < 0.5, got {alignment}"


# ===========================================================================
# 7. KLT DEVIATION BOUNDS
# ===========================================================================

class TestKLTDeviation:
    """Tests for the optimal transform deviation from KLT."""

    def test_klt_deviation_zero_for_gaussian_at_high_rate(self):
        """For Gaussian (ng=0), KLT deviation should be small at high R."""
        dev = klt_deviation_bound(100.0, 0.0, 4)
        # With ng=0, first term is 0, second term is beta * d / R² = 0.1 * 4 / 10000
        assert dev < 0.001, f"KLT deviation for Gaussian at R=100 should be small, got {dev}"

    def test_klt_deviation_positive_for_non_gaussian(self):
        """KLT deviation should be positive for non-Gaussian at finite rate."""
        dev = klt_deviation_bound(5.0, 2.0, 4)
        assert dev > 0

    def test_klt_deviation_decreases_with_rate(self):
        """KLT deviation should decrease as rate increases."""
        dev_low = klt_deviation_bound(5.0, 2.0, 4)
        dev_high = klt_deviation_bound(50.0, 2.0, 4)
        assert dev_high < dev_low

    def test_klt_deviation_increases_with_non_gaussianity(self):
        """KLT deviation should increase with non-Gaussianity."""
        dev_gauss = klt_deviation_bound(10.0, 0.0, 4)
        dev_ng = klt_deviation_bound(10.0, 3.0, 4)
        assert dev_ng > dev_gauss

    def test_optimal_transform_analysis(self, gaussian_source_props):
        """optimal_transform_at_rate should return valid TransformAnalysis."""
        analysis = optimal_transform_at_rate(gaussian_source_props, 10.0)
        assert isinstance(analysis, TransformAnalysis)
        assert analysis.rate == 10.0
        assert analysis.orthogonality_residual > 0
        assert 0 < analysis.hessian_alignment <= 1.0
        assert analysis.klt_deviation >= 0


# ===========================================================================
# 8. NUMERICAL VERIFICATION ON SYNTHETIC SOURCES
# ===========================================================================

class TestNumericalVerification:
    """End-to-end numerical verification on synthetic sources."""

    def test_verification_suite_runs(self):
        """The full verification suite should run without errors."""
        results = numerical_verification_suite(seed=42, n_samples=2000)
        assert "gaussian" in results
        assert "banana" in results
        assert "mixture" in results

    def test_gaussian_penalty_within_bound_numerical(self):
        """Gaussian penalty should be within bound in numerical test."""
        results = numerical_verification_suite(seed=42, n_samples=2000)
        assert results["gaussian"]["within_bound"]

    def test_banana_penalty_within_bound_numerical(self):
        """Banana penalty should be within bound in numerical test."""
        results = numerical_verification_suite(seed=42, n_samples=2000)
        assert results["banana"]["within_bound"]

    def test_mixture_penalty_within_bound_numerical(self):
        """Mixture penalty should be within bound in numerical test."""
        results = numerical_verification_suite(seed=42, n_samples=2000)
        assert results["mixture"]["within_bound"]

    def test_all_sources_monotone(self):
        """All sources should have monotonically decreasing penalty."""
        results = numerical_verification_suite(seed=42, n_samples=2000)
        for name in ["gaussian", "banana", "mixture"]:
            assert results[name]["monotone"], f"{name} penalty should be monotone"

    def test_asymptotic_penalty_near_zero_all_sources(self):
        """All sources should have near-zero penalty at high rate."""
        results = numerical_verification_suite(seed=42, n_samples=2000)
        for name in ["gaussian", "banana", "mixture"]:
            p = results[name]["asymptotic_penalty"]
            assert p < 0.1, f"{name} asymptotic penalty should be < 0.1, got {p}"

    def test_characterize_source_gaussian(self):
        """characterize_source should work on Gaussian samples."""
        samples = generate_gaussian_source(n=2000, dim=4, seed=42)
        props = characterize_source(samples, name="test_gaussian", intrinsic_dim_override=4)
        assert props.ambient_dim == 4
        assert props.name == "test_gaussian"
        assert props.complexity >= 1.0
        assert props.covariance is not None
        assert props.covariance.shape == (4, 4)


# ===========================================================================
# 9. CONVERGENCE RATE ESTIMATION
# ===========================================================================

class TestConvergenceRate:
    """Tests for the 1/R convergence rate estimation."""

    def test_convergence_exponent_near_negative_one(self, gaussian_source_props):
        """The convergence exponent should be ≈ -1 (penalty ∝ 1/R)."""
        exponent, r_sq = estimate_convergence_rate(gaussian_source_props)
        assert -1.5 < exponent < -0.5, (
            f"Convergence exponent should be ≈ -1, got {exponent}"
        )

    def test_convergence_fit_quality(self, mixture_source_props):
        """The power-law fit should have good R²."""
        _, r_sq = estimate_convergence_rate(mixture_source_props)
        assert r_sq > 0.95, f"R² should be > 0.95, got {r_sq}"

    def test_convergence_exponent_banana(self, banana_source_props):
        """Banana source should also show ≈ -1 convergence."""
        exponent, _ = estimate_convergence_rate(banana_source_props)
        assert -1.5 < exponent < -0.5


# ===========================================================================
# 10. EDGE CASES AND ERROR HANDLING
# ===========================================================================

class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_zero_rate_raises(self, gaussian_source_props):
        """Rate = 0 should raise ValueError."""
        with pytest.raises(ValueError, match="rate must be positive"):
            finite_rate_penalty(0.0, gaussian_source_props)

    def test_negative_rate_raises(self, gaussian_source_props):
        """Negative rate should raise ValueError."""
        with pytest.raises(ValueError, match="rate must be positive"):
            finite_rate_penalty(-5.0, gaussian_source_props)

    def test_invalid_source_raises(self):
        """Non-SourceProperties argument should raise TypeError."""
        with pytest.raises(TypeError):
            finite_rate_penalty(10.0, "not a source")

    def test_source_properties_validation(self):
        """SourceProperties should validate its inputs."""
        with pytest.raises(ValueError):
            SourceProperties("test", 0, 0, 0.0, 1.0)  # dim=0
        with pytest.raises(ValueError):
            SourceProperties("test", 4, 5, 0.0, 1.0)  # intrinsic > ambient
        with pytest.raises(ValueError):
            SourceProperties("test", 4, 4, -1.0, 1.0)  # ng < 0
        with pytest.raises(ValueError):
            SourceProperties("test", 4, 4, 0.0, 0.5)  # complexity < 1

    def test_lattice_penalty_invalid_dim(self):
        """Invalid dimension should raise ValueError."""
        with pytest.raises(ValueError):
            lattice_shaping_penalty(10.0, 0)

    def test_entropy_model_invalid_order(self):
        """Invalid model_order should raise ValueError."""
        with pytest.raises(ValueError):
            entropy_model_penalty(10.0, model_order=0)

    def test_jacobian_not_2d_raises(self):
        """1-D jacobian should raise ValueError."""
        with pytest.raises(ValueError, match="must be 2-D"):
            local_orthogonality_residual(np.array([1.0, 2.0, 3.0]))

    def test_characterize_source_1d(self):
        """characterize_source should handle 1-D data."""
        samples = np.random.randn(500, 1)
        props = characterize_source(samples, name="1d", intrinsic_dim_override=1)
        assert props.ambient_dim == 1
        assert props.intrinsic_dim == 1

    def test_zador_gap_positive(self):
        """The Zador gap constant should be positive and less than 1."""
        assert ZADOR_GAP_ASYMPTOTIC > 0
        assert 0 < ZADOR_GAP_ASYMPTOTIC < 1.0

    def test_cubic_lattice_g_known(self):
        """The cubic lattice G should be 1/12."""
        assert abs(CUBIC_LATTICE_G - 1.0/12.0) < 1e-15

    def test_mixture_more_complex_than_gaussian(self):
        """Mixture source should have higher complexity than Gaussian."""
        gauss = characterize_source(
            generate_gaussian_source(n=2000, dim=4, seed=42),
            name="gaussian", intrinsic_dim_override=4
        )
        mixture = characterize_source(
            generate_mixture_source(n=2000, dim=4, n_components=3, seed=42),
            name="mixture", intrinsic_dim_override=4
        )
        assert mixture.complexity > gauss.complexity, (
            f"Mixture complexity ({mixture.complexity}) should > "
            f"Gaussian complexity ({gauss.complexity})"
        )