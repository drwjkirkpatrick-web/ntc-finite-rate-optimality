"""
ntc_finite_rate_optimality — Extending high-rate NTC theory to finite rates.

This package provides tools for analyzing the finite-rate optimality of
Nonlinear Transform Coding (NTC), extending the high-rate asymptotic theory
of Ballé, Laparra & Simoncelli (2021) to practical bitrate regimes.
"""

from .core import (
    # Constants
    ZADOR_GAP_ASYMPTOTIC,
    CUBIC_LATTICE_G,
    BALL_G_ASYMPTOTIC,
    DEFAULT_PENALTY_CONSTANT_C,
    # Data classes
    SourceProperties,
    TransformAnalysis,
    # High-rate asymptotic analysis
    local_orthogonality_residual,
    hessian_embedding_residual,
    hessian_alignment_measure,
    high_rate_orthogonality_check,
    # Finite-rate correction terms
    lattice_shaping_penalty,
    bin_shape_adaptation_penalty,
    entropy_model_penalty,
    finite_rate_penalty,
    rate_penalty_bound,
    # Source distribution characterization
    negentropy_non_gaussianity,
    estimate_manifold_dimension,
    compute_source_complexity,
    characterize_source,
    # Optimal transform characterization
    klt_deviation_bound,
    optimal_transform_at_rate,
    # Synthetic source generators
    generate_gaussian_source,
    generate_banana_source,
    generate_mixture_source,
    # Numerical verification
    verify_high_rate_asymptotic,
    verify_penalty_monotonicity,
    verify_penalty_within_bound,
    numerical_verification_suite,
    # Convergence analysis
    estimate_convergence_rate,
    asymptotic_penalty_limit,
)

__version__ = "0.1.0"
__author__ = "Walker Kirkpatrick"

__all__ = [
    # Constants
    "ZADOR_GAP_ASYMPTOTIC",
    "CUBIC_LATTICE_G",
    "BALL_G_ASYMPTOTIC",
    "DEFAULT_PENALTY_CONSTANT_C",
    # Data classes
    "SourceProperties",
    "TransformAnalysis",
    # High-rate asymptotic analysis
    "local_orthogonality_residual",
    "hessian_embedding_residual",
    "hessian_alignment_measure",
    "high_rate_orthogonality_check",
    # Finite-rate correction terms
    "lattice_shaping_penalty",
    "bin_shape_adaptation_penalty",
    "entropy_model_penalty",
    "finite_rate_penalty",
    "rate_penalty_bound",
    # Source distribution characterization
    "negentropy_non_gaussianity",
    "estimate_manifold_dimension",
    "compute_source_complexity",
    "characterize_source",
    # Optimal transform characterization
    "klt_deviation_bound",
    "optimal_transform_at_rate",
    # Synthetic source generators
    "generate_gaussian_source",
    "generate_banana_source",
    "generate_mixture_source",
    # Numerical verification
    "verify_high_rate_asymptotic",
    "verify_penalty_monotonicity",
    "verify_penalty_within_bound",
    "numerical_verification_suite",
    # Convergence analysis
    "estimate_convergence_rate",
    "asymptotic_penalty_limit",
]