# NTC Finite-Rate Optimality

Extends the high-rate asymptotic theory of **Nonlinear Transform Coding (NTC)** to finite-rate regimes.

## What is this?

Nonlinear Transform Coding (Ballé, Laparra & Simoncelli, 2021) is a learned lossy compression framework that uses neural networks as analysis/synthesis transforms with an entropy model. At **high rates** (R → ∞), the theory shows the optimal analysis transform satisfies:

- **Local orthogonality**: J^T J ≈ I (for squared-error distortion)
- **Hessian embedding**: J^T J ≈ H(x) (for general distortion)

This package extends that theory to **finite rates** — the practical regime where compression systems actually operate. It provides:

1. **Finite-rate penalty bound**: ΔR(R, source) ≤ C · complexity / R
2. **Source characterization**: non-Gaussianity (negentropy), manifold dimension (Levina-Bickel MLE), complexity measure
3. **Optimal transform deviation from KLT** at finite rates
4. **Numerical verification** on Gaussian, banana, and mixture sources

## Quick Start

```bash
# Install (using the scary-auntie venv or your own)
pip install -e .

# Run tests
pytest tests/ -v

# Use the library
python -c "
from ntc_finite_rate_optimality import (
    SourceProperties, finite_rate_penalty, numerical_verification_suite
)

# Define a source
source = SourceProperties(
    name='test', ambient_dim=4, intrinsic_dim=4,
    non_gaussianity=1.0, complexity=3.0
)

# Compute finite-rate penalty at R=5 bits
penalty = finite_rate_penalty(5.0, source)
print(f'Penalty at R=5: {penalty:.4f} bits')

# Run full verification suite
results = numerical_verification_suite(n_samples=2000)
for name, res in results.items():
    print(f'{name}: asymptotic penalty = {res[\"asymptotic_penalty\"]:.6f}')
"
```

## Key Results

| Result | Statement |
|--------|-----------|
| **Theorem 1** (High-rate) | J^T J → I (or H) as R → ∞, with O(1/R) correction |
| **Theorem 2** (Finite-rate penalty) | ΔR(R, source) ≤ C · complexity / R |
| **Theorem 3** (KLT deviation) | ‖J - U_KLT‖ ≤ α·η·d/R + β·d/R² |
| **Corollary** (Convergence) | NTC converges to VQ optimality at rate O(1/R) |

### Penalty Decomposition

The finite-rate penalty has three components, each scaling as 1/R:

| Component | Cause | Scaling |
|-----------|-------|---------|
| Lattice shaping | Scalar vs vector quantization | C₁ · d / R |
| Bin-shape adaptation | Fixed vs adaptive bin shapes | C₂ · η(p) / R |
| Entropy model | Density approximation error | C₃ · k / R |

## Project Structure

```
ntc-finite-rate-optimality/
├── ntc_finite_rate_optimality/
│   ├── __init__.py          # Package exports
│   └── core.py              # Core theory module
├── tests/
│   └── test_core.py         # 40+ tests
├── proofs/
│   ├── main_theorem.tex     # Formal LaTeX proofs
│   └── main_theorem.pdf     # Compiled proof (force-tracked)
├── pyproject.toml
├── requirements.txt
├── .gitignore
└── README.md
```

## Synthetic Sources

- **Gaussian**: Baseline; KLT is optimal; lowest penalty
- **Banana**: Curved 1-D manifold in 2-D; tests manifold exploitation
- **Mixture**: Gaussian mixture; tests non-Gaussianity effects

## Dependencies

- numpy >= 1.24
- scipy >= 1.10
- pytest >= 7.0 (dev)

## References

1. Ballé, J., Laparra, V., & Simoncelli, E.P. (2021). "Nonlinear transform coding." IEEE TPAMI, 43(12).
2. Zador, P.L. (1982). "Asymptotic quantization error..." IEEE Trans. Inf. Theory, 28(2).
3. Hyvärinen, A., & Oja, E. (2000). "Independent component analysis." Neural Networks, 13(4-5).
4. Levina, E., & Bickel, P.J. (2005). "Maximum likelihood estimation of intrinsic dimension." NeurIPS.

## License

MIT