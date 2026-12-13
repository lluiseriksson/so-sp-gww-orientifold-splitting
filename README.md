# `so-sp-gww-orientifold-splitting` (Cycle #45)

**Exact Parity-Resolved $\mathfrak{su}(2)$--Jacobi Duality, Dynamical Breakdown of Planar Orientifold Equivalence Across the Gross--Witten--Wadia Transition, and Class-to-Non-Class Spectral-Gap Level Crossing for $\mathrm{SO}(N)$ and $\mathrm{Sp}(n)$ Lattice Yang--Mills Theory**

- **Author:** Lluis Eriksson (`Independent Researcher, Östersund, Sweden`; `editor@airr.science`)
- **Licenses:** Manuscript (`paper/`) under `CC-BY-4.0`; code, certificates, tests, and Lean 4 helpers under `MIT` (`LICENSE`).

## Main Theorems

1. **Theorem 1.1 (Exact Parity-Resolved $\mathfrak{su}(2)$--Jacobi Duality & Negative-Dimension Shift):** Under the unified Hilbert--Schmidt metric $-\mathrm{Tr}(XY)$, the class-function Langevin generator $-2\mathcal{L}_{G,\beta}|_{L^2_{\mathrm{class}}}$ reduces unitarily to $n$ free fermions governed by $h_{2\beta, M_G} = -\partial_\theta^2 + \beta^2\sin^2\theta - \beta M_G\cos\theta$ at the exact negative-dimension-shifted rank $M_{\mathrm{SO}(N)} = N - 1$ vs. $M_{\mathrm{Sp}(n)} = N + 1$. Reflection $\theta \mapsto -\theta$ acts as $(-1)^{M_G - 1} P$ on the $\mathfrak{su}(2)$ LMG basis, placing $\mathrm{SO}(2n)$ and $\mathrm{SO}(2n+1)$ in the even ($+P$) Fermi sea and $\mathrm{Sp}(n)$ in the odd ($-P$) Fermi sea, above a **simple** Jacobi Sturm--Liouville excited continuum $H_{\mathrm{out}}^{\mathrm{Jac}}(2\beta, M_G)$.
2. **Theorem 1.2 (Universal Non-Class Angular Casimir Floor Trichotomy):** For every **smooth** adjoint-invariant probability measure $\mu$ on $G$: $\lambda_1^{\mathrm{non\text{-}class}}(\mathrm{SO}(2n); \mu) \ge \frac{N-2}{4}$ ($n \ge 2$, $\mathbf{adj}$), $\lambda_1^{\mathrm{non\text{-}class}}(\mathrm{Sp}(n); \mu) \ge \frac{N}{4}$ ($n \ge 2$, $\Lambda^2_0$ strictly below $\mathbf{adj}$), and $\lambda_1^{\mathrm{non\text{-}class}}(\mathrm{SO}(2n+1); \mu) \ge \frac{N-1}{8}$ ($n \ge 1$, trivial-center $\mathbf{std}$, sharp on $\mathrm{SO}(3)$).
3. **Theorem 1.3 (Dynamical Breakdown of Planar Orientifold Equivalence & Dual Double-Scaling Curves):** Under $\beta = \frac{\lambda}{2}N$: strong coupling ($\lambda < 1$) preserves orientifold equivalence ($\mathrm{Sp}/\mathrm{SO} \to 1$); weak coupling ($\lambda > 1$) shatters it by an exact factor of $2$ ($\mathrm{Sp}/\mathrm{SO} \to 2$); at $\lambda = 1 + s N^{-2/3}$, $\Gamma_{\mathrm{SO}}(s)$ and $\Gamma_{\mathrm{Sp}}(s)$ exhibit super-factor-$2$ critical ratio $c_{\mathrm{Sp}}/c_{\mathrm{SO}} = 2.0795263658\ldots$, non-monotonic overshoot $\Gamma_{\mathrm{Sp}}(1)/\Gamma_{\mathrm{SO}}(1) = 2.31657481\ldots$, reversed phase asymmetry ($\sqrt{2}:1 \to 1:\sqrt{2}$), and opposite-side critical dips ($\Gamma_{\mathrm{SO}}(3/10) = 0.4962662852\ldots < 1/2 < c_{\mathrm{SO}}$ vs. $\Gamma_{\mathrm{Sp}}(-1) = 0.99703819 < 1 < c_{\mathrm{Sp}}$).
4. **Theorem 1.4 (Adjoint Non-Class Ceiling, Unconditional $\mathrm{Sp}(n)$ Level Crossing, & 2D Transfer):** Exact negative-dimension-dual identity $\sum_\alpha \|L_{E_\alpha} F_{\mathbf{adj}}(U)\|_{\mathrm{HS}}^2 = \frac{1}{4}(N(N \mp 2) + (\mathrm{Re}\,\mathrm{Tr}\,U)^2)$ and finite-$N$ Schwinger--Dyson identity prove that for every $\lambda > \lambda_\times^{\mathrm{Sp}} = 1.42742953\ldots$, the slowest single-plaquette Langevin mode of $\mathrm{Sp}(n)$ is strictly non-class ($\lambda_1^{\mathrm{full}}/\lambda_1^{\mathrm{class}} \to 1/2$ as $\lambda \to \infty$), while on $2\mathrm{D}$ open-boundary boxes $\Lambda_L^2$ at fixed $L$, middle-row axial-gauge transfer gives $\lambda_1^{\mathrm{gauge\text{-}inv}}(\Lambda_L^2; G; \beta) \ge \frac{2}{\lceil L/2\rceil(\lceil L/2\rceil + 1)}\lambda_1^{\mathrm{full}}(G; \beta)$ (fixed-$L$ large-$N$ bounds $\Omega(N/L^2)$ for $\lambda \ne 1$ and $\Omega(N^{2/3}/L^2)$ at $\lambda = 1$, non-uniform as $L \to \infty$).

## Verification & Honest Scope

All analytic, Lie-theoretic, and spectral proofs reside in `paper/so_sp_gww_orientifold_splitting.tex`. Three independent computational layers verify all constants, matrices, and discrete algebraic helpers:

| Layer | File | Verification Result |
|---|---|---|
| 65-Digit Bazley--Temple & Exact `Fraction` | `scripts/verify_zero_float.py` -> `certificates/cycle45_certificates.json` | `AST=(0,0,0)`, `ALL_PASS`, radii $\le 6.5 \times 10^{-28}$ (down to $9.6 \times 10^{-36}$) |
| Matrix / Intertwining / Casimir / Adjoint Suite | `tests/test_cycle45.py` | `38/38 pytest -W error` PASSED |
| Lightweight Pure-`Init` Lean 4.36.0 Helpers | `lean/SOSpGWWExactGap.lean`, `lean/AuditAxioms.lean` | `19/19` algebraic helper lemmas (`warningAsError := true`, `[propext, Quot.sound]` only; zero `Classical.choice`, zero `sorryAx`) |

## Reproduction

```bash
OMP_NUM_THREADS=1 python3 scripts/verify_zero_float.py
(cd lean && lake build && lake env lean AuditAxioms.lean)
OMP_NUM_THREADS=1 pytest -W error -p no:cacheprovider -v tests/test_cycle45.py
```
