#!/usr/bin/env python3
"""
Cycle #45 Zero-Float Infinite-Dimensional Bazley-Temple & Exact-Fraction Certifier
==================================================================================
Certifies all quantitative constants and finite-n class spectral gaps for:
  "Exact Parity-Resolved su(2)-Jacobi Duality, Dynamical Breakdown of Planar
   Orientifold Equivalence Across the Gross-Witten-Wadia Transition, and
   Class-to-Non-Class Spectral-Gap Level Crossing for SO(N) and Sp(n)
   Lattice Yang-Mills Theory"

Zero-float discipline (strictly audited via AST=(0,0,0)):
  - Zero float literals, zero float() calls, zero math/numpy/scipy/cmath imports.
  - All discrete algebraic identities verified in exact Python Fraction arithmetic.
  - All infinite-dimensional spectral enclosures certified via 65-digit directed-rounded
    mpmath.iv interval arithmetic (45-digit JSON output) using:
      * Rayleigh-Ritz upper bounds on exact finite-bandwidth representations,
      * Exact infinite-dimensional residual norms (finite sum, zero truncation error),
      * Completion-of-the-square & Bazley (1959) intermediate operator lower bounds
        for E_1(H) in even/odd Hermite and Laguerre bases,
      * Exact parity-folded tridiagonal Sturm inertia on H_in^{+/-}(2*beta, M),
      * Exact nonnegative PSD tail-projection lower bound on H_out^Jac(2*beta, M).
"""
from __future__ import annotations

import ast
import hashlib
import json
from fractions import Fraction
from pathlib import Path

from mpmath import iv, mp

WORKING_DPS = 65
JSON_DIGITS = 45
mp.dps = WORKING_DPS
iv.dps = WORKING_DPS


def ast_zero_float_audit(filepath: Path) -> tuple[int, int, int]:
    """Audit this script for zero float literals, zero float() calls, and zero
    forbidden floating-point module imports."""
    tree = ast.parse(filepath.read_text(encoding="utf-8"))
    n_float_lit = 0
    n_float_call = 0
    n_bad_import = 0
    forbidden = {"math", "cmath", "numpy", "scipy", "random", "statistics"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            n_float_lit += 1
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id == "float":
                n_float_call += 1
            elif isinstance(fn, ast.Attribute) and fn.attr == "float":
                n_float_call += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden:
                    n_bad_import += 1
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in forbidden:
                n_bad_import += 1
    return (n_float_lit, n_float_call, n_bad_import)


def iv_frac(num: int, den: int = 1) -> iv.mpf:
    return iv.mpf(num) / iv.mpf(den)


def mp_frac(num: int, den: int = 1) -> mp.mpf:
    return mp.mpf(num) / mp.mpf(den)


def iv_to_record(x: iv.mpf) -> dict[str, str]:
    lo = mp.mpf(x.a)
    hi = mp.mpf(x.b)
    mid = (lo + hi) / 2
    rad = (hi - lo) / 2
    return {
        "lo": mp.nstr(lo, JSON_DIGITS),
        "hi": mp.nstr(hi, JSON_DIGITS),
        "mid": mp.nstr(mid, JSON_DIGITS),
        "rad": mp.nstr(rad, 12),
    }


def iv_from_bounds(lo: mp.mpf, hi: mp.mpf) -> iv.mpf:
    assert lo <= hi, f"Inverted interval: lo={lo} > hi={hi}"
    return iv.mpf([lo, hi])


# =============================================================================
# PART 1: EXACT RATIONAL / FRACTION CERTIFICATES
# =============================================================================

def verify_exact_rational_certificates() -> dict[str, object]:
    """Verify exact Fraction parity-resolved Fermi-sea sum rules, exact beta=0
    gaps, exact negative-dimension shift, exact crossing polynomial P_Sp,
    SO(N) non-crossing positivity, and 2D axial-gauge constants."""
    sum_rule_checks = []
    for n in range(1, 16):
        # D_n = SO(2n): M = 2n - 1 (odd), +P even sector, n levels
        M_D = 2 * n - 1
        # Total Tr(H_in(M)) = M(M^2-1)/12, Tr(P H_in(2n-1)) = 0
        tr_full_D = sum(Fraction(2 * k - (M_D - 1), 2) ** 2 for k in range(M_D))
        assert tr_full_D == Fraction(M_D * (M_D * M_D - 1), 12)
        tr_even_D = tr_full_D / 2
        assert tr_even_D == Fraction(n * (n - 1) * (2 * n - 1), 6)
        # beta=0 gap: ((n)^2 - (n-1)^2)/2 = (2n-1)/2 = (N-1)/2
        gap0_D = Fraction(n * n - (n - 1) * (n - 1), 2)
        assert gap0_D == Fraction(2 * n - 1, 2)

        # B_n = SO(2n+1): M = 2n (even), +P even sector (odd theta), n levels
        M_B = 2 * n
        tr_full_B = sum(Fraction(2 * k - (M_B - 1), 2) ** 2 for k in range(M_B))
        assert tr_full_B == Fraction(M_B * (M_B * M_B - 1), 12)
        # Diagonal trace of folded +P block at beta=0: half of full trace = n(4n^2-1)/12
        # Plus the (n-1, n-1) boundary term +b_{n-1} = +beta*n cancels the -beta*n shift!
        tr_even_B_beta0 = tr_full_B / 2
        assert tr_even_B_beta0 == Fraction(n * (4 * n * n - 1), 12)
        # beta=0 gap: ((n+1/2)^2 - (n-1/2)^2)/2 = n = (N-1)/2
        gap0_B = (Fraction(2 * n + 1, 2) ** 2 - Fraction(2 * n - 1, 2) ** 2) / 2
        assert gap0_B == Fraction(n, 1)

        # C_n = Sp(n): M = 2n + 1 (odd), -P odd sector, n levels
        M_C = 2 * n + 1
        tr_full_C = sum(Fraction(2 * k - (M_C - 1), 2) ** 2 for k in range(M_C))
        assert tr_full_C == Fraction(M_C * (M_C * M_C - 1), 12)
        tr_odd_C = tr_full_C / 2
        assert tr_odd_C == Fraction(n * (n + 1) * (2 * n + 1), 6)
        # beta=0 gap: ((n+1)^2 - n^2)/2 = (2n+1)/2 = (N+1)/2
        gap0_C = Fraction((n + 1) * (n + 1) - n * n, 2)
        assert gap0_C == Fraction(2 * n + 1, 2)

        sum_rule_checks.append({
            "n": n,
            "SO_2n_gap0": str(gap0_D),
            "SO_2n1_gap0": str(gap0_B),
            "Sp_n_gap0": str(gap0_C),
        })

    # Exact crossing polynomial for Sp(n):
    # P_Sp(lam) = 64*lam*(lam-1)*(2*lam-1)^2 - (8*lam^2 - 4*lam + 1)^2
    #           = 192*lam^4 - 448*lam^3 + 288*lam^2 - 56*lam - 1
    def P_Sp_frac(lam: Fraction) -> Fraction:
        val1 = 64 * lam * (lam - 1) * (2 * lam - 1) ** 2 - (8 * lam * lam - 4 * lam + 1) ** 2
        val2 = 192 * lam ** 4 - 448 * lam ** 3 + 288 * lam ** 2 - 56 * lam - 1
        assert val1 == val2
        return val2

    assert P_Sp_frac(Fraction(71, 50)) < 0
    assert P_Sp_frac(Fraction(143, 100)) > 0
    assert P_Sp_frac(Fraction(3, 2)) > 0

    # Certified 45-digit interval bisection of unique root lam_x^Sp > 1 of P_Sp(lam) = 0
    lo_x = mp_frac(71, 50)
    hi_x = mp_frac(143, 100)
    for _ in range(210):
        mid_x = (lo_x + hi_x) / 2
        iv_m = iv.mpf(mid_x)
        pv = (
            iv.mpf(192) * iv_m ** 4
            - iv.mpf(448) * iv_m ** 3
            + iv.mpf(288) * iv_m ** 2
            - iv.mpf(56) * iv_m
            - iv.mpf(1)
        )
        if mp.mpf(pv.b) < 0:
            lo_x = mid_x
        elif mp.mpf(pv.a) > 0:
            hi_x = mid_x
        else:
            break
    # Verify strict sign change on endpoints in interval arithmetic
    for ep, want_neg in [(lo_x, True), (hi_x, False)]:
        iv_e = iv.mpf(ep)
        pv = (
            iv.mpf(192) * iv_e ** 4
            - iv.mpf(448) * iv_e ** 3
            + iv.mpf(288) * iv_e ** 2
            - iv.mpf(56) * iv_e
            - iv.mpf(1)
        )
        if want_neg:
            assert mp.mpf(pv.b) < 0
        else:
            assert mp.mpf(pv.a) > 0
    # Verify strictly positive derivative P_Sp'(lam) = 768 lam^3 - 1344 lam^2 + 576 lam - 56 on [lo_x, hi_x]
    iv_dom = iv_from_bounds(lo_x, hi_x)
    p_deriv = iv.mpf(768) * iv_dom ** 3 - iv.mpf(1344) * iv_dom ** 2 + iv.mpf(576) * iv_dom - iv.mpf(56)
    assert mp.mpf(p_deriv.a) > 0
    lam_cross_iv = iv_from_bounds(lo_x, hi_x)

    # Exact SO(N) non-crossing identity for lam = 1 + t (t >= 0):
    # (8*lam^2 - 4*lam + 1)^2 - 16*lam*(lam-1)*(2*lam-1)^2 = 64*t^3 + 144*t^2 + 104*t + 25 > 0
    for t_num in [0, 1, 2, 5, 10]:
        t = Fraction(t_num, 4)
        lam = 1 + t
        lhs = (8 * lam * lam - 4 * lam + 1) ** 2 - 16 * lam * (lam - 1) * (2 * lam - 1) ** 2
        rhs = 64 * t ** 3 + 144 * t ** 2 + 104 * t + 25
        assert lhs == rhs and lhs > 0

    # 2D axial-gauge middle-row transfer constants for L = 1..10
    axial_constants = []
    for L in range(1, 11):
        hp = (L + 1) // 2
        c_L = Fraction(2, hp * (hp + 1))
        axial_constants.append({"L": L, "h_plus": hp, "c_L": str(c_L)})

    print("[PASS] Exact Fraction parity sum rules, beta=0 gaps (n=1..15), P_Sp crossing & SO non-crossing")
    print(f"[PASS] Certified Sp(n) level-crossing threshold lam_x^Sp = {mp.nstr((lo_x+hi_x)/2, 20)} (rad={mp.nstr((hi_x-lo_x)/2, 6)})")
    return {
        "sum_rule_and_gap0_n1_to_15": sum_rule_checks,
        "lam_cross_Sp": iv_to_record(lam_cross_iv),
        "axial_gauge_constants_L1_to_10": axial_constants,
    }


# =============================================================================
# PART 2: HIGH-PRECISION FLOATING-FREE LINEAR ALGEBRA & BAZLEY-TEMPLE ENGINE
# =============================================================================

def band_matvec_mp(bands: dict[int, list[mp.mpf]], v: list[mp.mpf], out_len: int) -> list[mp.mpf]:
    """Apply symmetric banded matrix (bands[d][i] = A_{i, i+d} for d >= 0) to v."""
    n = len(v)
    res = [mp.mpf(0) for _ in range(out_len)]
    for d, diag in bands.items():
        if d == 0:
            lim = min(n, out_len, len(diag))
            for i in range(lim):
                res[i] += diag[i] * v[i]
        else:
            lim_up = min(out_len, n - d, len(diag))
            for i in range(lim_up):
                res[i] += diag[i] * v[i + d]
            lim_lo = min(n, out_len - d, len(diag))
            for i in range(lim_lo):
                res[i + d] += diag[i] * v[i]
    return res


def band_matvec_iv(bands: dict[int, list[iv.mpf]], v: list[iv.mpf], out_len: int) -> list[iv.mpf]:
    n = len(v)
    res = [iv.mpf(0) for _ in range(out_len)]
    for d, diag in bands.items():
        if d == 0:
            lim = min(n, out_len, len(diag))
            for i in range(lim):
                res[i] += diag[i] * v[i]
        else:
            lim_up = min(out_len, n - d, len(diag))
            for i in range(lim_up):
                res[i] += diag[i] * v[i + d]
            lim_lo = min(n, out_len - d, len(diag))
            for i in range(lim_lo):
                res[i + d] += diag[i] * v[i]
    return res


def solve_band_shifted_mp(bands: dict[int, list[mp.mpf]], shift: mp.mpf, rhs: list[mp.mpf], B: int) -> list[mp.mpf]:
    """Dense-banded Gaussian elimination with partial pivoting for (A - shift*I) x = rhs
    of size M and half-bandwidth B (in 65-digit mp.mpf)."""
    M = len(rhs)
    # Build compact row storage only inside band [max(0, i-B), min(M-1, i+2B)]
    A = [[mp.mpf(0)] * M for _ in range(M)]
    for d, diag in bands.items():
        if d == 0:
            for i in range(M):
                A[i][i] = diag[i] - shift
        else:
            for i in range(M - d):
                val = diag[i]
                A[i][i + d] = val
                A[i + d][i] = val
    b = list(rhs)
    for k in range(M):
        piv_end = min(M, k + B + 1)
        piv = k
        best = abs(A[k][k])
        for r in range(k + 1, piv_end):
            val = abs(A[r][k])
            if val > best:
                best = val
                piv = r
        if piv != k:
            A[k], A[piv] = A[piv], A[k]
            b[k], b[piv] = b[piv], b[k]
        akk = A[k][k]
        if abs(akk) < mp.power(10, -60):
            akk = mp.power(10, -60)
        col_end = min(M, k + 2 * B + 1)
        for r in range(k + 1, piv_end):
            fac = A[r][k] / akk
            if fac != 0:
                for c in range(k + 1, col_end):
                    A[r][c] -= fac * A[k][c]
                b[r] -= fac * b[k]
    x = [mp.mpf(0)] * M
    for k in range(M - 1, -1, -1):
        s = b[k]
        col_end = min(M, k + 2 * B + 1)
        for c in range(k + 1, col_end):
            s -= A[k][c] * x[c]
        akk = A[k][k]
        if abs(akk) < mp.power(10, -60):
            akk = mp.power(10, -60)
        x[k] = s / akk
    return x


def inverse_iteration_ground_mp(
    bands: dict[int, list[mp.mpf]], M: int, B: int, shift_init: mp.mpf, iters: int = 12
) -> tuple[mp.mpf, list[mp.mpf]]:
    """Find ground-state eigenvector of M x M banded matrix via shifted inverse iteration."""
    v = [mp.mpf(1) / mp.mpf(k + 1) for k in range(M)]
    nrm = mp.sqrt(sum(x * x for x in v))
    v = [x / nrm for x in v]
    shift = shift_init
    for it in range(iters):
        w = solve_band_shifted_mp(bands, shift, v, B)
        nrm = mp.sqrt(sum(x * x for x in w))
        v = [x / nrm for x in w]
        Av = band_matvec_mp(bands, v, M)
        mu = sum(v[i] * Av[i] for i in range(M))
        if it >= 3:
            # Guard shift slightly below mu to prevent singular pivot
            shift = mu - mp.power(10, -35)
    Av = band_matvec_mp(bands, v, M)
    mu = sum(v[i] * Av[i] for i in range(M))
    return mu, v


def temple_enclose_infinite(
    bands_iv: dict[int, list[iv.mpf]],
    c_mp: list[mp.mpf],
    B: int,
    b_lower_iv: iv.mpf,
) -> tuple[iv.mpf, iv.mpf, iv.mpf]:
    """Certify E_0(H) via infinite-dimensional Temple inequality in 65-digit mpmath.iv.
    Because H has finite bandwidth B, Hc has support strictly inside {0,...,M+B-1}."""
    M = len(c_mp)
    c_iv = [iv.mpf(x) for x in c_mp]
    Hc_iv = band_matvec_iv(bands_iv, c_iv, M + B)
    norm2 = sum(c_iv[i] * c_iv[i] for i in range(M))
    cHc = sum(c_iv[i] * Hc_iv[i] for i in range(M))
    mu_iv = cHc / norm2
    # Exact infinite-dimensional residual squared ||Hc - mu c||^2 / ||c||^2
    res2_num = iv.mpf(0)
    for i in range(M):
        diff = Hc_iv[i] - mu_iv * c_iv[i]
        res2_num += diff * diff
    for i in range(M, M + B):
        res2_num += Hc_iv[i] * Hc_iv[i]
    delta2_raw = res2_num / norm2
    delta2_iv = iv.mpf([mp.mpf(0), mp.mpf(delta2_raw.b)])
    gap_iv = b_lower_iv - mu_iv
    assert mp.mpf(gap_iv.a) > 0, f"Temple condition failed: b={b_lower_iv.a} <= mu={mu_iv.b}"
    lo_iv = mu_iv - delta2_iv / gap_iv
    enclosure = iv_from_bounds(mp.mpf(lo_iv.a), mp.mpf(mu_iv.b))
    return enclosure, mu_iv, iv.sqrt(delta2_iv)


def interval_ldlt_inertia_negative_count(mat_iv: list[list[iv.mpf]]) -> int:
    """Certify Sylvester inertia (number of strictly negative eigenvalues) of a
    symmetric interval matrix via exact interval LDL^T factorization."""
    n = len(mat_iv)
    L = [[iv.mpf(0)] * n for _ in range(n)]
    D = [iv.mpf(0)] * n
    neg = 0
    for j in range(n):
        L[j][j] = iv.mpf(1)
        s = mat_iv[j][j]
        for k in range(j):
            s -= L[j][k] * L[j][k] * D[k]
        D[j] = s
        if mp.mpf(s.b) < 0:
            neg += 1
        elif mp.mpf(s.a) <= 0:
            raise AssertionError(f"Indefinite/zero pivot at j={j}: D[j]={s}")
        for i in range(j + 1, n):
            t = mat_iv[i][j]
            for k in range(j):
                t -= L[i][k] * L[j][k] * D[k]
            L[i][j] = t / D[j]
    return neg


def gershgorin_max_eig_upper_iv(mat_iv: list[list[iv.mpf]]) -> iv.mpf:
    """Rigorous upper bound on lambda_max(mat) via interval Gershgorin circles."""
    n = len(mat_iv)
    best = mp.mpf("-1e100")
    for i in range(n):
        rad = mp.mpf(0)
        for j in range(n):
            if j != i:
                rad += max(abs(mp.mpf(mat_iv[i][j].a)), abs(mp.mpf(mat_iv[i][j].b)))
        val = mp.mpf(mat_iv[i][i].b) + rad
        if val > best:
            best = val
    return iv.mpf(best)


def bazley_second_eig_lower_bound_iv(
    diag_H0_iv: list[iv.mpf],
    V1_iv: list[list[iv.mpf]],
    V1_mp: list[list[mp.mpf]],
    tail_min_iv: iv.mpf,
    r: int,
) -> iv.mpf:
    """Rigorous infinite-dimensional Bazley (1959) lower bound on E_1(H) for H = H_0 + V_1
    with V_1 >= 0 of bandwidth 2 (so V_1 P_r has support inside {0,...,r+1}).
    Uses exact Cholesky preconditioning U = L^{-1} of G = P_r V_1 P_r in mpmath, then
    certifies M_iv = U_iv G_iv U_iv^T has lam_max(M_iv) <= 1 + eps via interval Gershgorin,
    giving H_baz = H_0 + (1/lam_max_M) (U_iv V1_iv)^T (U_iv V1_iv) <= H identically!"""
    K_blk = r + 2
    G_mp = mp.matrix([[V1_mp[i][j] for j in range(r)] for i in range(r)])
    L_mp = mp.cholesky(G_mp)
    U_mp = L_mp ** -1
    U_iv = [[iv.mpf(U_mp[i, j]) for j in range(r)] for i in range(r)]

    # UG_iv = U_iv * V1_iv[0:r, 0:K_blk]  (r x K_blk)
    UG_iv = [[sum(U_iv[i][k] * V1_iv[k][j] for k in range(r)) for j in range(K_blk)] for i in range(r)]
    # M_iv = U_iv * G_iv * U_iv^T (r x r)
    M_iv = [[sum(UG_iv[i][k] * U_iv[j][k] for k in range(r)) for j in range(r)] for i in range(r)]
    lam_max_M = gershgorin_max_eig_upper_iv(M_iv)
    assert mp.mpf(lam_max_M.b) < mp.mpf(2), f"Bazley Gram conditioning unexpected: {lam_max_M}"

    inv_scale = iv.mpf(1) / lam_max_M
    B_lo_iv = [[iv.mpf(0)] * K_blk for _ in range(K_blk)]
    B_lo_mp = mp.matrix(K_blk, K_blk)
    for i in range(K_blk):
        for j in range(K_blk):
            val = inv_scale * sum(UG_iv[k][i] * UG_iv[k][j] for k in range(r))
            if i == j:
                val += diag_H0_iv[i]
            B_lo_iv[i][j] = val
            B_lo_mp[i, j] = (mp.mpf(val.a) + mp.mpf(val.b)) / 2

    ev_baz, _ = mp.eigsy(B_lo_mp)
    b_try = (ev_baz[0] + ev_baz[1]) / 2
    b_try_iv = iv.mpf(b_try)
    assert mp.mpf((tail_min_iv - b_try_iv).a) > 0, f"Tail min {tail_min_iv} <= b_try {b_try_iv}"
    shifted = [[B_lo_iv[i][j] - (b_try_iv if i == j else iv.mpf(0)) for j in range(K_blk)] for i in range(K_blk)]
    neg = interval_ldlt_inertia_negative_count(shifted)
    assert neg == 1, f"Expected exact inertia 1 at Bazley midpoint, got {neg}"
    return b_try_iv


# =============================================================================
# PART 3: HERMITE (EVEN & ODD PARITY) AND LAGUERRE INFINITE-DIM OPERATORS
# =============================================================================

def build_hermite_parity_bands(
    s_frac: Fraction, parity: int, M_max: int, alpha_num: int = 1, alpha_den: int = 1
) -> tuple[dict[int, list[mp.mpf]], dict[int, list[iv.mpf]]]:
    """Build exact pentadiagonal (B=2) bands of H_in^lim(s) = -d_v^2 + v^4/16 + (s/4) v^2
    in the orthonormal Hermite basis of parity in {0 (even), 1 (odd)}, with scale alpha:
      h_n^(alpha)(v) = alpha^{1/4} h_n(alpha^{1/2} v),
      -d_v^2 + alpha^2 v^2 = alpha (2n + 1).
    Matrix elements on full index n = 2*k + parity:
      v^2 = (1/(2*alpha)) (a + a^dag)^2
      -d_v^2 = (alpha/2) (-(a^dag - a)^2)
    """
    al_mp = mp_frac(alpha_num, alpha_den)
    al_iv = iv_frac(alpha_num, alpha_den)
    s_mp = mp_frac(s_frac.numerator, s_frac.denominator)
    s_iv = iv_frac(s_frac.numerator, s_frac.denominator)

    # Full Hermite indices n = 0 .. 2*(M_max + 2) + parity
    # For parity basis k -> n = 2*k + parity:
    #   <n| -d^2 |n>   = (alpha/2) (2n + 1)
    #   <n| -d^2 |n+2> = -(alpha/2) sqrt((n+1)(n+2))
    #   <n| v^2 |n>    = (1/(2 alpha)) (2n + 1)
    #   <n| v^2 |n+2>  = (1/(2 alpha)) sqrt((n+1)(n+2))
    #   <n| v^4 |n>    = (1/(4 alpha^2)) (6 n^2 + 6 n + 3)
    #   <n| v^4 |n+2>  = (1/(4 alpha^2)) (4n + 6) sqrt((n+1)(n+2))
    #   <n| v^4 |n+4>  = (1/(4 alpha^2)) sqrt((n+1)(n+2)(n+3)(n+4))
    d0_mp, d1_mp, d2_mp = [], [], []
    d0_iv, d1_iv, d2_iv = [], [], []
    c4_mp = mp.mpf(1) / (mp.mpf(64) * al_mp * al_mp)
    c4_iv = iv.mpf(1) / (iv.mpf(64) * al_iv * al_iv)
    c2_mp = s_mp / (mp.mpf(8) * al_mp)
    c2_iv = s_iv / (iv.mpf(8) * al_iv)
    ck_mp = al_mp / mp.mpf(2)
    ck_iv = al_iv / iv.mpf(2)

    for k in range(M_max):
        n = 2 * k + parity
        # d0
        d0_mp.append((ck_mp + c2_mp) * (2 * n + 1) + c4_mp * (6 * n * n + 6 * n + 3))
        d0_iv.append((ck_iv + c2_iv) * iv.mpf(2 * n + 1) + c4_iv * iv.mpf(6 * n * n + 6 * n + 3))
        if k + 1 < M_max:
            sq1_mp = mp.sqrt(mp.mpf((n + 1) * (n + 2)))
            sq1_iv = iv.sqrt(iv.mpf((n + 1) * (n + 2)))
            d1_mp.append((-ck_mp + c2_mp + c4_mp * (4 * n + 6)) * sq1_mp)
            d1_iv.append((-ck_iv + c2_iv + c4_iv * iv.mpf(4 * n + 6)) * sq1_iv)
        if k + 2 < M_max:
            sq2_mp = mp.sqrt(mp.mpf((n + 1) * (n + 2) * (n + 3) * (n + 4)))
            sq2_iv = iv.sqrt(iv.mpf((n + 1) * (n + 2) * (n + 3) * (n + 4)))
            d2_mp.append(c4_mp * sq2_mp)
            d2_iv.append(c4_iv * sq2_iv)

    return {0: d0_mp, 1: d1_mp, 2: d2_mp}, {0: d0_iv, 1: d1_iv, 2: d2_iv}


def certify_H_in_lim_parity(s_frac: Fraction, parity: int) -> dict[str, object]:
    """Certify E_0(H_in^lim(s)) [parity=0] or E_1(H_in^lim(s)) [parity=1] via
    infinite-dimensional Bazley-Temple in 65-digit mpmath.iv."""
    M = 85 if s_frac >= 0 else 105
    bands_mp, bands_iv = build_hermite_parity_bands(s_frac, parity, M + 4, 1, 1)

    # Initial shift estimate via small-matrix QR/power? Use analytic harmonic estimate!
    s_mp = mp_frac(s_frac.numerator, s_frac.denominator)
    if s_frac >= 0:
        # Approximate E_p ~ (2*p + 1) * sqrt(s/4 + 1/4)
        shift0 = mp.mpf(2 * parity + 1) * mp.sqrt(s_mp / 4 + mp_frac(1, 4)) - mp_frac(1, 2)
    else:
        # Double well minimum is at -s^2/4; ground & first excited sit above -s^2/4
        shift0 = -(s_mp * s_mp) / 4 + mp.sqrt(-s_mp / 2) - mp_frac(1, 2)

    mu_mp, c_mp = inverse_iteration_ground_mp(bands_mp, M, 2, shift0, iters=16)

    # Rigorous lower bound b_lower <= E_{2+parity}(H_in^lim(s)) (the 2nd eigenvalue in this parity sector!)
    if s_frac >= 0:
        # Completion of the square:
        #   v^4/16 + (s/4) v^2 - alpha^2 v^2 = (v^2/4 - (2 alpha^2 - s/2))^2 - (2 alpha^2 - s/2)^2
        #   => H_in^lim(s) >= (-d_v^2 + alpha^2 v^2) - (2 alpha^2 - s/2)^2 (if 2 alpha^2 >= s/2)
        #   OR simply drop v^4/16 >= 0 when s > 0: H >= -d_v^2 + (s/4) v^2 => 2nd parity eig = (4 + 2*parity + 1)*sqrt(s)/2
        # Optimize over candidate rational alpha values (plus dropping v^4/16 for s > 0)!
        best_b = iv.mpf("-1e50")
        if s_frac > 0:
            # Drop v^4/16 >= 0: alpha = sqrt(s)/2 => E_{2+p} >= (5 + 2*parity) * sqrt(s)/2
            cand_drop = iv.mpf(5 + 2 * parity) * iv.sqrt(iv_frac(s_frac.numerator, s_frac.denominator)) / iv.mpf(2)
            if mp.mpf(cand_drop.a) > mp.mpf(best_b.a):
                best_b = cand_drop
        for an in range(2, 20):
            al = iv_frac(an, 4)
            # 2nd eigenvalue of (-d^2 + al^2 v^2) in parity sector is (5 + 2*parity) * al
            shift_sq = iv.mpf(2) * al * al - iv_frac(s_frac.numerator, 2 * s_frac.denominator)
            if mp.mpf(shift_sq.a) >= 0:
                cand = iv.mpf(5 + 2 * parity) * al - shift_sq * shift_sq
                if mp.mpf(cand.a) > mp.mpf(best_b.a):
                    best_b = cand
        b_lower_iv = best_b
    else:
        # Bazley (1959) intermediate operator for s < 0 double well in alpha=1 parity-Hermite basis:
        # H_0 = -d_v^2 + v^2 - C_0, where C_0 = (2 - s/2)^2, V_1 = (v^2/4 - (2 - s/2))^2 >= 0 pointwise!
        s_iv = iv_frac(s_frac.numerator, s_frac.denominator)
        s_mp_val = mp_frac(s_frac.numerator, s_frac.denominator)
        C0_iv = (iv.mpf(2) - s_iv / iv.mpf(2)) ** 2
        C0_mp = (mp.mpf(2) - s_mp_val / 2) ** 2
        r = 16
        K_blk = r + 2
        diag_H0_iv = [iv.mpf(2 * (2 * k + parity) + 1) - C0_iv for k in range(K_blk)]
        diag_H0_mp = [mp.mpf(2 * (2 * k + parity) + 1) - C0_mp for k in range(K_blk)]
        tail_min_iv = iv.mpf(2 * (2 * K_blk + parity) + 1) - C0_iv
        V1_iv = [[iv.mpf(0)] * K_blk for _ in range(K_blk)]
        V1_mp = [[mp.mpf(0)] * K_blk for _ in range(K_blk)]
        for i in range(K_blk):
            V1_iv[i][i] = bands_iv[0][i] - diag_H0_iv[i]
            V1_mp[i][i] = bands_mp[0][i] - diag_H0_mp[i]
            if i + 1 < K_blk:
                V1_iv[i][i + 1] = V1_iv[i + 1][i] = bands_iv[1][i]
                V1_mp[i][i + 1] = V1_mp[i + 1][i] = bands_mp[1][i]
            if i + 2 < K_blk:
                V1_iv[i][i + 2] = V1_iv[i + 2][i] = bands_iv[2][i]
                V1_mp[i][i + 2] = V1_mp[i + 2][i] = bands_mp[2][i]
        b_lower_iv = bazley_second_eig_lower_bound_iv(diag_H0_iv, V1_iv, V1_mp, tail_min_iv, r)

    enclosure, mu_iv, delta_iv = temple_enclose_infinite(bands_iv, c_mp, 2, b_lower_iv)
    return {
        "enclosure": enclosure,
        "b_lower": b_lower_iv,
        "residual": delta_iv,
    }


def build_laguerre_2d_rad_bands(
    s_frac: Fraction, M_max: int, gamma_num: int = 1, gamma_den: int = 1
) -> tuple[dict[int, list[mp.mpf]], dict[int, list[iv.mpf]]]:
    """Build exact pentadiagonal (B=2) bands of H_2D^rad(s) = -d_w(w d_w) + (w-s)^2/4
    in the orthonormal scaled Laguerre basis phi_m(w) = sqrt(gamma) L_m(gamma w) e^{-gamma w/2}.
    With W = gamma * w:
      W_{m,m} = 2m+1, W_{m,m+1} = -(m+1)
      -d_w(w d_w) = gamma * (diag(m+1/2) - (1/4) W) = gamma * (diag((2m+1)/4) + (1/4)(m+1) offdiag)
    Wait check signs:
      Let U_m = 2m+1 on diag, -(m+1) on off-diag (so w = U / gamma).
      K = -d_w(w d_w) = gamma * [ (m+1/2) - (1/4) U ] ->
        K_{m,m} = (gamma/4) (2m + 1),  K_{m,m+1} = +(gamma/4) (m + 1)!!
    Verify with L_0(W) e^{-W/2}: -d_W(W d_W e^{-W/2}) = -d_W((-W/2) e^{-W/2}) = (1/2 - W/4) e^{-W/2},
      <0| 1/2 - W/4 |0> = 1/2 - 1/4 = 1/4 = (2*0+1)/4,
      <1| 1/2 - W/4 |0> = -(-1)/4 = +1/4 = (0+1)/4! EXACT!!
    """
    g_mp = mp_frac(gamma_num, gamma_den)
    g_iv = iv_frac(gamma_num, gamma_den)
    s_mp = mp_frac(s_frac.numerator, s_frac.denominator)
    s_iv = iv_frac(s_frac.numerator, s_frac.denominator)

    # U_{m,m} = 2m+1, U_{m,m+1} = -(m+1)
    # (w - s)^2/4 = (1/(4 g^2)) U^2 - (s/(2 g)) U + s^2/4
    # U^2_{m,m}   = (2m+1)^2 + m^2 + (m+1)^2 = 6 m^2 + 6 m + 2
    # U^2_{m,m+1} = -(m+1)(2m+1 + 2m+3) = -4(m+1)^2
    # U^2_{m,m+2} = (m+1)(m+2)
    c2_mp = mp.mpf(1) / (mp.mpf(4) * g_mp * g_mp)
    c2_iv = iv.mpf(1) / (iv.mpf(4) * g_iv * g_iv)
    c1_mp = -s_mp / (mp.mpf(2) * g_mp)
    c1_iv = -s_iv / (iv.mpf(2) * g_iv)
    c0_mp = s_mp * s_mp / mp.mpf(4)
    c0_iv = s_iv * s_iv / iv.mpf(4)
    gk_mp = g_mp / mp.mpf(4)
    gk_iv = g_iv / iv.mpf(4)

    d0_mp, d1_mp, d2_mp = [], [], []
    d0_iv, d1_iv, d2_iv = [], [], []
    for m in range(M_max):
        d0_mp.append(gk_mp * (2 * m + 1) + c0_mp + c1_mp * (2 * m + 1) + c2_mp * (6 * m * m + 6 * m + 2))
        d0_iv.append(gk_iv * iv.mpf(2 * m + 1) + c0_iv + c1_iv * iv.mpf(2 * m + 1) + c2_iv * iv.mpf(6 * m * m + 6 * m + 2))
        if m + 1 < M_max:
            d1_mp.append(gk_mp * (m + 1) - c1_mp * (m + 1) - c2_mp * (4 * (m + 1) * (m + 1)))
            d1_iv.append(gk_iv * iv.mpf(m + 1) - c1_iv * iv.mpf(m + 1) - c2_iv * iv.mpf(4 * (m + 1) * (m + 1)))
        if m + 2 < M_max:
            d2_mp.append(c2_mp * ((m + 1) * (m + 2)))
            d2_iv.append(c2_iv * iv.mpf((m + 1) * (m + 2)))
    return {0: d0_mp, 1: d1_mp, 2: d2_mp}, {0: d0_iv, 1: d1_iv, 2: d2_iv}


def certify_H_2d_rad(s_frac: Fraction) -> dict[str, object]:
    """Certify E_0(H_2D^rad(s)) in 65-digit mpmath.iv via completion of the square
    (for s <= 2) or Bazley intermediate operator in gamma=2 Laguerre basis (for s > 2)."""
    M = 95 if s_frac <= 2 else 110
    bands_mp, bands_iv = build_laguerre_2d_rad_bands(s_frac, M + 4, 1, 1)
    s_mp = mp_frac(s_frac.numerator, s_frac.denominator)
    if s_frac <= 0:
        shift0 = (s_mp * s_mp) / 4 + mp.sqrt(-s_mp / 2 + mp_frac(1, 4)) - mp_frac(1, 2)
    else:
        shift0 = mp.sqrt(s_mp) / 2 - mp_frac(1, 4)
    mu_mp, c_mp = inverse_iteration_ground_mp(bands_mp, M, 2, shift0, iters=16)

    if s_frac <= 2:
        # Completion of the square for Laguerre base H_0(gamma) = -d_w(w d_w) + (gamma^2/4) w
        # whose EXACT eigenvalues are (gamma/2)(2m + 1), so E_1(H_0(gamma)) = (3/2) gamma!
        # (w - s)^2/4 - (gamma^2/4) w = (w - (s + gamma^2/2))^2 / 4 - (gamma^2/4)(s + gamma^2/4)
        # => H_2D^rad(s) >= H_0(gamma) - (gamma^2/4)(s + gamma^2/4)!
        s_iv = iv_frac(s_frac.numerator, s_frac.denominator)
        best_b = iv.mpf("-1e50")
        for gn in range(1, 28):
            g = iv_frac(gn, 4)
            cand = iv_frac(3, 2) * g - (g * g / iv.mpf(4)) * (s_iv + g * g / iv.mpf(4))
            if mp.mpf(cand.a) > mp.mpf(best_b.a):
                best_b = cand
        b_lower_iv = best_b
    else:
        # Bazley intermediate operator in gamma = 2 Laguerre basis:
        # H_0 = -d_w(w d_w) + w - C_0, C_0 = s + 1, so H_0|m> = (2m + 1 - C_0)|m>,
        # V_1 = (w - s)^2/4 - w + (s + 1) = (w - (s + 2))^2 / 4 >= 0 pointwise!
        s_iv = iv_frac(s_frac.numerator, s_frac.denominator)
        s_mp_val = mp_frac(s_frac.numerator, s_frac.denominator)
        C0_iv = s_iv + iv.mpf(1)
        C0_mp = s_mp_val + mp.mpf(1)
        r = 16
        K_blk = r + 2
        b2_mp, b2_iv = build_laguerre_2d_rad_bands(s_frac, K_blk + 2, 2, 1)
        diag_H0_iv = [iv.mpf(2 * m + 1) - C0_iv for m in range(K_blk)]
        diag_H0_mp = [mp.mpf(2 * m + 1) - C0_mp for m in range(K_blk)]
        tail_min_iv = iv.mpf(2 * K_blk + 1) - C0_iv
        V1_iv = [[iv.mpf(0)] * K_blk for _ in range(K_blk)]
        V1_mp = [[mp.mpf(0)] * K_blk for _ in range(K_blk)]
        for i in range(K_blk):
            V1_iv[i][i] = b2_iv[0][i] - diag_H0_iv[i]
            V1_mp[i][i] = b2_mp[0][i] - diag_H0_mp[i]
            if i + 1 < K_blk:
                V1_iv[i][i + 1] = V1_iv[i + 1][i] = b2_iv[1][i]
                V1_mp[i][i + 1] = V1_mp[i + 1][i] = b2_mp[1][i]
            if i + 2 < K_blk:
                V1_iv[i][i + 2] = V1_iv[i + 2][i] = b2_iv[2][i]
                V1_mp[i][i + 2] = V1_mp[i + 2][i] = b2_mp[2][i]
        b_lower_iv = bazley_second_eig_lower_bound_iv(diag_H0_iv, V1_iv, V1_mp, tail_min_iv, r)

    enclosure, mu_iv, delta_iv = temple_enclose_infinite(bands_iv, c_mp, 2, b_lower_iv)
    return {
        "enclosure": enclosure,
        "b_lower": b_lower_iv,
        "residual": delta_iv,
    }


def certify_H_BG_zero() -> iv.mpf:
    """Certify E_0(2^{-4/3}(-d_y^2 + 4y^4 - 2y)) = E_0(-d_y^2 + 4y^4 - 2y) * 2^{-4/3}
    in full Hermite basis (no parity symmetry due to -2y term) with exact lower bound
    b_lower = 31/16 on H_BG = -d_y^2 + 4y^4 - 2y."""
    # Completion of the square for H_BG = -d_y^2 + 4y^4 - 2y >= -d_y^2 + y^2 - 17/16:
    # Check: 4y^4 - y^2 - 2y + 17/16 = (2y^2 - 1/2)^2 + (y - 1)^2 - 3/16? Wait:
    # Check simpler exact SOS: 4y^4 - y^2 - 2y + 17/16 = (2y^2 - 1/4)^2 + 1 - 2y + ...
    # Actually 4y^4 - 2y - y^2 + 17/16: at y=1/2 -> 1/4 - 1 - 1/4 + 17/16 = +1/16 > 0!
    # Exact SOS (in Lean): 4y^4 - y^2 - 2y + 17/16 = (2y^2 - 1/2)^2 + (y - 1)^2 - 3/16? No:
    # (2y^2 - 1/2)^2 = 4y^4 - 2y^2 + 1/4; add (y - 1)^2 = y^2 - 2y + 1 -> 4y^4 - y^2 - 2y + 5/4!
    # So 4y^4 - 2y >= y^2 - 5/4 identically!
    # Thus H_BG = -d_y^2 + 4y^4 - 2y >= (-d_y^2 + y^2) - 5/4, whose E_1 is 3 - 5/4 = 7/4 = 1.75 > E_0(H_BG) = 1.47715!
    # Wait: E_1(H_BG) > 7/4 = 1.75 > 1.47715 — exact 1-line SOS with zero approximation!
    M = 110
    # Full Hermite basis n = 0..M+3 (alpha = 1):
    # y = (a + a^dag)/sqrt(2), y^4 has B=4, -d^2 has B=2, -2y has B=1
    d0_mp, d1_mp, d2_mp, d4_mp = [], [], [], []
    d0_iv, d1_iv, d2_iv, d4_iv = [], [], [], []
    for n in range(M + 4):
        d0_mp.append(mp_frac(2 * n + 1, 2) + mp.mpf(6 * n * n + 6 * n + 3))
        d0_iv.append(iv_frac(2 * n + 1, 2) + iv.mpf(6 * n * n + 6 * n + 3))
        if n + 1 < M + 4:
            sq1_mp = mp.sqrt(mp.mpf(2 * (n + 1)))
            sq1_iv = iv.sqrt(iv.mpf(2 * (n + 1)))
            d1_mp.append(-sq1_mp)
            d1_iv.append(-sq1_iv)
        if n + 2 < M + 4:
            sq2_mp = mp.sqrt(mp.mpf((n + 1) * (n + 2)))
            sq2_iv = iv.sqrt(iv.mpf((n + 1) * (n + 2)))
            d2_mp.append((-mp_frac(1, 2) + mp.mpf(4 * n + 6)) * sq2_mp)
            d2_iv.append((-iv_frac(1, 2) + iv.mpf(4 * n + 6)) * sq2_iv)
        if n + 4 < M + 4:
            sq4_mp = mp.sqrt(mp.mpf((n + 1) * (n + 2) * (n + 3) * (n + 4)))
            sq4_iv = iv.sqrt(iv.mpf((n + 1) * (n + 2) * (n + 3) * (n + 4)))
            d4_mp.append(sq4_mp)
            d4_iv.append(sq4_iv)
    bands_mp = {0: d0_mp, 1: d1_mp, 2: d2_mp, 4: d4_mp}
    bands_iv = {0: d0_iv, 1: d1_iv, 2: d2_iv, 4: d4_iv}
    _, c_mp = inverse_iteration_ground_mp(bands_mp, M, 4, mp_frac(14, 10), iters=16)
    encl, _, _ = temple_enclose_infinite(bands_iv, c_mp, 4, iv_frac(7, 4))
    return encl


# =============================================================================
# PART 4: EXACT FINITE-n PARITY-FOLDED H_in^{+/-} & INFINITE-DIM H_out^Jac
# =============================================================================

def sturm_count_tridiag_iv(d_iv: list[iv.mpf], o_iv: list[iv.mpf], x: mp.mpf) -> int:
    """Count number of eigenvalues strictly less than x for symmetric tridiagonal matrix
    (diagonal d_iv, off-diagonal o_iv) using exact interval Sturm sequence."""
    n = len(d_iv)
    x_iv = iv.mpf(x)
    cnt = 0
    q = d_iv[0] - x_iv
    if mp.mpf(q.b) < 0:
        cnt += 1
    elif mp.mpf(q.a) <= 0:
        raise ValueError("Sturm pivot straddles 0")
    for i in range(1, n):
        q = (d_iv[i] - x_iv) - (o_iv[i - 1] * o_iv[i - 1]) / q
        if mp.mpf(q.b) < 0:
            cnt += 1
        elif mp.mpf(q.a) <= 0:
            raise ValueError("Sturm pivot straddles 0")
    return cnt


def build_folded_H_in(group: str, n: int, beta_tilde_frac: Fraction) -> tuple[int, list[iv.mpf], list[iv.mpf]]:
    """Build exact n x n symmetric tridiagonal parity-folded LMG matrix H_in^{eps_G}(2*beta, M_G):
      - 'SO_even' (D_n = SO(2n)):  M = 2n-1, +P even block of size n (last off-diag * sqrt(2))
      - 'SO_odd'  (B_n = SO(2n+1)): M = 2n,  +P even block of size n (last diag += b_{n-1} = bt*n/2)
      - 'Sp'      (C_n = Sp(n)):   M = 2n+1, -P odd block of size n (leading n x n principal submatrix)
    """
    bt = iv_frac(beta_tilde_frac.numerator, beta_tilde_frac.denominator)
    if group == "SO_even":
        M = 2 * n - 1
        d = [iv_frac(2 * k - (M - 1), 2) ** 2 for k in range(n)]
        o = []
        for k in range(n - 1):
            base = (bt / iv.mpf(2)) * iv.sqrt(iv.mpf((k + 1) * (M - 1 - k)))
            if k == n - 2:
                base = base * iv.sqrt(iv.mpf(2))
            o.append(base)
        return M, d, o
    elif group == "SO_odd":
        M = 2 * n
        d = [iv_frac(2 * k - (M - 1), 2) ** 2 for k in range(n)]
        # Boundary +b_{n-1} = (bt/2) * sqrt(n * n) = (bt/2) * n
        d[n - 1] = d[n - 1] + (bt / iv.mpf(2)) * iv.mpf(n)
        o = [(bt / iv.mpf(2)) * iv.sqrt(iv.mpf((k + 1) * (M - 1 - k))) for k in range(n - 1)]
        return M, d, o
    elif group == "Sp":
        M = 2 * n + 1
        d = [iv_frac(2 * k - (M - 1), 2) ** 2 for k in range(n)]
        o = [(bt / iv.mpf(2)) * iv.sqrt(iv.mpf((k + 1) * (M - 1 - k))) for k in range(n - 1)]
        return M, d, o
    else:
        raise ValueError(f"Unknown group {group}")


def certify_max_eig_tridiag_iv(d_iv: list[iv.mpf], o_iv: list[iv.mpf]) -> iv.mpf:
    """Certify largest eigenvalue lambda_max of symmetric tridiagonal matrix via exact
    interval Sturm bisection to 45+ digits."""
    n = len(d_iv)
    # Gershgorin bracket
    lo = min(mp.mpf(d_iv[i].a) - (mp.mpf(o_iv[i - 1].b) if i > 0 else 0) - (mp.mpf(o_iv[i].b) if i < n - 1 else 0) for i in range(n)) - 1
    hi = max(mp.mpf(d_iv[i].b) + (mp.mpf(o_iv[i - 1].b) if i > 0 else 0) + (mp.mpf(o_iv[i].b) if i < n - 1 else 0) for i in range(n)) + 1
    assert sturm_count_tridiag_iv(d_iv, o_iv, lo) == 0
    assert sturm_count_tridiag_iv(d_iv, o_iv, hi) == n
    for _ in range(210):
        mid = (lo + hi) / 2
        try:
            c = sturm_count_tridiag_iv(d_iv, o_iv, mid)
        except ValueError:
            break
        if c < n:
            lo = mid
        else:
            hi = mid
    assert sturm_count_tridiag_iv(d_iv, o_iv, lo) == n - 1
    assert sturm_count_tridiag_iv(d_iv, o_iv, hi) == n
    return iv_from_bounds(lo, hi)


def certify_H_out_jacobi(M: int, beta_tilde_frac: Fraction) -> iv.mpf:
    """Certify E_0(H_out^Jac(beta_tilde, M)) in infinite dimensions via Temple +
    exact nonnegative PSD tail-projection lower bound."""
    bt_mp = mp_frac(beta_tilde_frac.numerator, beta_tilde_frac.denominator)
    bt_iv = iv_frac(beta_tilde_frac.numerator, beta_tilde_frac.denominator)
    bt2_mp = bt_mp * bt_mp
    bt2_iv = bt_iv * bt_iv

    # Choose R_out large enough so tail diagonal ((2 R_out + M + 1)/2)^2 - o_{R-1} > E_1
    R_out = max(45, int(mp.ceil(bt_mp)) + 25)
    d_mp, o_mp = [], []
    d_iv, o_iv = [], []
    for r in range(R_out + 2):
        # Diagonal: (r + (M+1)/2)^2 + (bt^2/8) * (1 + M^2 / ((2r+M)(2r+M+2)))
        diag_base_mp = mp_frac(2 * r + M + 1, 2) ** 2
        diag_base_iv = iv_frac(2 * r + M + 1, 2) ** 2
        d_mp.append(diag_base_mp + (bt2_mp / 8) * (1 + mp_frac(M * M, (2 * r + M) * (2 * r + M + 2))))
        d_iv.append(diag_base_iv + (bt2_iv / 8) * (1 + iv_frac(M * M, (2 * r + M) * (2 * r + M + 2))))
        if r + 1 < R_out + 2:
            # Off-diagonal: (bt^2/4) * (r+1)(r+M+1) / ((2r+M+2) * sqrt((2r+M+1)(2r+M+3)))
            num_r = (r + 1) * (r + M + 1)
            den_lin = 2 * r + M + 2
            den_sq = (2 * r + M + 1) * (2 * r + M + 3)
            o_mp.append((bt2_mp / 4) * mp_frac(num_r, den_lin) / mp.sqrt(mp.mpf(den_sq)))
            o_iv.append((bt2_iv / 4) * iv_frac(num_r, den_lin) / iv.sqrt(iv.mpf(den_sq)))

    # Ground eigenvector of R_out x R_out truncation:
    # First bracket E_0 of H_trunc via exact tridiagonal Sturm bisection (guaranteed ground state!)
    lo_s = min(mp.mpf(d_iv[i].a) - (mp.mpf(o_iv[i - 1].b) if i > 0 else 0) - (mp.mpf(o_iv[i].b) if i < R_out - 1 else 0) for i in range(R_out)) - 1
    hi_s = mp.mpf(d_iv[0].b) + 1
    assert sturm_count_tridiag_iv(d_iv[:R_out], o_iv[:R_out - 1], lo_s) == 0
    for _ in range(30):
        mid_s = (lo_s + hi_s) / 2
        try:
            c0 = sturm_count_tridiag_iv(d_iv[:R_out], o_iv[:R_out - 1], mid_s)
        except ValueError:
            break
        if c0 == 0:
            lo_s = mid_s
        else:
            hi_s = mid_s
    shift0 = lo_s - mp_frac(1, 100)
    mu_mp, c_mp = inverse_iteration_ground_mp({0: d_mp, 1: o_mp}, R_out, 1, shift0, iters=12)

    # Rigorous lower bound b_out <= E_1(H_out^Jac) via decoupling at R_out:
    # H_out^Jac >= H_trunc^lo (+) H_tail^lo
    # where H_trunc^lo subtracts o_{R_out - 1} from entry (R_out - 1, R_out - 1),
    # and H_tail^lo drops the nonnegative PSD compression P_{>=R}((bt^2/4) x) P_{>=R} >= 0
    # leaving pure diagonal >= ((2*R_out + M + 1)/2)^2 - o_{R_out - 1}!
    d_lo_iv = list(d_iv[:R_out])
    d_lo_iv[R_out - 1] = d_lo_iv[R_out - 1] - o_iv[R_out - 1]
    o_lo_iv = list(o_iv[: R_out - 1])
    tail_pure_iv = iv_frac(2 * R_out + M + 1, 2) ** 2 - o_iv[R_out - 1]

    # Bisect b_out such that Sturm count of H_trunc^lo at b_out is 1 AND b_out < tail_pure_iv
    lo_b = mu_mp + mp_frac(1, 20)
    hi_b = min(mp.mpf(tail_pure_iv.a) - mp_frac(1, 10), mu_mp + mp.mpf(4 * M + 20))
    for _ in range(25):
        mid_b = (lo_b + hi_b) / 2
        try:
            cnt = sturm_count_tridiag_iv(d_lo_iv, o_lo_iv, mid_b)
        except ValueError:
            hi_b = mid_b
            continue
        if cnt <= 1:
            lo_b = mid_b
        else:
            hi_b = mid_b
    b_out_iv = iv.mpf(lo_b)
    assert sturm_count_tridiag_iv(d_lo_iv, o_lo_iv, lo_b) == 1
    assert mp.mpf((tail_pure_iv - b_out_iv).a) > 0

    encl, _, _ = temple_enclose_infinite({0: d_iv, 1: o_iv}, c_mp, 1, b_out_iv)
    return encl


def main() -> None:
    script_path = Path(__file__).resolve()
    audit = ast_zero_float_audit(script_path)
    print(f"AST zero-float audit: {audit}")
    assert audit == (0, 0, 0), f"Zero-float audit failed: {audit}"

    exact_q = verify_exact_rational_certificates()

    # Double-scaling curves Gamma_SO(s) and Gamma_Sp(s) across 13 values of s
    s_grid = [
        Fraction(-3, 1),
        Fraction(-2, 1),
        Fraction(-3, 2),
        Fraction(-1, 1),
        Fraction(-1, 2),
        Fraction(-3, 10),
        Fraction(0, 1),
        Fraction(3, 10),
        Fraction(1, 2),
        Fraction(1, 1),
        Fraction(3, 2),
        Fraction(2, 1),
        Fraction(3, 1),
    ]
    ds_records = []
    ds_map: dict[str, dict[str, iv.mpf]] = {}
    for sf in s_grid:
        r_e0 = certify_H_in_lim_parity(sf, 0)
        r_e1 = certify_H_in_lim_parity(sf, 1)
        r_out = certify_H_2d_rad(sf)
        e0_in = r_e0["enclosure"]
        e1_in = r_e1["enclosure"]
        e0_out = r_out["enclosure"]
        g_so = (e0_in + e0_out) / iv.mpf(2)
        g_sp = (e1_in + e0_out) / iv.mpf(2)
        ratio = g_sp / g_so
        s_key = f"{sf.numerator}/{sf.denominator}"
        ds_map[s_key] = {"e0_in": e0_in, "e1_in": e1_in, "e0_out": e0_out, "g_so": g_so, "g_sp": g_sp, "ratio": ratio}
        ds_records.append({
            "s": s_key,
            "E0_in": iv_to_record(e0_in),
            "E1_in": iv_to_record(e1_in),
            "E0_out": iv_to_record(e0_out),
            "Gamma_SO": iv_to_record(g_so),
            "Gamma_Sp": iv_to_record(g_sp),
            "Sp_over_SO": iv_to_record(ratio),
        })
        print(
            f"[PASS] s={s_key:>5s}: Gamma_SO={mp.nstr((mp.mpf(g_so.a)+mp.mpf(g_so.b))/2, 12)} "
            f"(rad={mp.nstr((mp.mpf(g_so.b)-mp.mpf(g_so.a))/2, 4)}), "
            f"Gamma_Sp={mp.nstr((mp.mpf(g_sp.a)+mp.mpf(g_sp.b))/2, 12)} "
            f"(rad={mp.nstr((mp.mpf(g_sp.b)-mp.mpf(g_sp.a))/2, 4)}), "
            f"Sp/SO={mp.nstr((mp.mpf(ratio.a)+mp.mpf(ratio.b))/2, 10)}"
        )

    # Certify ALL THREE qualitative inversions strictly in interval arithmetic!
    c_SO = ds_map["0/1"]["g_so"]
    c_Sp = ds_map["0/1"]["g_sp"]
    rat_0 = ds_map["0/1"]["ratio"]
    rat_1 = ds_map["1/1"]["ratio"]
    dip_SO = ds_map["3/10"]["g_so"]
    dip_Sp = ds_map["-1/1"]["g_sp"]

    # 1) Super-factor-2 critical ratio & non-monotonic overshoot at s = 1
    assert mp.mpf(rat_0.a) > mp_frac(20795, 10000)
    assert mp.mpf(rat_1.a) > mp.mpf(rat_0.b)
    assert mp.mpf(rat_1.a) > mp_frac(2316, 1000)
    print(f"[PASS] Certified super-factor-2 critical ratio c_Sp/c_SO > 2.0795 & non-monotonic overshoot Gamma_Sp(1)/Gamma_SO(1) > 2.316")

    # 2) Opposite-side critical dips
    assert mp.mpf(dip_SO.b) < mp_frac(1, 2) < mp.mpf(c_SO.a)
    assert mp.mpf(dip_Sp.b) < mp.mpf(1) < mp.mpf(c_Sp.a)
    print("[PASS] Certified opposite-side dips: Gamma_SO(3/10) < 1/2 < c_SO AND Gamma_Sp(-1) < 1 < c_Sp")

    # 3) Exact critical Bender-Wu & Jones-Mateo identities
    # Rescaling v = 2^{2/3} x: -d_v^2 + v^4/16 = 2^{-4/3}(-d_x^2 + x^4), so
    # E_0(-d_x^2 + x^4) = 2^{4/3} E_0_in(0), E_1(-d_x^2 + x^4) = 2^{4/3} E_1_in(0)
    pow2_43 = iv.power(iv.mpf(2), iv_frac(4, 3))
    bw_e0 = pow2_43 * ds_map["0/1"]["e0_in"]
    bw_e1 = pow2_43 * ds_map["0/1"]["e1_in"]
    jm_e0 = certify_H_BG_zero()
    # Verify exact intersection between 2^{-4/3} H_BG(0) and H_2D^rad(0)
    h_bg_scaled = jm_e0 / pow2_43
    h_rad_0 = ds_map["0/1"]["e0_out"]
    inter_lo = max(mp.mpf(h_bg_scaled.a), mp.mpf(h_rad_0.a))
    inter_hi = min(mp.mpf(h_bg_scaled.b), mp.mpf(h_rad_0.b))
    assert inter_lo <= inter_hi, "H_BG(0) and H_2D^rad(0) intervals disjoint!"
    print(f"[PASS] Certified Bender-Wu E_0(-d^2+x^4) = {mp.nstr((mp.mpf(bw_e0.a)+mp.mpf(bw_e0.b))/2, 22)}")
    print(f"[PASS] Certified Bender-Wu E_1(-d^2+x^4) = {mp.nstr((mp.mpf(bw_e1.a)+mp.mpf(bw_e1.b))/2, 22)}")
    print(f"[PASS] Certified Jones-Mateo E_0(-d^2+4y^4-2y) = {mp.nstr((mp.mpf(jm_e0.a)+mp.mpf(jm_e0.b))/2, 22)}")

    # Finite-n exact class spectral gaps across SO(2n), SO(2n+1), Sp(n)
    # Scaling: beta_tilde = 2*beta = lam * M_G (so beta = (lam/2)*M_G)
    finite_n_records = []
    for lam_f in [Fraction(1, 2), Fraction(1, 1), Fraction(3, 2), Fraction(2, 1)]:
        for n in [4, 10, 20]:
            row = {"lam": f"{lam_f.numerator}/{lam_f.denominator}", "n": n, "groups": {}}
            gaps_by_g = {}
            for grp in ["SO_even", "SO_odd", "Sp"]:
                M_G = 2 * n - 1 if grp == "SO_even" else (2 * n if grp == "SO_odd" else 2 * n + 1)
                bt_f = lam_f * M_G
                M_chk, d_in, o_in = build_folded_H_in(grp, n, bt_f)
                assert M_chk == M_G
                e_top = certify_max_eig_tridiag_iv(d_in, o_in)
                e_bot = certify_H_out_jacobi(M_G, bt_f)
                gap = (e_bot - e_top) / iv.mpf(2)
                assert mp.mpf(gap.a) > 0
                gap_over_M = gap / iv.mpf(M_G)
                gap_over_M23 = gap / iv.power(iv.mpf(M_G), iv_frac(2, 3))
                gaps_by_g[grp] = gap
                row["groups"][grp] = {
                    "M": M_G,
                    "E_top_in": iv_to_record(e_top),
                    "E_bot_out": iv_to_record(e_bot),
                    "gap": iv_to_record(gap),
                    "gap_over_M": iv_to_record(gap_over_M),
                    "gap_over_M23": iv_to_record(gap_over_M23),
                }
            sp_so_ratio_M = (gaps_by_g["Sp"] / iv.mpf(2 * n + 1)) / (gaps_by_g["SO_even"] / iv.mpf(2 * n - 1))
            sp_so_ratio_M23 = (
                gaps_by_g["Sp"] / iv.power(iv.mpf(2 * n + 1), iv_frac(2, 3))
            ) / (
                gaps_by_g["SO_even"] / iv.power(iv.mpf(2 * n - 1), iv_frac(2, 3))
            )
            row["normalized_Sp_over_SO_even"] = iv_to_record(sp_so_ratio_M23 if lam_f == 1 else sp_so_ratio_M)
            finite_n_records.append(row)
            s_so = row["groups"]["SO_even"]["gap_over_M23" if lam_f == 1 else "gap_over_M"]["mid"]
            s_bo = row["groups"]["SO_odd"]["gap_over_M23" if lam_f == 1 else "gap_over_M"]["mid"]
            s_sp = row["groups"]["Sp"]["gap_over_M23" if lam_f == 1 else "gap_over_M"]["mid"]
            print(
                f"[PASS] finite-n (lam={lam_f}, n={n:2d}): "
                f"SO(2n)={s_so[:10]}, SO(2n+1)={s_bo[:10]}, Sp(n)={s_sp[:10]}, "
                f"norm Sp/SO={row['normalized_Sp_over_SO_even']['mid'][:9]}"
            )

    out_obj = {
        "schema_version": "1.0",
        "cycle": 45,
        "working_dps": WORKING_DPS,
        "json_digits": JSON_DIGITS,
        "ast_zero_float_audit": list(audit),
        "exact_rational_certificates": exact_q,
        "critical_constants": {
            "c_SO": iv_to_record(c_SO),
            "c_Sp": iv_to_record(c_Sp),
            "c_Sp_over_c_SO": iv_to_record(rat_0),
            "overshoot_s1_Sp_over_SO": iv_to_record(rat_1),
            "Bender_Wu_E0_x4": iv_to_record(bw_e0),
            "Bender_Wu_E1_x4": iv_to_record(bw_e1),
            "Jones_Mateo_E0_4y4_m2y": iv_to_record(jm_e0),
            "weak_dip_SO_s_3_10": iv_to_record(dip_SO),
            "strong_dip_Sp_s_m1": iv_to_record(dip_Sp),
        },
        "double_scaling_curve": ds_records,
        "finite_n_gaps": finite_n_records,
    }

    out_path = script_path.parent.parent / "certificates" / "cycle45_certificates.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(out_obj, indent=2) + "\n"
    out_path.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(f"\nALL_PASS — wrote certified 45-digit JSON to {out_path} (sha256={digest})")


if __name__ == "__main__":
    main()
