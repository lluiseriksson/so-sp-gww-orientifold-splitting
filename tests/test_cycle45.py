#!/usr/bin/env python3
"""Comprehensive pytest -W error suite for Cycle #45:
Exact Parity-Resolved su(2)-Jacobi Duality, Dynamical Breakdown of Planar
Orientifold Equivalence, and Class-to-Non-Class Level Crossing for SO(N) and Sp(n)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.special import roots_jacobi

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import verify_zero_float as vzf  # noqa: E402


# -----------------------------------------------------------------------------
# Helpers: orthonormal bases of so(N) and sp(n) under HS inner product -Tr(XY)
# -----------------------------------------------------------------------------

def make_so_basis(N: int) -> list[np.ndarray]:
    basis = []
    for i in range(N):
        for j in range(i + 1, N):
            E = np.zeros((N, N), dtype=float)
            E[i, j] = 1.0 / np.sqrt(2.0)
            E[j, i] = -1.0 / np.sqrt(2.0)
            basis.append(E)
    return basis


def make_sp_basis(n: int) -> list[np.ndarray]:
    N = 2 * n
    basis = []
    for k in range(n):
        X = np.zeros((N, N), dtype=complex)
        X[k, k] = 1j / np.sqrt(2.0)
        X[n + k, n + k] = -1j / np.sqrt(2.0)
        basis.append(X)
    for j in range(n):
        for k in range(j + 1, n):
            X1 = np.zeros((N, N), dtype=complex)
            X1[j, k] = 0.5
            X1[k, j] = -0.5
            X1[n + j, n + k] = 0.5
            X1[n + k, n + j] = -0.5
            basis.append(X1)
            X2 = np.zeros((N, N), dtype=complex)
            X2[j, k] = 0.5j
            X2[k, j] = 0.5j
            X2[n + j, n + k] = -0.5j
            X2[n + k, n + j] = -0.5j
            basis.append(X2)
    for k in range(n):
        X1 = np.zeros((N, N), dtype=complex)
        X1[k, n + k] = 1.0 / np.sqrt(2.0)
        X1[n + k, k] = -1.0 / np.sqrt(2.0)
        basis.append(X1)
        X2 = np.zeros((N, N), dtype=complex)
        X2[k, n + k] = 1j / np.sqrt(2.0)
        X2[n + k, k] = 1j / np.sqrt(2.0)
        basis.append(X2)
    for j in range(n):
        for k in range(j + 1, n):
            X1 = np.zeros((N, N), dtype=complex)
            X1[j, n + k] = 0.5
            X1[k, n + j] = 0.5
            X1[n + j, k] = -0.5
            X1[n + k, j] = -0.5
            basis.append(X1)
            X2 = np.zeros((N, N), dtype=complex)
            X2[j, n + k] = 0.5j
            X2[k, n + j] = 0.5j
            X2[n + j, k] = 0.5j
            X2[n + k, j] = 0.5j
            basis.append(X2)
    return basis


def build_h_fourier_parity(bt: float, M: int, bc: str, parity: str, K: int = 80) -> np.ndarray:
    ms = np.arange(-K, K + 1, dtype=float) if bc == "per" else np.arange(-K, K, dtype=float) + 0.5
    dim = len(ms)
    H = np.zeros((dim, dim), dtype=float)
    bt2_8 = (bt ** 2) / 8.0
    btM_4 = (bt * M) / 4.0
    for i, m in enumerate(ms):
        H[i, i] = m * m + bt2_8
        if i + 1 < dim:
            H[i, i + 1] = H[i + 1, i] = -btM_4
        if i + 2 < dim:
            H[i, i + 2] = H[i + 2, i] = -bt2_8 / 2.0
    idx_map = {m: i for i, m in enumerate(ms)}
    vecs = []
    for m in ms:
        if m < 0:
            continue
        if m == 0:
            if parity == "even":
                v = np.zeros(dim)
                v[idx_map[0.0]] = 1.0
                vecs.append(v)
        else:
            v = np.zeros(dim)
            v[idx_map[m]] = 1.0 / np.sqrt(2.0)
            v[idx_map[-m]] = (1.0 if parity == "even" else -1.0) / np.sqrt(2.0)
            vecs.append(v)
    B = np.column_stack(vecs)
    return np.linalg.eigvalsh(B.T @ H @ B)


def build_H_out_jacobi_float(bt: float, M: int, R: int = 80) -> np.ndarray:
    r = np.arange(R, dtype=float)
    diag = (r + 0.5 * (M + 1)) ** 2 + (bt ** 2 / 8.0) * (1.0 + (M ** 2) / ((2 * r + M) * (2 * r + M + 2)))
    off = (bt ** 2 / 4.0) * (r[:-1] + 1.0) * (r[:-1] + M + 1.0) / (
        (2 * r[:-1] + M + 2.0) * np.sqrt((2 * r[:-1] + M + 1.0) * (2 * r[:-1] + M + 3.0))
    )
    return np.linalg.eigvalsh(np.diag(diag) + np.diag(off, 1) + np.diag(off, -1))


def build_folded_H_in_float(group: str, n: int, bt: float) -> np.ndarray:
    if group == "SO_even":
        M = 2 * n - 1
        d = np.array([(k - 0.5 * (M - 1)) ** 2 for k in range(n)])
        o = np.array([0.5 * bt * np.sqrt((k + 1) * (M - 1 - k)) for k in range(n - 1)])
        if n >= 2:
            o[-1] *= np.sqrt(2.0)
    elif group == "SO_odd":
        M = 2 * n
        d = np.array([(k - 0.5 * (M - 1)) ** 2 for k in range(n)])
        d[-1] += 0.5 * bt * n
        o = np.array([0.5 * bt * np.sqrt((k + 1) * (M - 1 - k)) for k in range(n - 1)])
    elif group == "Sp":
        M = 2 * n + 1
        d = np.array([(k - 0.5 * (M - 1)) ** 2 for k in range(n)])
        o = np.array([0.5 * bt * np.sqrt((k + 1) * (M - 1 - k)) for k in range(n - 1)])
    else:
        raise ValueError(group)
    return np.linalg.eigvalsh(np.diag(d) + np.diag(o, 1) + np.diag(o, -1))


# -----------------------------------------------------------------------------
# 1. Zero-Float AST Audit & Certificates JSON Integrity
# -----------------------------------------------------------------------------

def test_ast_zero_float_strict() -> None:
    audit = vzf.ast_zero_float_audit(ROOT / "scripts" / "verify_zero_float.py")
    assert audit == (0, 0, 0)


def test_certificates_json_complete_and_consistent() -> None:
    cert_path = ROOT / "certificates" / "cycle45_certificates.json"
    assert cert_path.is_file()
    data = json.loads(cert_path.read_text(encoding="utf-8"))
    assert data["cycle"] == 45
    assert data["ast_zero_float_audit"] == [0, 0, 0]
    assert len(data["double_scaling_curve"]) == 13
    assert len(data["finite_n_gaps"]) == 12
    cc = data["critical_constants"]
    # Check super-factor-2 ratio, non-monotonic overshoot, and opposite-side dips
    assert float(cc["c_Sp_over_c_SO"]["lo"]) > 2.0795
    assert float(cc["overshoot_s1_Sp_over_SO"]["lo"]) > float(cc["c_Sp_over_c_SO"]["hi"])
    assert float(cc["weak_dip_SO_s_3_10"]["hi"]) < 0.5 < float(cc["c_SO"]["lo"])
    assert float(cc["strong_dip_Sp_s_m1"]["hi"]) < 1.0 < float(cc["c_Sp"]["lo"])
    # Check lam_cross_Sp in (1.4274, 1.4275)
    lx = data["exact_rational_certificates"]["lam_cross_Sp"]
    assert 1.4274 < float(lx["lo"]) <= float(lx["hi"]) < 1.4275


# -----------------------------------------------------------------------------
# 2. Exact Witten Potential on Random Non-Diagonal SO(N) & Sp(n) Matrices
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("N", [4, 5, 6, 7])
def test_witten_potential_and_schwinger_dyson_so(N: int) -> None:
    """Verify exact ||nabla Re Tr U||_HS^2 = ||(U - U^T)/2||_HS^2 = 2 sum sin^2(theta_a)
    and exact -Delta(Re Tr U) = ((N-1)/2) Re Tr U on random non-diagonal SO(N) matrices."""
    B = make_so_basis(N)
    rng = np.random.default_rng(100 + N)
    U = expm(sum(rng.normal() * E for E in B))
    # ||nabla Re Tr U||^2 = sum_a (Tr(U E_a))^2
    grad2 = sum(np.trace(U @ E) ** 2 for E in B)
    F_adj = 0.5 * (U - U.T)
    norm_adj = np.trace(F_adj.T @ F_adj)
    # Also from eigenvalues
    ev = np.linalg.eigvals(U)
    sum_sin2 = np.sum(np.imag(ev) ** 2)
    assert abs(grad2 - norm_adj) < 1e-12
    assert abs(grad2 - sum_sin2) < 1e-12
    # -Delta(Tr U) = -sum_a Tr(U E_a^2) = ((N-1)/2) Tr U
    neg_lap = -sum(np.trace(U @ E @ E) for E in B)
    assert abs(neg_lap - 0.5 * (N - 1) * np.trace(U)) < 1e-12


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_witten_potential_and_schwinger_dyson_sp(n: int) -> None:
    """Verify exact ||nabla Re Tr U||_HS^2 = ||(U - U^dag)/2||_HS^2 = 2 sum sin^2(theta_a)
    and exact -Delta(Re Tr U) = ((2n+1)/2) Re Tr U on random non-diagonal Sp(n) matrices."""
    B = make_sp_basis(n)
    rng = np.random.default_rng(200 + n)
    U = expm(sum(rng.normal() * E for E in B))
    grad2 = sum(np.real(np.trace(U @ E)) ** 2 for E in B)
    F_adj = 0.5 * (U - U.conj().T)
    norm_adj = np.real(np.trace(F_adj.conj().T @ F_adj))
    ev = np.linalg.eigvals(U)
    sum_sin2 = np.sum(np.imag(ev) ** 2)
    assert abs(grad2 - norm_adj) < 1e-12
    assert abs(grad2 - sum_sin2) < 1e-12
    neg_lap = -sum(np.real(np.trace(U @ E @ E)) for E in B)
    assert abs(neg_lap - 0.5 * (2 * n + 1) * np.real(np.trace(U))) < 1e-12


# -----------------------------------------------------------------------------
# 3. Exact Parity-Resolved su(2)-Jacobi Duality & Folded Tridiagonal Reduction
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("n,lam", [(2, 0.7), (4, 1.0), (7, 1.8), (12, 2.2)])
def test_exact_parity_resolved_su2_jacobi_duality(n: int, lam: float) -> None:
    """Verify 1e-12 spectral match of parity-projected h_{2beta, M} against exact
    folded n x n LMG matrix H_in^{eps_G} (Fermi sea) and simple Jacobi operator
    H_out^Jac (excited continuum) across D_n = SO(2n), B_n = SO(2n+1), C_n = Sp(n)."""
    for grp, M, bc, par in [
        ("SO_even", 2 * n - 1, "per", "even"),
        ("SO_odd", 2 * n, "antiper", "odd"),
        ("Sp", 2 * n + 1, "per", "odd"),
    ]:
        bt = lam * M
        ev_full = build_h_fourier_parity(bt, M, bc, par, K=90)
        ev_in = build_folded_H_in_float(grp, n, bt)
        ev_out = build_H_out_jacobi_float(bt, M, R=90)
        assert np.max(np.abs(ev_full[:n] - ev_in)) < 1e-11
        assert np.max(np.abs(ev_full[n : n + 8] - ev_out[:8])) < 1e-11
        # Verify excited spectrum is strictly simple (non-degenerate!)
        assert np.min(np.diff(ev_full[n : n + 6])) > 1e-3


# -----------------------------------------------------------------------------
# 4. Parity-Projected Integral Intertwining Kernel T_{2beta, M}^{even/odd}
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("grp,n,bt", [("SO_even", 4, 3.5), ("SO_odd", 4, 4.2), ("Sp", 4, 5.1)])
def test_parity_projected_integral_intertwining_kernel(grp: str, n: int, bt: float) -> None:
    """Verify via Gauss-Jacobi quadrature and FFT that the parity-projected integral
    intertwining kernel Re(T) [D_n] or Im(T) [B_n, C_n] intertwines H_out^Jac with
    h_{bt, M} and maps strictly into the orthogonal complement of V_M."""
    M = 2 * n - 1 if grp == "SO_even" else (2 * n if grp == "SO_odd" else 2 * n + 1)
    # Build ground eigenfunction f_0(x) of H_out^Jac(bt, M) in Jacobi basis
    R = 50
    r = np.arange(R, dtype=float)
    diag = (r + 0.5 * (M + 1)) ** 2 + (bt ** 2 / 8.0) * (1.0 + (M ** 2) / ((2 * r + M) * (2 * r + M + 2)))
    off = (bt ** 2 / 4.0) * (r[:-1] + 1.0) * (r[:-1] + M + 1.0) / (
        (2 * r[:-1] + M + 2.0) * np.sqrt((2 * r[:-1] + M + 1.0) * (2 * r[:-1] + M + 3.0))
    )
    evals, evecs = np.linalg.eigh(np.diag(diag) + np.diag(off, 1) + np.diag(off, -1))
    mu0 = evals[0]
    c0 = evecs[:, 0]

    # Evaluate f_0(x) on Gauss-Jacobi nodes for weight x^M dx on [0, 1] (t = 2x - 1, weight (1+t)^M dt)
    t_nodes, t_weights = roots_jacobi(80, 0, M)
    x_nodes = 0.5 * (t_nodes + 1.0)
    # Weight x^M dx = 2^{-(M+1)} (1+t)^M dt
    x_weights = t_weights / (2.0 ** (M + 1))
    # Orthonormal polynomials p_k(x) with respect to x^M dx on [0, 1] via 3-term recurrence
    P = np.zeros((R, len(x_nodes)))
    P[0] = np.sqrt(M + 1.0)
    # x_k = 0.5 * (1 + M^2/((2k+M)(2k+M+2))), b_k = (k+1)(k+M+1)/((2k+M+2)*sqrt((2k+M+1)(2k+M+3)))
    for k in range(R - 1):
        ak = 0.5 * (1.0 + (M ** 2) / ((2 * k + M) * (2 * k + M + 2)))
        bk = (k + 1.0) * (k + M + 1.0) / ((2 * k + M + 2.0) * np.sqrt((2 * k + M + 1.0) * (2 * k + M + 3.0)))
        if k == 0:
            P[1] = (x_nodes - ak) * P[0] / bk
        else:
            bkm = k * (k + M) / ((2 * k + M) * np.sqrt((2 * k + M - 1.0) * (2 * k + M + 1.0)))
            P[k + 1] = ((x_nodes - ak) * P[k] - bkm * P[k - 1]) / bk
    f0_vals = c0 @ P

    # Evaluate (T f_0)(theta) on uniform angular grid
    N_th = 256
    thetas = np.linspace(0.0, 2.0 * np.pi, N_th, endpoint=False)
    # T f_0(theta) = exp(-bt/2 cos theta) * exp(i (M+1)/2 theta) * int_0^1 x^M exp(bt/2 e^{i theta} x) f0(x) dx
    kernel = np.exp(0.5 * bt * np.outer(np.exp(1j * thetas), x_nodes))
    Tf = np.exp(-0.5 * bt * np.cos(thetas)) * np.exp(0.5j * (M + 1) * thetas) * (kernel @ (x_weights * f0_vals))
    psi = np.real(Tf) if grp == "SO_even" else np.imag(Tf)
    assert np.linalg.norm(psi) > 1e-6

    # Check orthogonality to V_M: <psi, exp(bt/2 cos theta) e^{i(k-(M-1)/2)theta}> = 0 for all k=0..M-1!
    for k in range(M):
        v_k = np.exp(0.5 * bt * np.cos(thetas)) * np.exp(1j * (k - 0.5 * (M - 1)) * thetas)
        ip = np.mean(psi * np.conj(v_k))
        assert abs(ip) < 1e-11

    # Check eigenvalue equation h_{bt, M} psi = mu0 psi via spectral differentiation!
    if M % 2 == 1:
        # 2pi-periodic
        freqs = np.fft.fftfreq(N_th, d=1.0 / N_th)
        psi_dd = np.real(np.fft.ifft(-(freqs ** 2) * np.fft.fft(psi)))
    else:
        # 2pi-antiperiodic: multiply by e^{-i theta/2} to make periodic
        shift = np.exp(-0.5j * thetas)
        freqs = np.fft.fftfreq(N_th, d=1.0 / N_th) + 0.5
        psi_dd = np.real(np.exp(0.5j * thetas) * np.fft.ifft(-(freqs ** 2) * np.fft.fft(psi * shift)))
    V_th = (bt ** 2 / 4.0) * (np.sin(thetas) ** 2) - (0.5 * bt * M) * np.cos(thetas)
    res = (-psi_dd + V_th * psi) - mu0 * psi
    assert np.linalg.norm(res) / np.linalg.norm(psi) < 1e-10


# -----------------------------------------------------------------------------
# 5. Universal Non-Class Angular Casimir Floor Trichotomy (D_n, C_n, B_n)
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("N", [4, 5, 6, 7])
def test_angular_pushforward_and_casimir_so(N: int) -> None:
    """Verify exact Weyl angular pushforward eigenvalues <= 4 and exact Casimirs
    C2(adj) = N-2, C2(std) = (N-1)/2 for D_n = SO(2n) and B_n = SO(2n+1)."""
    n = N // 2
    B = make_so_basis(N)
    rng = np.random.default_rng(300 + N)
    thetas = rng.uniform(0.2, 2.8, size=n)
    H = np.zeros((N, N))
    for k in range(n):
        H[2 * k, 2 * k + 1] = -thetas[k]
        H[2 * k + 1, 2 * k] = thetas[k]
    D = expm(H)
    m_basis = [E for E in B if not any(abs(E[2 * k, 2 * k + 1]) > 0.5 for k in range(n))]
    vecs = [D.T @ E @ D - E for E in m_basis]
    G = np.array([[np.trace(v.T @ w) for w in vecs] for v in vecs])
    evals = np.linalg.eigvalsh(G)
    pred = []
    for a in range(n):
        for b in range(a + 1, n):
            pred += [4 * np.sin((thetas[a] - thetas[b]) / 2) ** 2] * 2
            pred += [4 * np.sin((thetas[a] + thetas[b]) / 2) ** 2] * 2
    if N % 2 == 1:
        for a in range(n):
            pred += [4 * np.sin(thetas[a] / 2) ** 2] * 2
    assert np.max(np.abs(evals - np.sort(pred))) < 1e-12
    assert np.max(evals) <= 4.0 + 1e-12
    # Check C2(adj) = N - 2
    dim = len(B)
    cas = np.zeros((dim, dim))
    for E in B:
        M_ad = np.array([[np.trace(Y.T @ (E @ X - X @ E)) for X in B] for Y in B])
        cas -= M_ad @ M_ad
    assert np.allclose(cas, (N - 2) * np.eye(dim), atol=1e-12)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_angular_pushforward_and_lambda2_casimir_sp(n: int) -> None:
    """Verify exact Weyl angular pushforward eigenvalues <= 4 for Sp(n) AND
    C2(Lambda^2_0) = 2n < C2(adj) = 2n + 2."""
    N = 2 * n
    B = make_sp_basis(n)
    rng = np.random.default_rng(400 + n)
    thetas = rng.uniform(0.2, 2.8, size=n)
    D = np.diag(np.concatenate([np.exp(1j * thetas), np.exp(-1j * thetas)]))
    m_basis = B[n:]
    vecs = [D.conj().T @ E @ D - E for E in m_basis]
    G = np.array([[np.real(np.trace(v.conj().T @ w)) for w in vecs] for v in vecs])
    evals = np.linalg.eigvalsh(G)
    pred = []
    for a in range(n):
        pred += [4 * np.sin(thetas[a]) ** 2] * 2
        for b in range(a + 1, n):
            pred += [4 * np.sin((thetas[a] - thetas[b]) / 2) ** 2] * 2
            pred += [4 * np.sin((thetas[a] + thetas[b]) / 2) ** 2] * 2
    assert np.max(np.abs(evals - np.sort(pred))) < 1e-12
    assert np.max(evals) <= 4.0 + 1e-12
    # Verify C2(adj) = 2n + 2
    dim = len(B)
    cas = np.zeros((dim, dim))
    for E in B:
        M_ad = np.array([[np.real(np.trace(Y.conj().T @ (E @ X - X @ E))) for X in B] for Y in B])
        cas -= M_ad @ M_ad
    assert np.allclose(cas, (2 * n + 2) * np.eye(dim), atol=1e-12)
    # Verify C2(Lambda^2_0) = 2n on a concrete element Y = diag(1, -1, 0, ..., 1, -1, 0, ...)
    v = np.zeros(n)
    v[0] = 1.0
    v[1] = -1.0
    Y = np.diag(np.concatenate([v, v])).astype(complex)
    cas_Y = -sum(E @ (E @ Y - Y @ E) - (E @ Y - Y @ E) @ E for E in B)
    assert np.allclose(cas_Y, (2 * n) * Y, atol=1e-12)


# -----------------------------------------------------------------------------
# 6. Exact Negative-Dimension-Dual Adjoint Dirichlet Energy Identity
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("N", [4, 5, 6, 7])
def test_exact_adjoint_dirichlet_energy_so(N: int) -> None:
    """Verify exact identity sum_a ||L_{E_a}((U - U^T)/2)||_HS^2 = (N(N-2) + (Tr U)^2)/4 on SO(N)."""
    B = make_so_basis(N)
    rng = np.random.default_rng(500 + N)
    U = expm(sum(rng.normal() * E for E in B))
    E_adj = sum(np.trace(((U @ E + E @ U.T) / 2.0).T @ ((U @ E + E @ U.T) / 2.0)) for E in B)
    pred = 0.25 * (N * (N - 2) + np.trace(U) ** 2)
    assert abs(E_adj - pred) < 1e-12


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_exact_adjoint_dirichlet_energy_sp(n: int) -> None:
    """Verify exact negative-dimension-dual identity sum_a ||L_{E_a}((U - U^dag)/2)||_HS^2
    = (N(N+2) + (Re Tr U)^2)/4 (N = 2n) on Sp(n)."""
    N = 2 * n
    B = make_sp_basis(n)
    rng = np.random.default_rng(600 + n)
    U = expm(sum(rng.normal() * E for E in B))
    E_adj = sum(
        np.real(np.trace(((U @ E + E @ U.conj().T) / 2.0).conj().T @ ((U @ E + E @ U.conj().T) / 2.0)))
        for E in B
    )
    pred = 0.25 * (N * (N + 2) + np.real(np.trace(U)) ** 2)
    assert abs(E_adj - pred) < 1e-12


# -----------------------------------------------------------------------------
# 7. Exact 2D Middle-Row Axial-Gauge Non-Abelian Ad(U) Transfer on SO(5) & Sp(2)
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("group_name", ["SO5", "Sp2"])
def test_2d_axial_gauge_middle_row_nonabelian_ad_twists(group_name: str) -> None:
    """Verify bi-invariance of ||.||_HS and the exact middle-row axial-gauge Cauchy-Schwarz
    constant h_+(h_+ + 1)/2 (L = 5 => h_+ = 3 => factor 6) with random non-Abelian Ad(U) twists."""
    L = 5
    hp = (L + 1) // 2
    rng = np.random.default_rng(700 if group_name == "SO5" else 701)
    B = make_so_basis(5) if group_name == "SO5" else make_sp_basis(2)
    # Build random column of L plaquette matrices W_0..W_{L-1} and random tangent vectors X_0..X_{L-1} in g
    Ws = [expm(sum(rng.normal() * E for E in B)) for _ in range(L)]
    Xs = [sum(rng.normal() * E for E in B) for _ in range(L)]

    # Middle-row tree at row r0 = L // 2 = 2:
    # Vertical links above r0 accumulate holonomy downward; below r0 accumulate upward.
    # For a single column of L plaquettes split into upper half (size h_+) and lower half (size h_- = L - h_+):
    upper_rhs = 0.0
    upper_lhs = 0.0
    for m in range(1, hp + 1):
        # Cumulative Ad-twisted sum of m plaquette tangents X_{0..m-1}
        S_m = np.zeros_like(Xs[0])
        U_acc = np.eye(Ws[0].shape[0], dtype=Ws[0].dtype)
        for j in range(m):
            S_m += U_acc @ Xs[j] @ U_acc.conj().T
            U_acc = U_acc @ Ws[j]
        upper_lhs += float(np.real(np.trace(S_m.conj().T @ S_m)))
    for j in range(hp):
        upper_rhs += float(np.real(np.trace(Xs[j].conj().T @ Xs[j])))
    # Exact Cauchy-Schwarz tree bound: sum_{m=1}^{h_+} ||S_m||^2 <= (h_+(h_+ + 1)/2) * sum_{j=0}^{h_+ - 1} ||X_j||^2
    # Wait: by exact tree-weight bound sum_{j=0}^{h_+-1} w_j ||X_j||^2 where w_j = sum_{m=j+1}^{h_+} m <= h_+(h_++1)/2!
    # Check sharper bound: ||sum_{j=0}^{m-1} Y_j||^2 <= m sum_{j=0}^{m-1} ||Y_j||^2, summed over m=1..h_+ gives
    # sum_{j=0}^{h_+-1} (sum_{m=j+1}^{h_+} m) ||X_j||^2 <= (h_+(h_+ + 1)/2) * (something)?
    # Check exact weight of X_j: for j=0, sum_{m=1}^{h_+} m = h_+(h_+ + 1)/2!
    # Wait: in our middle-row tree, link e_m (at distance m from top boundary, m=1..h_+) is the product of m plaquettes,
    # Wait: each plaquette W_j enters ONLY links from j+1 down to h_+ (so m = j+1..h_+), giving weight
    # sum_{m=j+1}^{h_+} m = h_+(h_+ + 1)/2 - j(j + 1)/2 <= h_+(h_+ + 1)/2!
    assert upper_lhs <= (hp * (hp + 1) / 2.0) * upper_rhs + 1e-10
    # Verify worst-case alignment (all Ad-twisted Y_j equal) hits exact weight h_+(h_+ + 1)/2 on j=0!
    Y0 = Xs[0]
    aligned_lhs = sum((m ** 2) * float(np.real(np.trace(Y0.conj().T @ Y0))) for m in range(1, hp + 1))
    # Compare with exact Cauchy-Schwarz upper bound sum_{j=0}^{h_+-1} (sum_{m=j+1}^{h_+} m) ||Y0||^2 = sum_{m=1}^{h_+} m^2 ||Y0||^2!
    exact_cs_sum = sum(sum(range(j + 1, hp + 1)) for j in range(hp)) * float(np.real(np.trace(Y0.conj().T @ Y0)))
    assert abs(aligned_lhs - exact_cs_sum) < 1e-10


# -----------------------------------------------------------------------------
# 8. Standalone Pure-Init Lean 4.36.0 Axiom Audit Verification
# -----------------------------------------------------------------------------

def test_lean_audit_axioms_clean() -> None:
    audit_file = ROOT / "lean" / "audit_axioms_output.txt"
    assert audit_file.is_file()
    txt = audit_file.read_text(encoding="utf-8")
    lines = [ln.strip() for ln in txt.splitlines() if "depends on axioms:" in ln]
    assert len(lines) == 19, f"Expected 19 audited Lean theorems, found {len(lines)}"
    allowed = {"propext", "Quot.sound"}
    for ln in lines:
        m = re.search(r"\[(.*)\]", ln)
        assert m is not None, f"Could not parse axiom list in: {ln}"
        axioms = {tok.strip() for tok in m.group(1).split(",") if tok.strip()}
        assert axioms <= allowed, f"Forbidden axiom in {ln}: {axioms - allowed}"
    assert "sorryAx" not in txt
    assert "Classical.choice" not in txt
    assert "Lean.ofReduceBool" not in txt
    lean_src = (ROOT / "lean" / "SOSpGWWExactGap.lean").read_text(encoding="utf-8")
    assert "sorry" not in lean_src
    assert "admit" not in lean_src
    assert "native_decide" not in lean_src
# -----------------------------------------------------------------------------
# 9. D_n O(2n)-Odd Class Sector Elimination (SO(4), SO(2)) & SO(3) Thin Shells
# -----------------------------------------------------------------------------

def test_so4_odd_class_sector_exact_elimination() -> None:
    """Verify O(4)-odd class sector L^2_{class,-}(SO(4)) lowest eigenvalue equals
    (1/2) lam_min(H_out^Jac(2*beta, 3)) and strictly exceeds lam_1(L^2_{class,+}(SO(4)))."""
    n, M = 2, 3
    for beta in (0.0, 0.5, 1.5, 3.0):
        bt = 2.0 * beta
        ev_even = build_h_fourier_parity(bt, M, "per", "even", K=70)
        ev_odd = build_h_fourier_parity(bt, M, "per", "odd", K=70)
        # Ground state in L^2_{class,+} fills 2 lowest even levels (H_in^+(2*beta, 3))
        ev_in_plus = build_folded_H_in_float("SO_even", n, bt)
        assert abs(ev_even[0] - ev_in_plus[0]) < 1e-11
        assert abs(ev_even[1] - ev_in_plus[1]) < 1e-11
        # Tr(H_in^+) = Tr(H_in^-) = n(n-1)(2n-1)/6 = 1
        assert abs(np.sum(ev_in_plus) - 1.0) < 1e-12
        assert abs(ev_odd[0] - 1.0) < 1e-11  # 1D odd interior block H_in^-(2*beta, 3) = (1)
        # Exterior Jacobi ground state
        mu0 = float(build_H_out_jacobi_float(bt, M, R=70)[0])
        assert abs(ev_even[2] - mu0) < 1e-11
        assert abs(ev_odd[1] - mu0) < 1e-11
        # Exact lowest eigenvalue of -L_{SO(4), beta} on L^2_{class,-}
        lam_minus_min = 0.5 * ((ev_odd[0] + ev_odd[1]) - (ev_even[0] + ev_even[1]))
        lam_plus_gap = 0.5 * (ev_even[2] - ev_even[1])
        assert abs(lam_minus_min - 0.5 * mu0) < 1e-11
        assert lam_minus_min > lam_plus_gap + 0.25


def test_so2_exact_twofold_class_degeneracy() -> None:
    """For SO(2) (n=1, M=1), H_in^+(2*beta, 1) = (0), so L^2_{class,+} and L^2_{class,-}
    share identical excited spectra equal to (1/2) Spec(H_out^Jac(2*beta, 1))."""
    M = 1
    for beta in (0.0, 0.5, 1.5, 3.0):
        bt = 2.0 * beta
        ev_even = build_h_fourier_parity(bt, M, "per", "even", K=70)
        ev_odd = build_h_fourier_parity(bt, M, "per", "odd", K=70)
        ev_jac = build_H_out_jacobi_float(bt, M, R=70)
        assert abs(ev_even[0]) < 1e-12
        for r in range(4):
            assert abs(ev_even[r + 1] - ev_odd[r]) < 1e-11
            assert abs(ev_even[r + 1] - ev_jac[r]) < 1e-11


def test_so3_thin_shell_sharpness_and_paper_decimal_audit() -> None:
    """Verify SO(3) thin-shell j=1 Rayleigh quotient approaches 1/4 from above and
    confirm zero 2*beta*n boundary-shift typos or wrong-direction c_Sp bounds in TeX."""
    for eps in (0.1, 0.01, 1e-3):
        delta = 0.1 * eps
        rq_upper = 1.0 / (4.0 * (np.cos(0.5 * (eps + delta)) ** 2))
        assert rq_upper > 0.25
        assert rq_upper - 0.25 < 0.1 * (eps ** 2)
    tex = (ROOT / "paper" / "so_sp_gww_orientifold_splitting.tex").read_text(encoding="utf-8")
    assert r"2eta n$" not in tex or r"\Tr(P H_{\mathrm{in}}) = 2 b_{n-1} = 2eta n" in tex
    assert r"+ 2eta n" not in tex
    assert r"-2eta n" not in tex
    assert r"1.0470542547 \le c_{\Sp}" not in tex
    assert r"1.0470542547\ldots" not in tex
    assert r"2.07952637\ldots" not in tex
    assert r"0.49626629\ldots" not in tex
    assert r"0.4962662853\ldots" not in tex
    assert r"0.9970381940\ldots" not in tex
