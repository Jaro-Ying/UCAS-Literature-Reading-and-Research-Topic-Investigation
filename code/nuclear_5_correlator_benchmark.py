

import argparse
import csv
import itertools
import math
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import LinAlgWarning, lu_factor
from scipy.sparse import coo_matrix


def quark_numbers(A, Z):
    N = A - Z
    n_u = A + Z
    n_d = 2 * A - Z
    return N, n_u, n_d


def _permutation_sign_tuple(perm):
    inversions = 0
    n = len(perm)
    for i in range(n):
        for j in range(i + 1, n):
            if perm[i] > perm[j]:
                inversions += 1
    return -1 if inversions % 2 else 1


LEVI_CIVITA_3 = tuple((p, _permutation_sign_tuple(p)) for p in itertools.permutations(range(3)))


def build_gamma_basis(basis="dirac"):
    I2 = np.eye(2, dtype=complex)
    Z2 = np.zeros((2, 2), dtype=complex)
    I4 = np.eye(4, dtype=complex)
    sigma1 = np.array([[0, 1], [1, 0]], dtype=complex)
    sigma2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sigma3 = np.array([[1, 0], [0, -1]], dtype=complex)
    pauli = (sigma1, sigma2, sigma3)

    if basis == "dirac":
        gamma0 = np.block([[I2, Z2], [Z2, -I2]])
        gammas = [gamma0] + [np.block([[Z2, s], [-s, Z2]]) for s in pauli]
        gamma5 = 1j * (gammas[0] @ gammas[1] @ gammas[2] @ gammas[3])
        C_mat = 1j * (gammas[2] @ gammas[0])
    elif basis == "chiral":
        gamma4 = np.block([[Z2, I2], [I2, Z2]])
        gammas_spatial = [np.block([[Z2, -1j * s], [1j * s, Z2]]) for s in pauli]
        gammas = [gamma4] + gammas_spatial
        gamma5 = gammas[1] @ gammas[2] @ gammas[3] @ gammas[0]
        C_mat = gammas[0] @ gammas[2]
    else:
        raise ValueError(f"未知 gamma 表象: {basis}")

    def sigma_mn(mu, nu):
        return 0.5j * (gammas[mu] @ gammas[nu] - gammas[nu] @ gammas[mu])

    return {"I4": I4, "gammas": gammas, "gamma0": gammas[0],
            "gamma5": gamma5, "C": C_mat, "sigma": sigma_mn}


_DEFAULT_DIRAC = build_gamma_basis("dirac")
I4 = _DEFAULT_DIRAC["I4"]
GAMMAS = _DEFAULT_DIRAC["gammas"]
GAMMA0 = _DEFAULT_DIRAC["gamma0"]
GAMMA5 = _DEFAULT_DIRAC["gamma5"]
C_MATRIX = _DEFAULT_DIRAC["C"]
sigma_mn = _DEFAULT_DIRAC["sigma"]


RAW_BILINEAR_TABLE = [
    {"name": "S", "expr": "psi_bar * psi", "matrix": I4,
     "C": +1, "P": +1, "T": +1, "CPT": +1, "spin": 0},
    {"name": "P", "expr": "psi_bar * i*gamma5 * psi", "matrix": 1j * GAMMA5,
     "C": +1, "P": -1, "T": -1, "CPT": +1, "spin": 0},
    {"name": "V0", "expr": "psi_bar * gamma^0 * psi", "matrix": GAMMAS[0],
     "C": -1, "P": +1, "T": +1, "CPT": -1, "spin": 0},
    {"name": "Vi", "expr": "psi_bar * gamma^i * psi", "matrix": GAMMAS[3],
     "C": -1, "P": -1, "T": -1, "CPT": -1, "spin": 1},
    {"name": "A0", "expr": "psi_bar * g0*g5 * psi", "matrix": GAMMAS[0] @ GAMMA5,
     "C": +1, "P": -1, "T": +1, "CPT": -1, "spin": 0},
    {"name": "Ai", "expr": "psi_bar * gi*g5 * psi", "matrix": GAMMAS[3] @ GAMMA5,
     "C": +1, "P": +1, "T": -1, "CPT": -1, "spin": 1},
    {"name": "T0i", "expr": "psi_bar * sigma^0i * psi", "matrix": sigma_mn(0, 3),
     "C": -1, "P": -1, "T": +1, "CPT": +1, "spin": 1},
    {"name": "Tij", "expr": "psi_bar * sigma^ij * psi", "matrix": sigma_mn(1, 2),
     "C": -1, "P": +1, "T": -1, "CPT": +1, "spin": 1},
]


def build_analyzed_bilinear_table():
    table = {}
    for row in RAW_BILINEAR_TABLE:
        Gamma = row["matrix"]
        p_check = GAMMA0 @ Gamma @ GAMMA0
        verified_meson_P = +1 if np.allclose(p_check, Gamma) else -1
        if verified_meson_P != row["P"]:
            raise AssertionError(f"{row['name']} 宇称与导入表格不一致")

        dq_mat = C_MATRIX @ Gamma
        dq_p_check = GAMMA0.T @ dq_mat @ GAMMA0
        diquark_P = +1 if np.allclose(dq_p_check, dq_mat) else -1

        if np.allclose(dq_mat.T, dq_mat):
            spin_sym, req_isospin = +1, 1
        elif np.allclose(dq_mat.T, -dq_mat):
            spin_sym, req_isospin = -1, 0
        else:
            raise RuntimeError(f"{row['name']} 既非对称也非反对称")

        upper_nonzero = not np.allclose(dq_mat[:2, :2], 0.0)
        entry = dict(row)
        entry.update({
            "diquark_matrix": dq_mat,
            "diquark_P": diquark_P,
            "spin_symmetry": spin_sym,
            "required_isospin": req_isospin,
            "upper_2x2_nonzero": upper_nonzero,
        })
        table[row["name"]] = entry
    return table


DIRAC_BILINEAR_TABLE = build_analyzed_bilinear_table()


def select_diquark_bilinear(target_parity=+1, diquark_isospin=0, diquark_spin=0, bilinear_name="auto"):
    if bilinear_name != "auto":
        if bilinear_name not in DIRAC_BILINEAR_TABLE:
            raise ValueError(f"未知双线性算符 {bilinear_name}")
        return DIRAC_BILINEAR_TABLE[bilinear_name]

    priority = ["P", "S", "Vi", "Tij", "A0", "Ai", "V0", "T0i"]
    candidates = [
        DIRAC_BILINEAR_TABLE[name]
        for name in priority
        if (DIRAC_BILINEAR_TABLE[name]["diquark_P"] == target_parity
            and DIRAC_BILINEAR_TABLE[name]["required_isospin"] == diquark_isospin
            and DIRAC_BILINEAR_TABLE[name]["spin"] == diquark_spin)
    ]
    if not candidates:
        raise ValueError("表格中无满足条件的双线性算符")
    return candidates[0]


def print_dirac_table_summary():
    print("\nImported Dirac Bilinear Table & Derived Diquark Properties")
    print("=" * 98)
    print(f"{'Name':4s} | {'Bilinear':24s} | {'Meson(C,P,T)':12s} | "
          f"{'Diquark P':9s} | {'(C*G)^T':8s} | {'Req I':5s} | {'2-spinor?':9s}")
    print("-" * 98)
    for name, e in DIRAC_BILINEAR_TABLE.items():
        cpt = f"({e['C']:+d},{e['P']:+d},{e['T']:+d})"
        sym_str = "Sym(+1)" if e["spin_symmetry"] == 1 else "Anti(-1)"
        u2_str = "Yes" if e["upper_2x2_nonzero"] else "No (need 4)"
        print(f"{name:4s} | {e['expr']:24s} | {cpt:12s} | "
              f"{e['diquark_P']:+9d} | {sym_str:8s} | I={e['required_isospin']:<3d} | {u2_str:9s}")
    print("=" * 98)


def make_random_propagators(dimension, rng):
    scale = np.sqrt(2.0 * dimension)
    Su = (rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))) / scale
    Sd = (rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))) / scale
    return {"u": Su, "d": Sd}


def make_random_operator_terms(n_u, n_d, dimension, n_terms, rng):
    if dimension < max(n_u, n_d):
        raise ValueError("传播子矩阵维度不足以容纳所需的夸克数")
    terms = []
    norm = np.sqrt(2.0 * n_terms)
    for _ in range(n_terms):
        u_indices = tuple(int(x) for x in rng.choice(dimension, size=n_u, replace=False))
        d_indices = tuple(int(x) for x in rng.choice(dimension, size=n_d, replace=False))
        coefficient = (rng.normal() + 1j * rng.normal()) / norm
        terms.append({"u": u_indices, "d": d_indices, "coefficient": complex(coefficient)})
    return terms


def qcd_flat_index(site, spin, color, n_spins):
    return (site * n_spins + spin) * 3 + color


def canonicalize_grassmann_quarks(quarks):
    keys = [(0 if flv == "u" else 1, idx) for flv, idx in quarks]
    n = len(keys)
    inversions = 0
    for i in range(n):
        for j in range(i + 1, n):
            if keys[i] == keys[j]:
                return None
            if keys[i] > keys[j]:
                inversions += 1

    sign = -1 if (inversions % 2) else 1
    u_sorted = tuple(sorted(idx for flv, idx in quarks if flv == "u"))
    d_sorted = tuple(sorted(idx for flv, idx in quarks if flv == "d"))
    return u_sorted, d_sorted, sign


def make_nucleon_monomials(kind, spin_gamma, site, n_spins, diquark_matrix):
    if kind == "p":
        f1, f2, f3 = "u", "d", "u"
    elif kind == "n":
        f1, f2, f3 = "d", "u", "d"
    elif kind == "delta":
        f1, f2, f3 = "u", "u", "u"
    else:
        raise ValueError(f"未知重子类型: {kind}")

    dq_entries = [
        (alpha, beta, complex(diquark_matrix[alpha, beta]))
        for alpha in range(n_spins)
        for beta in range(n_spins)
        if abs(diquark_matrix[alpha, beta]) > 1e-12
    ]

    monomials = []
    for (a, b, c), eps_sign in LEVI_CIVITA_3:
        for alpha, beta, dq_val in dq_entries:
            idx1 = qcd_flat_index(site, alpha, a, n_spins)
            idx2 = qcd_flat_index(site, beta, b, n_spins)
            idx3 = qcd_flat_index(site, spin_gamma, c, n_spins)
            monomials.append((complex(eps_sign * dq_val),
                              ((f1, idx1), (f2, idx2), (f3, idx3))))
    return monomials


def build_qcd_nuclear_spec(A, Z, n_sites):
    N = A - Z
    if A == 1 and Z == 1:
        w = 1.0 / np.sqrt(n_sites)
        return [(w, [("p", 0, s)]) for s in range(n_sites)]
    if A == 1 and Z == 0:
        w = 1.0 / np.sqrt(n_sites)
        return [(w, [("n", 0, s)]) for s in range(n_sites)]
    if A == 2 and Z == 1:
        if n_sites >= 2:
            return [(1.0 / np.sqrt(2.0), [("p", 0, 0), ("n", 0, 1)]),
                    (-1.0 / np.sqrt(2.0), [("n", 0, 0), ("p", 0, 1)])]
        return [(1.0, [("p", 0, 0), ("n", 0, 0)])]
    if A == 3 and Z == 2:
        if n_sites >= 2:
            s2 = 2 if n_sites >= 3 else 0
            return [(1.0 / np.sqrt(2.0), [("p", 0, 0), ("p", 1, 1), ("n", 0, s2)]),
                    (-1.0 / np.sqrt(2.0), [("p", 1, 0), ("p", 0, 1), ("n", 0, s2)])]
        return [(1.0, [("p", 0, 0), ("p", 1, 0), ("n", 0, 0)])]
    if A == 3 and Z == 1:
        if n_sites >= 2:
            s2 = 2 if n_sites >= 3 else 0
            return [(1.0 / np.sqrt(2.0), [("n", 0, 0), ("n", 1, 1), ("p", 0, s2)]),
                    (-1.0 / np.sqrt(2.0), [("n", 1, 0), ("n", 0, 1), ("p", 0, s2)])]
        return [(1.0, [("n", 0, 0), ("n", 1, 0), ("p", 0, 0)])]
    if A == 4 and Z == 2:
        return [(1.0, [("p", 0, 0), ("p", 1, 1 % n_sites), ("n", 0, 0), ("n", 1, 1 % n_sites)])]

    nucleons = []
    for i in range(Z):
        nucleons.append(("p", i % 2, i // 2))
    for j in range(N):
        nucleons.append(("n", j % 2, j // 2))
    return [(1.0, nucleons)]


def build_qcd_operator_terms(A, Z, n_sites, n_spins, rng, diquark_matrices, smearing_phase=False):
    spec = build_qcd_nuclear_spec(A, Z, n_sites)
    merged = defaultdict(complex)

    for weight, nucleon_list in spec:
        local_weight = complex(weight)
        if smearing_phase:
            local_weight *= (rng.normal() + 1j * rng.normal()) / np.sqrt(2.0)

        nucleon_blocks = []
        for idx_nuc, (kind, spin_g, site) in enumerate(nucleon_list):
            dq_mat = diquark_matrices[idx_nuc] if isinstance(diquark_matrices, (list, tuple)) else diquark_matrices
            monos = make_nucleon_monomials(kind, spin_g, site % n_sites, n_spins, dq_mat)
            nucleon_blocks.append(_merge_nucleon_into_table(monos))

        expanded = _multiply_block_chain(nucleon_blocks)
        for c_sub, u_t, d_t in expanded:
            merged[(u_t, d_t)] += local_weight * c_sub

    return _finalize_merged_terms(merged, A, Z)


#将A<=28的项数控制在K~1..21
def build_cluster_operator_terms(A, Z, n_spins, rng, diquark_matrix, smearing_phase=False):
    """
    (arXiv:1207.1452 & 2411.08962)：
      1.在 2 分量 (n_spins=2) 极限下，单个站点放满 2p+2n (4He 闭壳层) 经反对称合并后只有 1 项；
      2.将核素分解为 n_alpha = min(Z//2, N//2) 个 4He 团簇（分别放在站点 0..n_alpha-1）加上余下的价核子（放在后续站点 s_val..），再用分治二叉树相乘。
    """
    N = A - Z
    n_alpha = min(Z // 2, N // 2)
    rem_p = Z - 2 * n_alpha
    rem_n = N - 2 * n_alpha

    cluster_blocks = []

    for s in range(n_alpha):
        he4_nucs = [
            _merge_nucleon_into_table(make_nucleon_monomials("p", 0, s, n_spins, diquark_matrix)),
            _merge_nucleon_into_table(make_nucleon_monomials("p", 1, s, n_spins, diquark_matrix)),
            _merge_nucleon_into_table(make_nucleon_monomials("n", 0, s, n_spins, diquark_matrix)),
            _merge_nucleon_into_table(make_nucleon_monomials("n", 1, s, n_spins, diquark_matrix)),
        ]
        he4_block = _multiply_block_chain(he4_nucs)

        norm_c = np.sqrt(sum(abs(x[0]) ** 2 for x in he4_block))
        he4_block = [(c / norm_c, u_t, d_t) for c, u_t, d_t in he4_block]
        cluster_blocks.append(he4_block)


    s_val = n_alpha
    if rem_p + rem_n > 0:
        val_blocks = []
        if (rem_p, rem_n) == (1, 0):
            val_blocks = [_merge_nucleon_into_table(make_nucleon_monomials("p", 0, s_val, n_spins, diquark_matrix))]
        elif (rem_p, rem_n) == (0, 1):
            val_blocks = [_merge_nucleon_into_table(make_nucleon_monomials("n", 0, s_val, n_spins, diquark_matrix))]
        elif (rem_p, rem_n) == (1, 1):
            val_blocks = [
                _merge_nucleon_into_table(make_nucleon_monomials("p", 0, s_val, n_spins, diquark_matrix)),
                _merge_nucleon_into_table(make_nucleon_monomials("n", 0, s_val, n_spins, diquark_matrix)),
            ]
        elif (rem_p, rem_n) == (2, 1):
            val_blocks = [
                _merge_nucleon_into_table(make_nucleon_monomials("p", 0, s_val, n_spins, diquark_matrix)),
                _merge_nucleon_into_table(make_nucleon_monomials("p", 1, s_val, n_spins, diquark_matrix)),
                _merge_nucleon_into_table(make_nucleon_monomials("n", 0, s_val, n_spins, diquark_matrix)),
            ]
        elif (rem_p, rem_n) == (1, 2):
            val_blocks = [
                _merge_nucleon_into_table(make_nucleon_monomials("n", 0, s_val, n_spins, diquark_matrix)),
                _merge_nucleon_into_table(make_nucleon_monomials("n", 1, s_val, n_spins, diquark_matrix)),
                _merge_nucleon_into_table(make_nucleon_monomials("p", 0, s_val, n_spins, diquark_matrix)),
            ]
        else:
            for i in range(rem_p):
                val_blocks.append(_merge_nucleon_into_table(
                    make_nucleon_monomials("p", i % 2, s_val + i // 2, n_spins, diquark_matrix)))
            for j in range(rem_n):
                val_blocks.append(_merge_nucleon_into_table(
                    make_nucleon_monomials("n", j % 2, s_val + j // 2, n_spins, diquark_matrix)))

        val_merged = _multiply_block_chain(val_blocks)
        norm_v = np.sqrt(sum(abs(x[0]) ** 2 for x in val_merged))
        val_merged = [(c / norm_v, u_t, d_t) for c, u_t, d_t in val_merged]
        cluster_blocks.append(val_merged)

    full_expanded = _multiply_block_chain(cluster_blocks)
    merged = defaultdict(complex)
    phase = (rng.normal() + 1j * rng.normal()) / np.sqrt(2.0) if smearing_phase else 1.0 + 0.0j
    for c_sub, u_t, d_t in full_expanded:
        merged[(u_t, d_t)] += phase * c_sub

    max_site_used = n_alpha + max(math.ceil(rem_p / 2), math.ceil(rem_n / 2))
    return _finalize_merged_terms(merged, A, Z), max(1, max_site_used)


def _make_2024_nucleon_component(kind, alpha, site, cg5_mat, proj_mat=None):
    n_spins = 4
    f_main = "u" if kind == "p" else "d"
    f_partner = "d" if kind == "p" else "u"
    spin_mat = cg5_mat if proj_mat is None else (cg5_mat @ proj_mat)
    entries = [
        (beta, delta, complex(spin_mat[beta, delta]))
        for beta in range(4)
        for delta in range(4)
        if abs(spin_mat[beta, delta]) > 1e-12
    ]

    monomials = []
    for (a, b, c), eps_sign in LEVI_CIVITA_3:
        idx1 = qcd_flat_index(site, alpha, a, n_spins)
        for beta, delta, s_val in entries:
            idx2 = qcd_flat_index(site, beta, b, n_spins)
            idx3 = qcd_flat_index(site, delta, c, n_spins)
            monomials.append((complex(eps_sign * s_val),
                              ((f_main, idx1), (f_main, idx2), (f_partner, idx3))))
    return monomials


def _merge_nucleon_into_table(monomials):
    merged = defaultdict(complex)
    for coeff, quarks in monomials:
        canon = canonicalize_grassmann_quarks(quarks)
        if canon is None:
            continue
        u_t, d_t, gsgn = canon
        merged[(u_t, d_t)] += coeff * gsgn
    return [(val, u_t, d_t) for (u_t, d_t), val in merged.items() if abs(val) > 1e-13]


def _merge_sorted_flavor_tuples(t_a, t_b):
    na, nb = len(t_a), len(t_b)
    i = j = 0
    out = []
    inversions = 0
    while i < na and j < nb:
        va, vb = t_a[i], t_b[j]
        if va == vb:
            return None
        if va < vb:
            out.append(va)
            i += 1
        else:
            out.append(vb)
            inversions += (na - i)
            j += 1
    if i < na:
        out.extend(t_a[i:])
    if j < nb:
        out.extend(t_b[j:])
    sign = -1 if (inversions % 2) else 1
    return tuple(out), sign


def _multiply_two_blocks(block_a, block_b):
    merged = defaultdict(complex)
    for c_a, u_a, d_a in block_a:
        len_da = len(d_a)
        for c_b, u_b, d_b in block_b:
            u_res = _merge_sorted_flavor_tuples(u_a, u_b)
            if u_res is None:
                continue
            d_res = _merge_sorted_flavor_tuples(d_a, d_b)
            if d_res is None:
                continue
            u_merged, u_sgn = u_res
            d_merged, d_sgn = d_res
            cross_sgn = -1 if ((len_da * len(u_b)) % 2) else 1
            merged[(u_merged, d_merged)] += (c_a * c_b) * (cross_sgn * u_sgn * d_sgn)
    return [(val, u_t, d_t) for (u_t, d_t), val in merged.items() if abs(val) > 1e-13]


def _multiply_block_chain(block_list):
    if len(block_list) == 1:
        return block_list[0]
    mid = len(block_list) // 2
    left = _multiply_block_chain(block_list[:mid])
    right = _multiply_block_chain(block_list[mid:])
    return _multiply_two_blocks(left, right)


def _canonicalize_nucleon_label_tuple(labels):
    n = len(labels)
    arr = list(labels)
    inversions = 0
    for i in range(n):
        for j in range(i + 1, n):
            if arr[i] == arr[j]:
                return None
            if arr[i] > arr[j]:
                inversions += 1
    arr.sort()
    sign = -1 if (inversions % 2) else 1
    return tuple(arr), sign


def build_paper2024_operator_terms(A, Z, gamma_basis="dirac", site=0, normalize=True):
    g = build_gamma_basis(gamma_basis)
    I4_b, gamma0_b, gamma5_b, C_b = g["I4"], g["gamma0"], g["gamma5"], g["C"]
    cg5 = C_b @ gamma5_b
    P_plus = 0.5 * (I4_b + gamma0_b)
    P_minus = 0.5 * (I4_b - gamma0_b)

    nuc_bank = {}
    for a in range(4):
        nuc_bank[("p_raw", a)] = _merge_nucleon_into_table(_make_2024_nucleon_component("p", a, site, cg5, None))
        nuc_bank[("n_raw", a)] = _merge_nucleon_into_table(_make_2024_nucleon_component("n", a, site, cg5, None))
        nuc_bank[("p_plus", a)] = _merge_nucleon_into_table(_make_2024_nucleon_component("p", a, site, cg5, P_plus))
        nuc_bank[("n_plus", a)] = _merge_nucleon_into_table(_make_2024_nucleon_component("n", a, site, cg5, P_plus))
        nuc_bank[("p_minus", a)] = _merge_nucleon_into_table(_make_2024_nucleon_component("p", a, site, cg5, P_minus))
        nuc_bank[("n_minus", a)] = _merge_nucleon_into_table(_make_2024_nucleon_component("n", a, site, cg5, P_minus))

    hadronic_terms = []
    if (A, Z) == (1, 1):
        hadronic_terms = [(1.0, [("p_plus", 0)])]
    elif (A, Z) == (1, 0):
        hadronic_terms = [(1.0, [("n_plus", 0)])]
    elif (A, Z) == (2, 1):
        mat_2H = cg5 @ P_plus
        for a_p in range(4):
            for a_n in range(4):
                w = mat_2H[a_n, a_p]
                if abs(w) > 1e-12:
                    hadronic_terms.append((w, [("n_raw", a_n), ("p_raw", a_p)]))
    elif (A, Z) == (3, 2):
        for a in range(4):
            for b in range(4):
                w = cg5[a, b]
                if abs(w) > 1e-12:
                    hadronic_terms.append((w, [("p_minus", a), ("n_plus", b), ("p_plus", 0)]))
    elif (A, Z) == (3, 1):
        for a in range(4):
            for b in range(4):
                w = cg5[a, b]
                if abs(w) > 1e-12:
                    hadronic_terms.append((w, [("n_minus", a), ("p_plus", b), ("n_plus", 0)]))
    elif (A, Z) == (4, 2):
        chi = [(+0.5, (0, 1, 0, 1)), (+0.5, (1, 0, 1, 0)), (-0.5, (0, 1, 1, 0)), (-0.5, (1, 0, 0, 1))]
        s12 = 1.0 / np.sqrt(12.0)
        chi_bar = [
            (+s12, (0, 1, 0, 1)), (+s12, (1, 0, 1, 0)), (+s12, (0, 1, 1, 0)),
            (+s12, (1, 0, 0, 1)), (-2.0 * s12, (0, 0, 1, 1)), (-2.0 * s12, (1, 1, 0, 0)),
        ]
        eta = [(+0.5, ("p", "n", "p", "n")), (+0.5, ("n", "p", "n", "p")),
               (-0.5, ("p", "n", "n", "p")), (-0.5, ("n", "p", "p", "n"))]
        eta_bar = [
            (+s12, ("p", "n", "p", "n")), (+s12, ("n", "p", "n", "p")), (+s12, ("p", "n", "n", "p")),
            (+s12, ("n", "p", "p", "n")), (-2.0 * s12, ("p", "p", "n", "n")), (-2.0 * s12, ("n", "n", "p", "p")),
        ]
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        for cs, spins in chi_bar:
            for ct, isos in eta:
                hadronic_terms.append((+inv_sqrt2 * cs * ct, [(f"{isos[k]}_plus", spins[k]) for k in range(4)]))
        for cs, spins in chi:
            for ct, isos in eta_bar:
                hadronic_terms.append((-inv_sqrt2 * cs * ct, [(f"{isos[k]}_plus", spins[k]) for k in range(4)]))
    else:
        raise ValueError(f"paper2024不支持(A={A}, Z={Z})，请改用 cluster 或 simple")

    fock_merged = defaultdict(complex)
    for w, labels in hadronic_terms:
        canon = _canonicalize_nucleon_label_tuple(labels)
        if canon is None:
            continue
        sorted_labs, f_sgn = canon
        fock_merged[sorted_labs] += w * f_sgn

    quark_merged = defaultdict(complex)
    for sorted_labs, w in fock_merged.items():
        if abs(w) <= 1e-13:
            continue
        expanded = _multiply_block_chain([nuc_bank[lab] for lab in sorted_labs])
        for c_sub, u_t, d_t in expanded:
            quark_merged[(u_t, d_t)] += w * c_sub

    return _finalize_merged_terms(quark_merged, A, Z, normalize=normalize)


def _finalize_merged_terms(merged, A, Z, normalize=True):
    terms = [
        {"u": u_t, "d": d_t, "coefficient": complex(coeff)}
        for (u_t, d_t), coeff in merged.items()
        if abs(coeff) > 1e-13
    ]
    if not terms:
        raise RuntimeError(f"A={A}, Z={Z} 所有项均由泡利原理或对称性消去。")

    if normalize:
        norm = np.sqrt(sum(abs(t["coefficient"]) ** 2 for t in terms))
        for t in terms:
            t["coefficient"] /= norm
    return terms


def select_operator_terms(terms, K, reference_count=None):
    if K > len(terms):
        raise ValueError(f"K={K} 超过了已有算符项数 {len(terms)}。")
    if reference_count is None:
        reference_count = len(terms)
    scale = np.sqrt(reference_count / K)
    return [
        {"u": term["u"], "d": term["d"], "coefficient": term["coefficient"] * scale}
        for term in terms[:K]
    ]


def build_flavor_matrix(propagator, sink_indices, source_indices):
    return propagator[np.ix_(sink_indices, source_indices)]


def permutation_sign(perm):
    inversions = 0
    n = len(perm)
    for i in range(n):
        for j in range(i + 1, n):
            if perm[i] > perm[j]:
                inversions += 1
    return -1 if inversions % 2 else 1


def lu_determinant(M):
    n = M.shape[0]
    if n == 0:
        return 1.0 + 0.0j
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LinAlgWarning)
        lu, piv = lu_factor(M)
    swap_count = sum(int(piv[i] != i) for i in range(n))
    perm_factor = -1 if (swap_count % 2) else 1
    return complex(perm_factor * np.prod(np.diag(lu)))


def canonicalize_indices(indices):
    n = len(indices)
    if n <= 1:
        return tuple(indices), 1
    arr = list(indices)
    inversions = 0
    for i in range(n):
        for j in range(i + 1, n):
            if arr[i] == arr[j]:
                return tuple(sorted(arr)), 0
            if arr[i] > arr[j]:
                inversions += 1
    arr.sort()
    sign = -1 if (inversions % 2) else 1
    return tuple(arr), sign


def correlator_wick(source_terms, sink_terms, propagators):
    C = 0.0 + 0.0j
    total_permutations = 0
    total_multiplications = 0
    pair_count = 0
    Su, Sd = propagators["u"], propagators["d"]

    for sink in sink_terms:
        for source in source_terms:
            coefficient = np.conj(sink["coefficient"]) * source["coefficient"]
            Mu = build_flavor_matrix(Su, sink["u"], source["u"])
            Md = build_flavor_matrix(Sd, sink["d"], source["d"])
            nu, nd = Mu.shape[0], Md.shape[0]

            for perm_u in itertools.permutations(range(nu)):
                sign_u = permutation_sign(perm_u)
                product_u = complex(sign_u)
                for i in range(nu):
                    product_u *= Mu[i, perm_u[i]]
                    total_multiplications += 1

                for perm_d in itertools.permutations(range(nd)):
                    sign_d = permutation_sign(perm_d)
                    product_d = complex(sign_d)
                    for j in range(nd):
                        product_d *= Md[j, perm_d[j]]
                        total_multiplications += 1

                    C += coefficient * product_u * product_d
                    total_permutations += 1
            pair_count += 1

    return {
        "correlator": C,
        "pair_count": pair_count,
        "permutations": total_permutations,
        "multiplications": total_multiplications,
    }


def correlator_lu_naive(source_terms, sink_terms, propagators):
    C = 0.0 + 0.0j
    determinant_calls = 0
    pair_count = 0
    Su, Sd = propagators["u"], propagators["d"]

    for sink in sink_terms:
        for source in source_terms:
            coefficient = np.conj(sink["coefficient"]) * source["coefficient"]
            Mu = build_flavor_matrix(Su, sink["u"], source["u"])
            Md = build_flavor_matrix(Sd, sink["d"], source["d"])
            C += coefficient * lu_determinant(Mu) * lu_determinant(Md)
            determinant_calls += 2
            pair_count += 1

    return {"correlator": C, "pair_count": pair_count, "determinant_calls": determinant_calls}


def correlator_lu_optimized(source_terms, sink_terms, propagators):
    Su, Sd = propagators["u"], propagators["d"]
    sink_canon = [
        (np.conj(t["coefficient"]), *canonicalize_indices(t["u"]), *canonicalize_indices(t["d"]))
        for t in sink_terms
    ]
    source_canon = [
        (t["coefficient"], *canonicalize_indices(t["u"]), *canonicalize_indices(t["d"]))
        for t in source_terms
    ]

    cache_u, cache_d = {}, {}
    C = 0.0 + 0.0j
    pair_count = 0

    for c_sink, s_u_key, s_u_sgn, s_d_key, s_d_sgn in sink_canon:
        for c_src, src_u_key, src_u_sgn, src_d_key, src_d_sgn in source_canon:
            pair_count += 1
            perm_sign = s_u_sgn * src_u_sgn * s_d_sgn * src_d_sgn
            if perm_sign == 0:
                continue

            u_pair = (s_u_key, src_u_key)
            det_u = cache_u.get(u_pair)
            if det_u is None:
                det_u = lu_determinant(build_flavor_matrix(Su, s_u_key, src_u_key))
                cache_u[u_pair] = det_u

            d_pair = (s_d_key, src_d_key)
            det_d = cache_d.get(d_pair)
            if det_d is None:
                det_d = lu_determinant(build_flavor_matrix(Sd, s_d_key, src_d_key))
                cache_d[d_pair] = det_d

            C += (c_sink * c_src * perm_sign) * det_u * det_d

    unique_total = len(cache_u) + len(cache_d)
    logical_calls = 2 * pair_count
    return {
        "correlator": C,
        "pair_count": pair_count,
        "logical_determinant_calls": logical_calls,
        "unique_u_determinants": len(cache_u),
        "unique_d_determinants": len(cache_d),
        "unique_determinants": unique_total,
        "cache_hits": logical_calls - unique_total,
        "reuse_factor": logical_calls / max(unique_total, 1),
    }


def batch_determinants_small(mats):
    n = mats.shape[1]
    if n == 1:
        return mats[:, 0, 0]
    if n == 2:
        return mats[:, 0, 0] * mats[:, 1, 1] - mats[:, 0, 1] * mats[:, 1, 0]
    if n == 3:
        m = mats
        return (m[:, 0, 0] * (m[:, 1, 1] * m[:, 2, 2] - m[:, 1, 2] * m[:, 2, 1])
                - m[:, 0, 1] * (m[:, 1, 0] * m[:, 2, 2] - m[:, 1, 2] * m[:, 2, 0])
                + m[:, 0, 2] * (m[:, 1, 0] * m[:, 2, 1] - m[:, 1, 1] * m[:, 2, 0]))
    m = mats
    m01_01 = m[:, 0, 0] * m[:, 1, 1] - m[:, 0, 1] * m[:, 1, 0]
    m01_02 = m[:, 0, 0] * m[:, 1, 2] - m[:, 0, 2] * m[:, 1, 0]
    m01_03 = m[:, 0, 0] * m[:, 1, 3] - m[:, 0, 3] * m[:, 1, 0]
    m01_12 = m[:, 0, 1] * m[:, 1, 2] - m[:, 0, 2] * m[:, 1, 1]
    m01_13 = m[:, 0, 1] * m[:, 1, 3] - m[:, 0, 3] * m[:, 1, 1]
    m01_23 = m[:, 0, 2] * m[:, 1, 3] - m[:, 0, 3] * m[:, 1, 2]

    n23_23 = m[:, 2, 2] * m[:, 3, 3] - m[:, 2, 3] * m[:, 3, 2]
    n23_13 = m[:, 2, 1] * m[:, 3, 3] - m[:, 2, 3] * m[:, 3, 1]
    n23_12 = m[:, 2, 1] * m[:, 3, 2] - m[:, 2, 2] * m[:, 3, 1]
    n23_03 = m[:, 2, 0] * m[:, 3, 3] - m[:, 2, 3] * m[:, 3, 0]
    n23_02 = m[:, 2, 0] * m[:, 3, 2] - m[:, 2, 2] * m[:, 3, 0]
    n23_01 = m[:, 2, 0] * m[:, 3, 1] - m[:, 2, 1] * m[:, 3, 0]

    return (m01_01 * n23_23 - m01_02 * n23_13 + m01_03 * n23_12
            + m01_12 * n23_03 - m01_13 * n23_02 + m01_23 * n23_01)


#对大矩阵 (n >= 5) 引入 slogdet 相位+对数幅值返回，避免 A=12..28 下溢
def batch_determinants_scaled(S, rows, cols):
    M = rows.shape[0]
    if M == 0:
        return np.zeros((0,), dtype=complex), np.zeros((0,), dtype=float)
    n = rows.shape[1]
    if n == 0:
        return np.ones((M,), dtype=complex), np.zeros((M,), dtype=float)

    mats = S[rows[:, :, None], cols[:, None, :]]
    if n <= 4:
        dets = batch_determinants_small(mats)
        abs_d = np.abs(dets)
        nz = abs_d > 0.0
        phases = np.zeros((M,), dtype=complex)
        logabs = np.full((M,), -np.inf, dtype=float)
        phases[nz] = dets[nz] / abs_d[nz]
        logabs[nz] = np.log(abs_d[nz])
        return phases, logabs

    phases, logabs = np.linalg.slogdet(mats)
    return phases, logabs


def _batch_det_mod_p_small(S_int, rows, cols, p):
    mats = S_int[rows[:, :, None], cols[:, None, :]]
    n = rows.shape[1]
    if n == 0:
        return np.ones((rows.shape[0],), dtype=np.int64)
    if n == 1:
        return mats[:, 0, 0] % p
    if n == 2:
        t1 = (mats[:, 0, 0] * mats[:, 1, 1]) % p
        t2 = (mats[:, 0, 1] * mats[:, 1, 0]) % p
        return (t1 - t2) % p
    if n == 3:
        m = mats
        c0 = (m[:, 1, 1] * m[:, 2, 2] - m[:, 1, 2] * m[:, 2, 1]) % p
        c1 = (m[:, 1, 0] * m[:, 2, 2] - m[:, 1, 2] * m[:, 2, 0]) % p
        c2 = (m[:, 1, 0] * m[:, 2, 1] - m[:, 1, 1] * m[:, 2, 0]) % p
        return ((m[:, 0, 0] * c0) % p - (m[:, 0, 1] * c1) % p + (m[:, 0, 2] * c2) % p) % p

    m = mats
    m01_01 = (m[:, 0, 0] * m[:, 1, 1] - m[:, 0, 1] * m[:, 1, 0]) % p
    m01_02 = (m[:, 0, 0] * m[:, 1, 2] - m[:, 0, 2] * m[:, 1, 0]) % p
    m01_03 = (m[:, 0, 0] * m[:, 1, 3] - m[:, 0, 3] * m[:, 1, 0]) % p
    m01_12 = (m[:, 0, 1] * m[:, 1, 2] - m[:, 0, 2] * m[:, 1, 1]) % p
    m01_13 = (m[:, 0, 1] * m[:, 1, 3] - m[:, 0, 3] * m[:, 1, 1]) % p
    m01_23 = (m[:, 0, 2] * m[:, 1, 3] - m[:, 0, 3] * m[:, 1, 2]) % p

    n23_23 = (m[:, 2, 2] * m[:, 3, 3] - m[:, 2, 3] * m[:, 3, 2]) % p
    n23_13 = (m[:, 2, 1] * m[:, 3, 3] - m[:, 2, 3] * m[:, 3, 1]) % p
    n23_12 = (m[:, 2, 1] * m[:, 3, 2] - m[:, 2, 2] * m[:, 3, 1]) % p
    n23_03 = (m[:, 2, 0] * m[:, 3, 3] - m[:, 2, 3] * m[:, 3, 0]) % p
    n23_02 = (m[:, 2, 0] * m[:, 3, 2] - m[:, 2, 2] * m[:, 3, 0]) % p
    n23_01 = (m[:, 2, 0] * m[:, 3, 1] - m[:, 2, 1] * m[:, 3, 0]) % p

    return ((m01_01 * n23_23) % p - (m01_02 * n23_13) % p
            + (m01_03 * n23_12) % p + (m01_12 * n23_03) % p
            - (m01_13 * n23_02) % p + (m01_23 * n23_01) % p) % p


#向量化有限域 F_p 高斯消元，加速 A >= 5 (n >= 7) 的 Schwartz-Zippel 去重
def _batch_det_mod_p_general(S_int, rows, cols, p):
    M, n = rows.shape
    A = (S_int[rows[:, :, None], cols[:, None, :]] % p).astype(np.int64, copy=True)
    det = np.ones((M,), dtype=np.int64)
    alive = np.ones((M,), dtype=bool)

    for i in range(n):
        col_i = A[:, i:, i]
        has_nz = np.any(col_i != 0, axis=1) & alive
        dead_now = alive & (~has_nz)
        if np.any(dead_now):
            det[dead_now] = 0
        alive &= has_nz
        if not np.any(alive):
            break

        idx = np.flatnonzero(alive)
        rel_piv = np.argmax(A[idx, i:, i] != 0, axis=1)
        piv = i + rel_piv

        swap_mask = rel_piv != 0
        if np.any(swap_mask):
            sw_idx = idx[swap_mask]
            sw_piv = piv[swap_mask]
            tmp = A[sw_idx, i, :].copy()
            A[sw_idx, i, :] = A[sw_idx, sw_piv, :]
            A[sw_idx, sw_piv, :] = tmp
            det[sw_idx] = (p - det[sw_idx]) % p

        piv_vals = A[idx, i, i]
        det[idx] = (det[idx] * piv_vals) % p

        if i + 1 < n:
            inv_piv = np.array([pow(int(v), p - 2, p) for v in piv_vals], dtype=np.int64)
            factors = (A[idx, i + 1:, i] * inv_piv[:, None]) % p
            sub = (factors[:, :, None] * A[idx, i:i + 1, i:]) % p
            A[idx, i + 1:, i:] = (A[idx, i + 1:, i:] - sub) % p

    return det


def schwartz_zippel_dedup(cand_rows, cand_cols, dimension, trials=8, seed=12345):
    M = cand_rows.shape[0]
    if M == 0:
        return cand_rows, cand_cols, np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int8)

    n = cand_rows.shape[1]
    sz_rng = np.random.default_rng(seed)
    p = 1_000_000_007
    use_mod_p = (n <= 4) or (n >= 7)

    vals = np.zeros((M, trials), dtype=np.int64)

    for t in range(trials):
        if n <= 4:
            S_int = sz_rng.integers(1, p, size=(dimension, dimension), dtype=np.int64)
            vals[:, t] = _batch_det_mod_p_small(S_int, cand_rows, cand_cols, p)
        elif n <= 6:
            S_int = sz_rng.integers(1, 26, size=(dimension, dimension), dtype=np.int64)
            mats_f = S_int[cand_rows[:, :, None], cand_cols[:, None, :]].astype(np.float64)
            dets_f = np.linalg.det(mats_f)
            if np.max(np.abs(dets_f)) >= 1e14:
                raise OverflowError("整数行列式超出float64精确整数范围")
            vals[:, t] = np.round(dets_f).astype(np.int64)
        else:
            #向量化F_p高斯消元替代单矩阵Python循环
            S_int = sz_rng.integers(1, p, size=(dimension, dimension), dtype=np.int64)
            vals[:, t] = _batch_det_mod_p_general(S_int, cand_rows, cand_cols, p)

    sig_to_rep = {}
    zeta_indices = []
    cand_to_zeta_id = np.full((M,), -1, dtype=np.int64)
    cand_to_zeta_sign = np.zeros((M,), dtype=np.int8)
    half_p = p // 2

    for m in range(M):
        row = vals[m]
        nz = np.flatnonzero(row)
        if nz.size == 0:
            cand_to_zeta_id[m] = -1
            cand_to_zeta_sign[m] = 0
            continue

        first_val = int(row[nz[0]])
        if use_mod_p:
            if first_val > half_p:
                canon_sig = tuple((-row % p).tolist())
                cur_sign = -1
            else:
                canon_sig = tuple(row.tolist())
                cur_sign = 1
        else:
            if first_val < 0:
                canon_sig = tuple((-row).tolist())
                cur_sign = -1
            else:
                canon_sig = tuple(row.tolist())
                cur_sign = 1

        entry = sig_to_rep.get(canon_sig)
        if entry is None:
            zid = len(zeta_indices)
            sig_to_rep[canon_sig] = (zid, cur_sign)
            zeta_indices.append(m)
            rel_sign = 1
        else:
            zid, rep_sign = entry
            rel_sign = cur_sign * rep_sign

        cand_to_zeta_id[m] = zid
        cand_to_zeta_sign[m] = rel_sign

    if not zeta_indices:
        return (np.zeros((0, n), dtype=np.int64), np.zeros((0, n), dtype=np.int64),
                cand_to_zeta_id, cand_to_zeta_sign)

    sel = np.asarray(zeta_indices, dtype=np.int64)
    return cand_rows[sel], cand_cols[sel], cand_to_zeta_id, cand_to_zeta_sign



def preprocess_2024_method_b(source_terms, sink_terms, dimension, trials=8, sz_seed=12345, chunk_size=512):
    t0 = time.perf_counter()

    def _encode_endpoints(terms, is_sink):
        u_map, d_map = {}, {}
        u_list, d_list = [], []
        u_ids, d_ids, coeffs = [], [], []
        for t in terms:
            u_key, u_sgn = canonicalize_indices(t["u"])
            d_key, d_sgn = canonicalize_indices(t["d"])
            sgn = u_sgn * d_sgn
            if sgn == 0:
                continue
            uid = u_map.get(u_key)
            if uid is None:
                uid = len(u_list)
                u_map[u_key] = uid
                u_list.append(u_key)
            did = d_map.get(d_key)
            if did is None:
                did = len(d_list)
                d_map[d_key] = did
                d_list.append(d_key)

            c_base = np.conj(t["coefficient"]) if is_sink else t["coefficient"]
            u_ids.append(uid)
            d_ids.append(did)
            coeffs.append(complex(c_base * sgn))
        return (np.asarray(u_ids, dtype=np.int64),
                np.asarray(d_ids, dtype=np.int64),
                np.asarray(coeffs, dtype=np.complex128),
                np.asarray(u_list, dtype=np.int64),
                np.asarray(d_list, dtype=np.int64))

    s_u_id, s_d_id, s_coeff, uniq_s_u, uniq_s_d = _encode_endpoints(sink_terms, is_sink=True)
    src_u_id, src_d_id, src_coeff, uniq_src_u, uniq_src_d = _encode_endpoints(source_terms, is_sink=False)

    Kt, Ks = len(s_u_id), len(src_u_id)
    U_s, D_s = len(uniq_src_u), len(uniq_src_d)

    if Kt == 0 or Ks == 0:
        empty_csr = coo_matrix((0, 0), dtype=np.complex128).tocsr()
        return {
            "zeta_u_rows": np.zeros((0, 0), dtype=np.int64),
            "zeta_u_cols": np.zeros((0, 0), dtype=np.int64),
            "zeta_d_rows": np.zeros((0, 0), dtype=np.int64),
            "zeta_d_cols": np.zeros((0, 0), dtype=np.int64),
            "theta_csr": empty_csr,
            "preprocess_seconds": time.perf_counter() - t0,
            "cand_u_count": 0,
            "cand_d_count": 0,
        }

    # 动态限制每个分块的大小，保证单块内存占用极小 (< 30 MB)
    chunk_rows = max(16, min(chunk_size, 1_000_000 // max(Ks, 1)))

    u_code_chunks, d_code_chunks = [], []
    for start in range(0, Kt, chunk_rows):
        end = min(start + chunk_rows, Kt)
        u_code_chunks.append(np.unique(s_u_id[start:end, None] * U_s + src_u_id[None, :]))
        d_code_chunks.append(np.unique(s_d_id[start:end, None] * D_s + src_d_id[None, :]))

    all_u_codes = np.unique(np.concatenate(u_code_chunks))
    all_d_codes = np.unique(np.concatenate(d_code_chunks))

    cand_u_rows = uniq_s_u[all_u_codes // U_s]
    cand_u_cols = uniq_src_u[all_u_codes % U_s]
    cand_d_rows = uniq_s_d[all_d_codes // D_s]
    cand_d_cols = uniq_src_d[all_d_codes % D_s]

    zeta_u_rows, zeta_u_cols, u_cand_to_zid, u_cand_to_zsgn = schwartz_zippel_dedup(
        cand_u_rows, cand_u_cols, dimension, trials=trials, seed=sz_seed)
    zeta_d_rows, zeta_d_cols, d_cand_to_zid, d_cand_to_zsgn = schwartz_zippel_dedup(
        cand_d_rows, cand_d_cols, dimension, trials=trials, seed=sz_seed + 997)

    n_zeta_u = zeta_u_rows.shape[0]
    n_zeta_d = zeta_d_rows.shape[0]

    if n_zeta_u == 0 or n_zeta_d == 0:
        empty_csr = coo_matrix((n_zeta_u, n_zeta_d), dtype=np.complex128).tocsr()
        return {
            "zeta_u_rows": zeta_u_rows, "zeta_u_cols": zeta_u_cols,
            "zeta_d_rows": zeta_d_rows, "zeta_d_cols": zeta_d_cols,
            "theta_csr": empty_csr,
            "preprocess_seconds": time.perf_counter() - t0,
            "cand_u_count": len(all_u_codes),
            "cand_d_count": len(all_d_codes),
        }

    # [核心修复]：不用大列表收集上亿个未合并项，而是每个 chunk 就地合并为 CSR 稀疏矩阵累加
    # 彻底杜绝内存溢出 (ArrayMemoryError)，峰值内存由原本的 > 5.3 GB 降为 < 50 MB
    theta_csr = coo_matrix((n_zeta_u, n_zeta_d), dtype=np.complex128).tocsr()

    for start in range(0, Kt, chunk_rows):
        end = min(start + chunk_rows, Kt)
        u_codes = s_u_id[start:end, None] * U_s + src_u_id[None, :]
        d_codes = s_d_id[start:end, None] * D_s + src_d_id[None, :]

        u_pos = np.searchsorted(all_u_codes, u_codes)
        d_pos = np.searchsorted(all_d_codes, d_codes)

        z_u_id = u_cand_to_zid[u_pos]
        z_d_id = d_cand_to_zid[d_pos]
        mask = (z_u_id >= 0) & (z_d_id >= 0)
        if not np.any(mask):
            continue

        w_block = np.outer(s_coeff[start:end], src_coeff)
        w_eff = w_block[mask] * (u_cand_to_zsgn[u_pos][mask] * d_cand_to_zsgn[d_pos][mask])

        chunk_coo = coo_matrix(
            (w_eff, (z_u_id[mask], z_d_id[mask])),
            shape=(n_zeta_u, n_zeta_d),
            dtype=np.complex128,
        )
        theta_csr = theta_csr + chunk_coo.tocsr()

    theta_csr.eliminate_zeros()

    return {
        "zeta_u_rows": zeta_u_rows, "zeta_u_cols": zeta_u_cols,
        "zeta_d_rows": zeta_d_rows, "zeta_d_cols": zeta_d_cols,
        "theta_csr": theta_csr,
        "preprocess_seconds": time.perf_counter() - t0,
        "cand_u_count": len(all_u_codes),
        "cand_d_count": len(all_d_codes),
    }


#改用slogdet+最大对数平移缩并，避免大A(如28Si)下溢
def correlator_2024_method_b(preproc, propagators):
    theta_csr = preproc["theta_csr"]
    if theta_csr.nnz == 0:
        return {"correlator": 0.0 + 0.0j, "log10_abs": -np.inf}

    ph_u, lu = batch_determinants_scaled(propagators["u"], preproc["zeta_u_rows"], preproc["zeta_u_cols"])
    ph_d, ld = batch_determinants_scaled(propagators["d"], preproc["zeta_d_rows"], preproc["zeta_d_cols"])

    nz_u = np.isfinite(lu)
    nz_d = np.isfinite(ld)
    if not (np.any(nz_u) and np.any(nz_d)):
        return {"correlator": 0.0 + 0.0j, "log10_abs": -np.inf}

    lu_max = float(np.max(lu[nz_u]))
    ld_max = float(np.max(ld[nz_d]))

    det_u_scaled = np.zeros_like(ph_u)
    det_d_scaled = np.zeros_like(ph_d)
    det_u_scaled[nz_u] = ph_u[nz_u] * np.exp(lu[nz_u] - lu_max)
    det_d_scaled[nz_d] = ph_d[nz_d] * np.exp(ld[nz_d] - ld_max)

    C_scaled = complex(np.dot(det_u_scaled, theta_csr @ det_d_scaled))
    if abs(C_scaled) == 0.0:
        return {"correlator": 0.0 + 0.0j, "log10_abs": -np.inf}

    log_abs_C = math.log(abs(C_scaled)) + lu_max + ld_max
    log10_abs = log_abs_C / math.log(10.0)
    C = C_scaled * math.exp(lu_max + ld_max) if (-700.0 < log_abs_C < 700.0) else (np.nan + 0.0j)
    return {"correlator": C, "log10_abs": log10_abs}


def resolve_qcd_diquarks(A, target_parity, diquark_isospin, diquark_spin, bilinear_name, requested_spins):
    pos_entry = select_diquark_bilinear(
        target_parity=+1, diquark_isospin=diquark_isospin, diquark_spin=diquark_spin,
        bilinear_name="auto" if bilinear_name == "auto" else bilinear_name)
    target_entry = select_diquark_bilinear(
        target_parity=target_parity, diquark_isospin=diquark_isospin, diquark_spin=diquark_spin,
        bilinear_name=bilinear_name)
    entries = [target_entry] * A if bilinear_name != "auto" else [target_entry] + [pos_entry] * (A - 1)
    effective_spins = requested_spins
    if effective_spins == 2 and any(not e["upper_2x2_nonzero"] for e in entries):
        effective_spins = 4
    return entries, effective_spins


# 新增qcd_style="cluster"，A=1..28
def make_nucleus_problem(A, Z, n_terms, seed, operator_mode="random", qcd_style="simple",
                         gamma_basis="dirac", extra_dim=2, qcd_sites=2, qcd_spins=2,
                         target_parity=+1, diquark_isospin=0, diquark_spin=0, bilinear_name="auto",
                         shuffle_qcd_pool=True):
    N, n_u, n_d = quark_numbers(A, Z)
    rng = np.random.default_rng(seed)
    selected_bilinears = []
    effective_spins = qcd_spins

    if operator_mode == "random":
        dimension = max(n_u, n_d) + extra_dim
        propagators = make_random_propagators(dimension, rng)
        source_terms = make_random_operator_terms(n_u, n_d, dimension, n_terms, rng)
        sink_terms = make_random_operator_terms(n_u, n_d, dimension, n_terms, rng)
    elif operator_mode == "qcd":
        if qcd_style == "paper2024":
            effective_spins = 4
            dimension = 12
            propagators = make_random_propagators(dimension, rng)
            selected_bilinears = [f"2024({gamma_basis})"]
            source_pool = build_paper2024_operator_terms(A, Z, gamma_basis=gamma_basis, site=0, normalize=True)
            sink_pool = build_paper2024_operator_terms(A, Z, gamma_basis=gamma_basis, site=0, normalize=True)
        elif qcd_style == "cluster":
            
            entry = select_diquark_bilinear(
                target_parity=+1, diquark_isospin=0, diquark_spin=0,
                bilinear_name="auto" if bilinear_name == "auto" else bilinear_name)
            effective_spins = 2 if entry["upper_2x2_nonzero"] else 4
            selected_bilinears = [f"cluster({entry['name']})"]
            dq_mat = entry["diquark_matrix"]

            source_pool, used_sites = build_cluster_operator_terms(
                A, Z, effective_spins, rng, dq_mat, smearing_phase=False)
            sink_pool, _ = build_cluster_operator_terms(
                A, Z, effective_spins, rng, dq_mat, smearing_phase=True)

            effective_sites = max(qcd_sites, used_sites)
            dimension = effective_sites * effective_spins * 3
            propagators = make_random_propagators(dimension, rng)
        else:
            entries, effective_spins = resolve_qcd_diquarks(
                A, target_parity, diquark_isospin, diquark_spin, bilinear_name, qcd_spins)
            selected_bilinears = [e["name"] for e in entries]
            dq_mats = [e["diquark_matrix"] for e in entries]

            effective_sites = max(qcd_sites, math.ceil(max(Z, N) / 2))
            cap_per_site = 6 if effective_spins == 2 else 12
            effective_sites = max(effective_sites, math.ceil(max(n_u, n_d) / cap_per_site))

            dimension = effective_sites * effective_spins * 3
            propagators = make_random_propagators(dimension, rng)

            source_pool = build_qcd_operator_terms(A, Z, effective_sites, effective_spins, rng, dq_mats, smearing_phase=False)
            sink_pool = build_qcd_operator_terms(A, Z, effective_sites, effective_spins, rng, dq_mats, smearing_phase=True)

        if shuffle_qcd_pool:
            source_pool = [source_pool[i] for i in rng.permutation(len(source_pool))]
            sink_pool = [sink_pool[i] for i in rng.permutation(len(sink_pool))]

        if n_terms is None:
            source_terms, sink_terms = source_pool, sink_pool
        else:
            k_use = min(n_terms, len(source_pool), len(sink_pool))
            source_terms = select_operator_terms(source_pool, k_use, len(source_pool))
            sink_terms = select_operator_terms(sink_pool, k_use, len(sink_pool))
    else:
        raise ValueError(f"未知 operator_mode: {operator_mode}")

    return {
        "A": A, "Z": Z, "N": N, "n_u": n_u, "n_d": n_d,
        "dimension": dimension,
        "operator_mode": operator_mode,
        "qcd_style": qcd_style,
        "effective_spins": effective_spins,
        "selected_bilinears": "+".join(selected_bilinears[:4]) + (f"+..({A})" if len(selected_bilinears) > 4 else "")
        if selected_bilinears else "random",
        "source_terms": source_terms,
        "sink_terms": sink_terms,
        "propagators": propagators,
    }


def summarize_stats(values):
    if not values:
        return np.nan, np.nan, np.nan
    arr = np.asarray(values, dtype=float)
    return float(np.median(arr)), float(np.mean(arr)), float(np.std(arr, ddof=1 if len(arr) > 1 else 0))


def benchmark_problem(problem, repeats, run_wick=True, run_naive=True, run_online_opt=True,
                      sz_trials=8, label=""):
    source_terms = problem["source_terms"]
    sink_terms = problem["sink_terms"]
    propagators = problem["propagators"]
    dimension = problem["dimension"]

    preproc = preprocess_2024_method_b(
        source_terms, sink_terms, dimension, trials=sz_trials,
        sz_seed=problem["A"] * 1000 + problem["Z"] + 77)

    wick_times, lu_naive_times, lu_opt_times, m24_times = [], [], [], []
    raw_rows = []
    wick_res = lu_naive_res = lu_opt_res = m24_res = None

    _ = correlator_2024_method_b(preproc, propagators)
    if run_naive:
        _ = correlator_lu_naive(source_terms[:1], sink_terms[:1], propagators)
    if run_online_opt:
        _ = correlator_lu_optimized(source_terms[:1], sink_terms[:1], propagators)

    for rep in range(repeats):
        t_wick = t_naive = t_opt = np.nan
        if run_wick:
            t0 = time.perf_counter()
            wick_res = correlator_wick(source_terms, sink_terms, propagators)
            t_wick = time.perf_counter() - t0
            wick_times.append(t_wick)
        if run_naive:
            t0 = time.perf_counter()
            lu_naive_res = correlator_lu_naive(source_terms, sink_terms, propagators)
            t_naive = time.perf_counter() - t0
            lu_naive_times.append(t_naive)
        if run_online_opt:
            t0 = time.perf_counter()
            lu_opt_res = correlator_lu_optimized(source_terms, sink_terms, propagators)
            t_opt = time.perf_counter() - t0
            lu_opt_times.append(t_opt)

        t0 = time.perf_counter()
        m24_res = correlator_2024_method_b(preproc, propagators)
        t_m24 = time.perf_counter() - t0
        m24_times.append(t_m24)

        raw_rows.append({
            "nucleus": label, "A": problem["A"], "Z": problem["Z"],
            "operator_mode": problem["operator_mode"], "bilinears": problem["selected_bilinears"],
            "K_source": len(source_terms), "K_sink": len(sink_terms), "repeat_index": rep,
            "wick_time_seconds": t_wick,
            "lu_naive_time_seconds": t_naive,
            "lu_opt_time_seconds": t_opt,
            "method2024_time_seconds": t_m24,
        })

    C_m24 = m24_res["correlator"]
    C_ref = None
    if run_naive:
        C_ref = lu_naive_res["correlator"]
    elif run_online_opt:
        C_ref = lu_opt_res["correlator"]
    elif run_wick:
        C_ref = wick_res["correlator"]

    err_2024_vs_ref = (
        abs(C_m24 - C_ref) / max(abs(C_ref), 1e-14)
        if (C_ref is not None and not np.isnan(C_m24)) else np.nan
    )
    err_opt_vs_naive = (
        abs(lu_opt_res["correlator"] - lu_naive_res["correlator"]) / max(abs(lu_naive_res["correlator"]), 1e-14)
        if (run_naive and run_online_opt) else np.nan
    )

    wick_med, wick_mean, wick_std = summarize_stats(wick_times)
    naive_med, naive_mean, naive_std = summarize_stats(lu_naive_times)
    opt_med, opt_mean, opt_std = summarize_stats(lu_opt_times)
    m24_med, m24_mean, m24_std = summarize_stats(m24_times)

    n_u, n_d = problem["n_u"], problem["n_d"]
    pair_count = len(source_terms) * len(sink_terms)
    logical_det_calls = 2 * pair_count
    perms_per_pair = math.factorial(n_u) * math.factorial(n_d)

    zeta_u_cnt = preproc["zeta_u_rows"].shape[0]
    zeta_d_cnt = preproc["zeta_d_rows"].shape[0]
    zeta_tot = zeta_u_cnt + zeta_d_cnt
    reuse_2024 = logical_det_calls / max(zeta_tot, 1)

    summary = {
        "nucleus": label, "operator_mode": problem["operator_mode"],
        "bilinears": problem["selected_bilinears"], "spins_used": problem["effective_spins"],
        "A": problem["A"], "Z": problem["Z"], "N": problem["N"],
        "n_u": n_u, "n_d": n_d, "nu3_plus_nd3": n_u ** 3 + n_d ** 3, "dimension": dimension,
        "source_terms": len(source_terms), "sink_terms": len(sink_terms),
        "term_pairs": pair_count, "permutations_per_pair": perms_per_pair, "repeats": repeats,
        "wick_median_s": wick_med, "wick_std_s": wick_std,
        "lu_naive_median_s": naive_med, "lu_naive_std_s": naive_std,
        "lu_opt_median_s": opt_med, "lu_opt_std_s": opt_std,
        "method2024_preproc_s": preproc["preprocess_seconds"],
        "method2024_median_s": m24_med, "method2024_mean_s": m24_mean, "method2024_std_s": m24_std,
        "wick_time_per_pair_s": (wick_med / pair_count) if run_wick else np.nan,
        "lu_naive_time_per_pair_s": (naive_med / pair_count) if run_naive else np.nan,
        "lu_opt_time_per_pair_s": (opt_med / pair_count) if run_online_opt else np.nan,
        "method2024_time_per_pair_s": m24_med / pair_count,
        "naive_over_2024": (naive_med / max(m24_med, 1e-15)) if run_naive else np.nan,
        "opt_over_2024": (opt_med / max(m24_med, 1e-15)) if run_online_opt else np.nan,
        "logical_det_calls": logical_det_calls,
        "lu_opt_unique_dets": lu_opt_res["unique_determinants"] if run_online_opt else np.nan,
        "method2024_zeta_u": zeta_u_cnt, "method2024_zeta_d": zeta_d_cnt,
        "method2024_unique_dets": zeta_tot,
        "method2024_theta_nnz": preproc["theta_csr"].nnz,
        "method2024_reuse_factor": reuse_2024,
        "err_lu_opt_vs_naive": err_opt_vs_naive,
        "err_2024_vs_ref": err_2024_vs_ref,
        "correlator_abs": abs(C_m24) if not np.isnan(C_m24) else np.nan,
        "log10_correlator_abs": m24_res["log10_abs"],
    }
    return summary, raw_rows


def write_csv(filepath, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _safe_log_errorbar(medians, stds):
    med = np.asarray(medians, dtype=float)
    std = np.asarray(stds, dtype=float)
    return [np.minimum(std, 0.90 * med), std]


def _plot_series_with_mask(plt, x_all, med_all, std_all, marker, label):
    pts = [(k, m, s) for k, m, s in zip(x_all, med_all, std_all) if not np.isnan(m)]
    if not pts:
        return
    xs, ms, ss = zip(*pts)
    plt.errorbar(xs, ms, yerr=_safe_log_errorbar(ms, ss), marker=marker, capsize=4, linewidth=2, label=label)


def _plot_line_with_mask(plt, x_all, val_all, marker, label, linestyle="-"):
    pts = [(k, v) for k, v in zip(x_all, val_all) if not np.isnan(v)]
    if not pts:
        return
    xs, vs = zip(*pts)
    plt.plot(xs, vs, marker=marker, linestyle=linestyle, linewidth=2, label=label)


def save_scaling_plots(results, output_dir, nuclei_names, op_mode):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name in nuclei_names:
        subset = [r for r in results if r["nucleus"] == name]
        if not subset:
            continue
        subset.sort(key=lambda r: r["source_terms"])
        K = [r["source_terms"] for r in subset]
        use_log_x = max(K) >= 32

        plt.figure(figsize=(7.8, 5.2))
        _plot_series_with_mask(plt, K, [r["wick_median_s"] for r in subset], [r["wick_std_s"] for r in subset], "o", "Explicit Wick")
        _plot_series_with_mask(plt, K, [r["lu_naive_median_s"] for r in subset], [r["lu_naive_std_s"] for r in subset], "s", "LU-naive (2024 Method A)")
        _plot_series_with_mask(plt, K, [r["lu_opt_median_s"] for r in subset], [r["lu_opt_std_s"] for r in subset], "^", "LU-opt (online cache)")
        _plot_series_with_mask(plt, K, [r["method2024_median_s"] for r in subset], [r["method2024_std_s"] for r in subset], "D", "2024-MethodB (SZ+Theta+Batch)")
        plt.xlabel("Number of source/sink operator terms K")
        plt.ylabel("Median online execution time (s) ± std")
        plt.title(f"Operator-term scaling: {name} ({op_mode}, {subset[0]['bilinears']})")
        plt.yscale("log")
        if use_log_x:
            plt.xscale("log")
        plt.xticks(K, [str(k) for k in K])
        plt.grid(True, which="both", alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"scaling_{name}_{op_mode}.png", dpi=200)
        plt.close()

        plt.figure(figsize=(7.8, 5.2))
        _plot_line_with_mask(plt, K, [r["wick_time_per_pair_s"] for r in subset], "o", "Explicit Wick / pair")
        _plot_line_with_mask(plt, K, [r["lu_naive_time_per_pair_s"] for r in subset], "s", "LU-naive / pair")
        _plot_line_with_mask(plt, K, [r["lu_opt_time_per_pair_s"] for r in subset], "^", "LU-opt (online) / pair")
        _plot_line_with_mask(plt, K, [r["method2024_time_per_pair_s"] for r in subset], "D", "2024-MethodB / pair")
        plt.xlabel("Number of source/sink operator terms K")
        plt.ylabel("Median time per (sink, source) pair (s)")
        plt.title(f"Per-pair amortized cost: {name} ({op_mode})")
        plt.yscale("log")
        if use_log_x:
            plt.xscale("log")
        plt.xticks(K, [str(k) for k in K])
        plt.grid(True, which="both", alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"per_pair_cost_{name}_{op_mode}.png", dpi=200)
        plt.close()

    plt.figure(figsize=(8.0, 5.2))
    all_K = sorted({r["source_terms"] for r in results})
    for name in nuclei_names:
        subset = [r for r in results if r["nucleus"] == name]
        if not subset:
            continue
        subset.sort(key=lambda r: r["source_terms"])
        K = [r["source_terms"] for r in subset]
        _plot_line_with_mask(plt, K, [r["opt_over_2024"] for r in subset], "D", f"{name} online-opt / 2024-MethodB")
        _plot_line_with_mask(plt, K, [r["method2024_reuse_factor"] for r in subset], "x", f"{name} det reuse factor", linestyle="--")
    plt.axhline(1.0, linestyle=":", color="gray")
    if max(all_K) >= 32:
        plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Number of source/sink operator terms K")
    plt.ylabel("Ratio (log scale)")
    plt.title(f"2024 Method B speedup & determinant reuse ({op_mode} mode)")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"method2024_speedup_reuse_{op_mode}.png", dpi=200)
    plt.close()


def save_all_nuclei_plots(results, output_dir, op_mode):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [r["nucleus"] for r in results]
    x = np.arange(len(labels))

    plt.figure(figsize=(9.5, 5.2))
    for key_m, key_s, marker, name in [
        ("wick_median_s", "wick_std_s", "o", "Explicit Wick"),
        ("lu_naive_median_s", "lu_naive_std_s", "s", "LU-naive"),
        ("lu_opt_median_s", "lu_opt_std_s", "^", "LU-opt (online)"),
        ("method2024_median_s", "method2024_std_s", "D", "2024-MethodB (online)"),
    ]:
        _plot_series_with_mask(plt, x, [r[key_m] for r in results], [r[key_s] for r in results], marker, name)

    plt.xticks(x, labels, rotation=25)
    plt.ylabel("Median online execution time (s) ± std")
    plt.title(f"All-nuclei comparison ({op_mode} mode)")
    plt.yscale("log")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"all_nuclei_timing_{op_mode}.png", dpi=200)
    plt.close()

    plt.figure(figsize=(9.5, 5.2))
    width = 0.36
    plt.bar(x - width / 2, [r["logical_det_calls"] for r in results], width=width, label="Logical calls (2 K^2)")
    plt.bar(x + width / 2, [r["method2024_unique_dets"] for r in results], width=width, label="2024-MethodB minimal |zeta|")
    plt.xticks(x, labels, rotation=25)
    plt.ylabel("Determinant evaluations")
    plt.title(f"Minimal determinant count via Schwartz-Zippel ({op_mode} mode)")
    plt.yscale("log")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"all_nuclei_det_counts_{op_mode}.png", dpi=200)
    plt.close()


# A = 1..28绘图：与O(n_u^3 + n_d^3)多项式标度检验
def save_large_nuclei_plots(results, output_dir, op_mode, style_tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"{r['nucleus']}\n(A={r['A']})" for r in results]
    x = np.arange(len(labels))
    A_vals = [r["A"] for r in results]
    poly_ops = [r["nu3_plus_nd3"] for r in results]
#图一
    fig, ax1 = plt.subplots(figsize=(10.5, 5.4))
    for key_m, key_s, marker, name in [
        ("lu_naive_median_s", "lu_naive_std_s", "s", "LU-naive"),
        ("lu_opt_median_s", "lu_opt_std_s", "^", "LU-opt (online)"),
        ("method2024_median_s", "method2024_std_s", "D", "2024-MethodB (online)"),
    ]:
        pts = [(xi, r[key_m], r[key_s]) for xi, r in zip(x, results) if not np.isnan(r[key_m])]
        if pts:
            xs, ms, ss = zip(*pts)
            ax1.errorbar(xs, ms, yerr=_safe_log_errorbar(ms, ss), marker=marker, capsize=4, linewidth=2, label=name)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Median online execution time (s) ± std")
    ax1.set_yscale("log")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(loc="upper left")
    ax1.set_title(f"Large-nuclei scaling A=1..28 ({op_mode}/{style_tag})")

    ax2 = ax1.twinx()
    ax2.bar(x, [r["source_terms"] for r in results], width=0.35, alpha=0.2, color="gray", label="Operator terms K")
    ax2.set_ylabel("Operator terms K", color="gray")
    ax2.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(output_dir / f"large_nuclei_timing_{op_mode}_{style_tag}.png", dpi=200)
    plt.close()

    #图二
    plt.figure(figsize=(8.0, 5.2))
    t_per_det = [r["method2024_median_s"] / max(r["method2024_unique_dets"], 1) for r in results]
    plt.plot(poly_ops, t_per_det, marker="D", linewidth=2, label="2024-MethodB time / unique det")

    ref_x = np.array([poly_ops[-3], poly_ops[-1]], dtype=float)
    ref_y = (t_per_det[-1] / poly_ops[-1]) * ref_x
    plt.plot(ref_x, ref_y, linestyle="--", color="gray", label=r"Reference slope $\propto (n_u^3+n_d^3)$")

    for px, py, r in zip(poly_ops, t_per_det, results):
        plt.annotate(r["nucleus"], (px, py), textcoords="offset points", xytext=(4, 4), fontsize=8)

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"Flavor cubic work $n_u^3 + n_d^3$")
    plt.ylabel("Time per unique determinant (s)")
    plt.title(f"Polynomial scaling verification up to A={max(A_vals)} ({op_mode}/{style_tag})")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"large_nuclei_poly_scaling_{op_mode}_{style_tag}.png", dpi=200)
    plt.close()


def default_nucleus_label(A, Z):
    known = {
        (1, 0): "n", (1, 1): "p", (2, 1): "d",
        (3, 1): "3H", (3, 2): "3He", (4, 2): "4He",
        (5, 2): "5He", (5, 3): "5Li", (6, 3): "6Li",
        (7, 3): "7Li", (8, 4): "8Be", (12, 6): "12C",
        (16, 8): "16O", (20, 10): "20Ne", (24, 12): "24Mg",
        (28, 14): "28Si",
    }
    return known.get((A, Z), f"A{A}_Z{Z}")


def run_dirac_demo():
    print_dirac_table_summary()

    print("\n[Automatic Selection & Pauli Principle Verification]")
    scenarios = [
        ("Ground-state nucleon (P=+1, I=0, spin=0)", +1, 0, 0, "p"),
        ("Negative-parity nucleon N* (P=-1, I=0, spin=0)", -1, 0, 0, "p"),
        ("Spin-1 isovector diquark (P=+1, I=1, spin=1)", +1, 1, 1, "p"),
        ("Pauli test: u^T (C*gamma5) u in Delta++ [should vanish!]", +1, 0, 0, "delta"),
        ("Pauli test: u^T (C*gamma_i) u in Delta++ [should survive!]", +1, 1, 1, "delta"),
    ]
    for desc, tgt_p, iso, spn, kind in scenarios:
        entry = select_diquark_bilinear(tgt_p, iso, spn, "auto")
        monos = make_nucleon_monomials(kind, spin_gamma=0, site=0, n_spins=4, diquark_matrix=entry["diquark_matrix"])
        merged = defaultdict(complex)
        for coeff, quarks in monos:
            canon = canonicalize_grassmann_quarks(quarks)
            if canon is not None:
                u_t, d_t, gsgn = canon
                merged[(u_t, d_t)] += coeff * gsgn
        nonzero = sum(1 for v in merged.values() if abs(v) > 1e-13)
        print(f"  - {desc}\n"
              f"    => Selected: {entry['name']} ({entry['expr']}), diquark_P={entry['diquark_P']:+d}, "
              f"req_I={entry['required_isospin']} | raw={len(monos)}, surviving={nonzero}")

    print("\n[2411.08962 Eqs. (20)-(27) Single-Site Operator Term Counts Check]")
    for basis in ("dirac", "chiral"):
        counts = []
        for A, Z, name in [(1, 1, "p"), (2, 1, "2H"), (3, 2, "3He(J=0)"), (4, 2, "4He")]:
            terms = build_paper2024_operator_terms(A, Z, gamma_basis=basis, site=0)
            counts.append(f"{name}={len(terms)}")
        print(f"  basis={basis:6s} => " + ", ".join(counts))


def _format_summary_line(s):
    w_s = f"{s['wick_median_s']:.2e}" if not np.isnan(s["wick_median_s"]) else "skip"
    n_s = f"{s['lu_naive_median_s']:.2e}" if not np.isnan(s["lu_naive_median_s"]) else "skip"
    o_s = f"{s['lu_opt_median_s']:.2e}" if not np.isnan(s["lu_opt_median_s"]) else "skip"
    m_s = f"{s['method2024_median_s']:.2e}"
    sp_o = f"{s['opt_over_2024']:.1f}x" if not np.isnan(s["opt_over_2024"]) else "-"
    err_s = f"{s['err_2024_vs_ref']:.2e}" if not np.isnan(s["err_2024_vs_ref"]) else "n/a"
    return (f"K={s['source_terms']:4d} (pairs={s['term_pairs']:7d}) | "
            f"Wick={w_s:>8s} | naive={n_s:>8s} | opt={o_s:>8s} | "
            f"2024B={m_s:>8s} (pre={s['method2024_preproc_s']:.2e}s) | "
            f"opt/2024={sp_o:>6s} | zeta={s['method2024_unique_dets']}/{s['logical_det_calls']} "
            f"({s['method2024_reuse_factor']:.2f}x) | err={err_s}")


def run_all_nuclei(args, output_dir):
    results, raw_rows = [], []
    print(f"\n[Mode: all-nuclei | Operator: {args.operator_mode} ({args.qcd_style}) | Repeats: {args.repeats}]")
    print("=" * 120)

    for A in range(1, args.max_A + 1):
        for Z in range(0, A + 1):
            N, n_u, n_d = quark_numbers(A, Z)
            label = default_nucleus_label(A, Z)
            seed = args.seed + 100 * A + Z
            n_terms_arg = None if (args.operator_mode == "qcd" and args.full_qcd_terms) else args.terms

            problem = make_nucleus_problem(
                A=A, Z=Z, n_terms=n_terms_arg, seed=seed,
                operator_mode=args.operator_mode, qcd_style=args.qcd_style, gamma_basis=args.gamma_basis,
                extra_dim=args.extra_dim, qcd_sites=args.qcd_sites, qcd_spins=args.qcd_spins,
                target_parity=args.target_parity, diquark_isospin=args.diquark_isospin,
                diquark_spin=args.diquark_spin, bilinear_name=args.bilinear)
            pairs = len(problem["source_terms"]) * len(problem["sink_terms"])
            run_wick = (not args.skip_wick) and (max(n_u, n_d) <= args.max_n)
            run_naive = (not args.skip_naive) and (pairs <= args.max_naive_pairs)
            run_opt = (not args.skip_online_opt) and (pairs <= args.max_online_opt_pairs)

            summary, rows = benchmark_problem(
                problem, repeats=args.repeats,
                run_wick=run_wick, run_naive=run_naive, run_online_opt=run_opt,
                sz_trials=args.sz_trials, label=label)
            results.append(summary)
            raw_rows.extend(rows)
            print(f"{label:5s} | dim={summary['dimension']:2d} | " + _format_summary_line(summary))

    write_csv(output_dir / f"summary_all_nuclei_{args.operator_mode}.csv", results)
    write_csv(output_dir / f"raw_timings_all_nuclei_{args.operator_mode}.csv", raw_rows)
    save_all_nuclei_plots(results, output_dir, args.operator_mode)
    print("=" * 120)
    print(f"All outputs saved under: {output_dir.resolve()}")


def run_large_nuclei(args, output_dir):
    ladder = [
        (1, 1, "p"),
        (2, 1, "d"),
        (3, 2, "3He"),
        (4, 2, "4He"),
        (5, 3, "5Li"),
        (6, 3, "6Li"),
        (7, 3, "7Li"),
        (8, 4, "8Be"),
        (12, 6, "12C"),
        (16, 8, "16O"),
        (28, 14, "28Si"),
    ]
    ladder = [item for item in ladder if item[0] <= args.large_max_A]
    results, raw_rows = [], []

    style_tag = args.qcd_style if args.operator_mode == "qcd" else "random"
    print(f"\n[Mode: large-nuclei | Operator: {args.operator_mode} ({style_tag}) | "
          f"max_A={args.large_max_A} | Repeats: {args.repeats}]")
    print("=" * 125)

    for A, Z, name in ladder:
        N, n_u, n_d = quark_numbers(A, Z)
        seed = args.seed + 100 * A + Z
        if args.operator_mode == "qcd":
            n_terms_arg = None if args.full_qcd_terms else args.terms
        else:
            n_terms_arg = args.terms

        problem = make_nucleus_problem(
            A=A, Z=Z, n_terms=n_terms_arg, seed=seed,
            operator_mode=args.operator_mode, qcd_style=args.qcd_style, gamma_basis=args.gamma_basis,
            extra_dim=args.extra_dim, qcd_sites=args.qcd_sites, qcd_spins=args.qcd_spins,
            target_parity=args.target_parity, diquark_isospin=args.diquark_isospin,
            diquark_spin=args.diquark_spin, bilinear_name=args.bilinear)

        pairs = len(problem["source_terms"]) * len(problem["sink_terms"])
        run_wick = (not args.skip_wick) and (max(n_u, n_d) <= args.max_n)
        run_naive = (not args.skip_naive) and (pairs <= args.max_naive_pairs)
        run_opt = (not args.skip_online_opt) and (pairs <= args.max_online_opt_pairs)

        summary, rows = benchmark_problem(
            problem, repeats=args.repeats,
            run_wick=run_wick, run_naive=run_naive, run_online_opt=run_opt,
            sz_trials=args.sz_trials, label=name)
        results.append(summary)
        raw_rows.extend(rows)

        print(
            f"{name:5s} (A={A:2d}, nu={n_u:2d}, nd={n_d:2d}, dim={summary['dimension']:2d}) | "
            + _format_summary_line(summary)
            + f" | log10|C|={summary['log10_correlator_abs']:+.2f}"
        )

    write_csv(output_dir / f"summary_large_nuclei_{args.operator_mode}_{style_tag}.csv", results)
    write_csv(output_dir / f"raw_timings_large_nuclei_{args.operator_mode}_{style_tag}.csv", raw_rows)
    save_large_nuclei_plots(results, output_dir, args.operator_mode, style_tag)

    valid_errs = [r["err_2024_vs_ref"] for r in results if not np.isnan(r["err_2024_vs_ref"])]
    print("=" * 125)
    if valid_errs:
        print(f"Max relative error (2024-MethodB vs reference): {max(valid_errs):.3e}")
    print(f"All outputs saved under: {output_dir.resolve()}")


def run_scaling(args, output_dir):
    nuclei = [(1, 1, "p"), (2, 1, "d"), (3, 2, "3He")]
    if args.include_4he:
        nuclei.append((4, 2, "4He"))

    results, raw_rows = [], []
    K_max = max(args.k_values)

    print(f"\n[Mode: scaling | Operator: {args.operator_mode} ({args.qcd_style}/{args.gamma_basis}) | "
          f"K={args.k_values} | Repeats: {args.repeats}]")
    print("=" * 120)

    for A, Z, name in nuclei:
        N, n_u, n_d = quark_numbers(A, Z)
        seed = args.seed + 100 * A + Z

        base_problem = make_nucleus_problem(
            A=A, Z=Z, n_terms=(None if args.operator_mode == "qcd" else K_max), seed=seed,
            operator_mode=args.operator_mode, qcd_style=args.qcd_style, gamma_basis=args.gamma_basis,
            extra_dim=args.extra_dim, qcd_sites=args.qcd_sites, qcd_spins=args.qcd_spins,
            target_parity=args.target_parity, diquark_isospin=args.diquark_isospin,
            diquark_spin=args.diquark_spin, bilinear_name=args.bilinear)

        pool_size = min(len(base_problem["source_terms"]), len(base_problem["sink_terms"]))
        print(f"\nNucleus: {name} | (nu,nd)=({n_u},{n_d}) | bilinears={base_problem['selected_bilinears']} "
              f"| spins={base_problem['effective_spins']} | dim={base_problem['dimension']} | pool={pool_size}")

        k_list = list(args.k_values)
        if args.full_qcd_terms and args.operator_mode == "qcd" and pool_size not in k_list:
            k_list.append(pool_size)

        for K in k_list:
            if K > pool_size:
                print(f"  Skip K={K}: exceeds available pool size {pool_size}")
                continue

            test_problem = dict(base_problem)
            ref_count = pool_size if args.operator_mode == "qcd" else K_max
            test_problem["source_terms"] = select_operator_terms(base_problem["source_terms"], K, ref_count)
            test_problem["sink_terms"] = select_operator_terms(base_problem["sink_terms"], K, ref_count)

            pairs = K * K
            run_wick = (not args.skip_wick) and (max(n_u, n_d) <= args.max_n)
            run_naive = (not args.skip_naive) and (pairs <= args.max_naive_pairs)
            run_opt = (not args.skip_online_opt) and (pairs <= args.max_online_opt_pairs)

            summary, rows = benchmark_problem(
                test_problem, repeats=args.repeats,
                run_wick=run_wick, run_naive=run_naive, run_online_opt=run_opt,
                sz_trials=args.sz_trials, label=name)
            results.append(summary)
            raw_rows.extend(rows)
            print("  " + _format_summary_line(summary))

    if not results:
        raise RuntimeError("没有可执行的测试组合。")

    write_csv(output_dir / f"summary_scaling_{args.operator_mode}.csv", results)
    write_csv(output_dir / f"raw_timings_scaling_{args.operator_mode}.csv", raw_rows)
    save_scaling_plots(results, output_dir, [n[2] for n in nuclei], args.operator_mode)

    valid_errs = [r["err_2024_vs_ref"] for r in results if not np.isnan(r["err_2024_vs_ref"])]
    print("\n" + "=" * 120)
    if valid_errs:
        print(f"Max relative error (2024-MethodB vs reference): {max(valid_errs):.3e}")
    print(f"All outputs saved under: {output_dir.resolve()}")


def parse_args():
    parser = argparse.ArgumentParser(description="轻核与大质量核关联函数 Wick、LU 与 2024-MethodB 比较程序")

    parser.add_argument("--mode", choices=["all-nuclei", "scaling", "large-nuclei", "dirac-demo"], default="scaling")
    parser.add_argument("--operator-mode", choices=["random", "qcd"], default="random")
    parser.add_argument("--qcd-style", choices=["simple", "paper2024", "cluster"], default="simple",
                        help="simple=双线性表驱动; paper2024=2411.08962单点; cluster=alpha团簇+价核子(支持A<=28)")
    parser.add_argument("--gamma-basis", choices=["dirac", "chiral"], default="dirac")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--max-A", type=int, default=3)
    #最大质量控制
    parser.add_argument("--large-max-A", type=int, default=28,
                        help="large-nuclei 模式下测试的最大质量数（默认 28 即 28Si）")
    parser.add_argument("--terms", type=int, default=4)
    parser.add_argument("--k-values", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--max-n", type=int, default=5)
    parser.add_argument("--skip-wick", action="store_true")
    parser.add_argument("--skip-naive", action="store_true")
    parser.add_argument("--skip-online-opt", action="store_true")
    parser.add_argument("--max-naive-pairs", type=int, default=250000)
    parser.add_argument("--max-online-opt-pairs", type=int, default=1500000)
    parser.add_argument("--sz-trials", type=int, default=8)
    parser.add_argument("--include-4he", action="store_true")
    parser.add_argument("--extra-dim", type=int, default=2)
    parser.add_argument("--qcd-sites", type=int, default=2)
    parser.add_argument("--qcd-spins", type=int, choices=[2, 4], default=2)
    parser.add_argument("--full-qcd-terms", action="store_true")
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--show-dirac-table", action="store_true")
    parser.add_argument("--target-parity", type=int, choices=[1, -1], default=1)
    parser.add_argument("--diquark-isospin", type=int, choices=[0, 1], default=0)
    parser.add_argument("--diquark-spin", type=int, choices=[0, 1], default=0)
    parser.add_argument("--bilinear", type=str, default="auto",
                        choices=["auto", "S", "P", "V0", "Vi", "A0", "Ai", "T0i", "Tij"])
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "dirac-demo":
        run_dirac_demo()
        return
    if args.show_dirac_table:
        print_dirac_table_summary()
    if args.repeats < 1 or args.max_A < 1 or args.terms < 1:
        raise ValueError("repeats,max-A,terms须为正整数")

    if args.output_dir is None:
        tag = f"{args.mode}_{args.operator_mode}"
        if args.operator_mode == "qcd":
            tag += f"_{args.qcd_style}"
        output_dir = Path("outputs") / tag
    else:
        output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "all-nuclei":
        run_all_nuclei(args, output_dir)
    elif args.mode == "large-nuclei":
        run_large_nuclei(args, output_dir)
    else:
        run_scaling(args, output_dir)


if __name__ == "__main__":
    main()
