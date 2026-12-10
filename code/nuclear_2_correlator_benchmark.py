"""
nuclear_correlator_benchmark.py

轻核关联函数 Wick 收缩、LU-naive 与 LU-optimized（重复 determinant 识别与复用）比较程序。

新增特性：
- 完整 4 分量 Dirac 矩阵库 (gamma^mu, gamma_5, C, sigma^{mu nu})
- 导入 QFT 标准双线性算符表 (S, P, V0, Vi, A0, Ai, T0i, Tij)
- 自动推导双夸克宇称 P_diquark = -P_bilinear、转置对称性及同位旋泡利选择定则
- 支持按目标宇称 (--target-parity) 与双夸克量子数自动选择 Gamma，或手动指定 --bilinear
- 新增 --mode dirac-demo 展示表格推导与泡利阻塞检验 (如 u^T C*gamma5 u = 0)

传播子矩阵仍采用随机复矩阵作为合成模型（非真实格点 Dirac 算符逆 S = D^{-1}）。
"""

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


# ============================================================
# 1. 基础核素与颜色张量
# ============================================================

def quark_numbers(A, Z):
    """只考虑 u、d 两种味道。"""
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


LEVI_CIVITA_3 = tuple(
    (p, _permutation_sign_tuple(p))
    for p in itertools.permutations(range(3))
)


# ============================================================
# 2. 4分量 Dirac 矩阵库、双线性算符表导入与自动筛选
# ============================================================

def _build_dirac_matrices():
    """
    构造标准 Dirac (Pauli-Dirac) 表象下的 4x4 矩阵：
      gamma^0 = diag(I, -I), gamma^k = [[0, sigma_k], [-sigma_k, 0]]
      gamma_5 = i * gamma^0 gamma^1 gamma^2 gamma^3 = [[0, I], [I, 0]]
      C = i * gamma^2 gamma^0
    """
    I2 = np.eye(2, dtype=complex)
    Z2 = np.zeros((2, 2), dtype=complex)

    sigma1 = np.array([[0, 1], [1, 0]], dtype=complex)
    sigma2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sigma3 = np.array([[1, 0], [0, -1]], dtype=complex)
    pauli = (sigma1, sigma2, sigma3)

    gamma0 = np.block([[I2, Z2], [Z2, -I2]])
    gammas = [gamma0] + [np.block([[Z2, s], [-s, Z2]]) for s in pauli]
    gamma5 = 1j * (gammas[0] @ gammas[1] @ gammas[2] @ gammas[3])
    C_mat = 1j * (gammas[2] @ gammas[0])
    I4 = np.eye(4, dtype=complex)

    def sigma_mn(mu, nu):
        return 0.5j * (gammas[mu] @ gammas[nu] - gammas[nu] @ gammas[mu])

    return I4, gammas, gamma5, C_mat, sigma_mn


I4, GAMMAS, GAMMA5, C_MATRIX, sigma_mn = _build_dirac_matrices()
GAMMA0 = GAMMAS[0]

# 直接导入图片中的 8 行双线性算符表格（空间指标代表元取 i=3, ij=12）
RAW_BILINEAR_TABLE = [
    {"name": "S",   "expr": "psi_bar * psi",            "matrix": I4,                  "C": +1, "P": +1, "T": +1, "CPT": +1, "spin": 0},
    {"name": "P",   "expr": "psi_bar * i*gamma5 * psi", "matrix": 1j * GAMMA5,         "C": +1, "P": -1, "T": -1, "CPT": +1, "spin": 0},
    {"name": "V0",  "expr": "psi_bar * gamma^0 * psi",  "matrix": GAMMAS[0],           "C": -1, "P": +1, "T": +1, "CPT": -1, "spin": 0},
    {"name": "Vi",  "expr": "psi_bar * gamma^i * psi",  "matrix": GAMMAS[3],           "C": -1, "P": -1, "T": -1, "CPT": -1, "spin": 1},
    {"name": "A0",  "expr": "psi_bar * g0*g5 * psi",    "matrix": GAMMAS[0] @ GAMMA5,  "C": +1, "P": -1, "T": +1, "CPT": -1, "spin": 0},
    {"name": "Ai",  "expr": "psi_bar * gi*g5 * psi",    "matrix": GAMMAS[3] @ GAMMA5,  "C": +1, "P": +1, "T": -1, "CPT": -1, "spin": 1},
    {"name": "T0i", "expr": "psi_bar * sigma^0i * psi", "matrix": sigma_mn(0, 3),      "C": -1, "P": -1, "T": +1, "CPT": +1, "spin": 1},
    {"name": "Tij", "expr": "psi_bar * sigma^ij * psi", "matrix": sigma_mn(1, 2),      "C": -1, "P": +1, "T": -1, "CPT": +1, "spin": 1},
]


def build_analyzed_bilinear_table():
    """
    通过实际 4x4 矩阵运算验证表格中的介子宇称 P，并自动推导出：
      - 双夸克 q^T (C*Gamma) q 的宇称 diquark_P
      - 矩阵 (C*Gamma) 的转置对称性 spin_symmetry (+1对称 / -1反对称)
      - 泡利原理允许的双夸克同位旋 required_isospin (1=对称uu/ud+du, 0=反对称ud-du)
      - 上二分量(非相对论极限)是否非零 upper_2x2_nonzero
    """
    table = {}
    for row in RAW_BILINEAR_TABLE:
        Gamma = row["matrix"]

        # 1. 验证介子双线性算符宇称：gamma^0 Gamma gamma^0 = (+/-) Gamma
        p_check = GAMMA0 @ Gamma @ GAMMA0
        if np.allclose(p_check, Gamma):
            verified_meson_P = +1
        elif np.allclose(p_check, -Gamma):
            verified_meson_P = -1
        else:
            raise RuntimeError(f"{row['name']} 不是宇称本征算符")

        if verified_meson_P != row["P"]:
            raise AssertionError(f"{row['name']} 宇称与导入表格不一致")

        # 2. 构造双夸克矩阵 C*Gamma 并计算其在 P 下的符号: (gamma^0)^T (C Gamma) gamma^0
        dq_mat = C_MATRIX @ Gamma
        dq_p_check = GAMMA0.T @ dq_mat @ GAMMA0
        if np.allclose(dq_p_check, dq_mat):
            diquark_P = +1
        elif np.allclose(dq_p_check, -dq_mat):
            diquark_P = -1
        else:
            raise RuntimeError(f"{row['name']} 双夸克矩阵不是宇称本征态")

        # 3. 检查转置对称性 (C*Gamma)^T = (+/-) C*Gamma
        if np.allclose(dq_mat.T, dq_mat):
            spin_sym = +1
            req_isospin = 1  # 色反对称 * 费米子反对称 * 自旋对称 => 味对称 (I=1)
        elif np.allclose(dq_mat.T, -dq_mat):
            spin_sym = -1
            req_isospin = 0  # 色反对称 * 费米子反对称 * 自旋反对称 => 味反对称 (I=0)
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


def select_diquark_bilinear(
    target_parity=+1,
    diquark_isospin=0,
    diquark_spin=0,
    bilinear_name="auto",
):
    """
    根据目标物理属性自动从导入表中挑选合法的双线性算符，或检索指定算符。
    """
    if bilinear_name != "auto":
        if bilinear_name not in DIRAC_BILINEAR_TABLE:
            raise ValueError(
                f"未知双线性算符 {bilinear_name}，可选：{list(DIRAC_BILINEAR_TABLE.keys())}"
            )
        return DIRAC_BILINEAR_TABLE[bilinear_name]

    # 优先按照典型格点 QCD 习惯排序候选
    priority = ["P", "S", "Vi", "Tij", "A0", "Ai", "V0", "T0i"]
    candidates = [
        DIRAC_BILINEAR_TABLE[name]
        for name in priority
        if (
            DIRAC_BILINEAR_TABLE[name]["diquark_P"] == target_parity
            and DIRAC_BILINEAR_TABLE[name]["required_isospin"] == diquark_isospin
            and DIRAC_BILINEAR_TABLE[name]["spin"] == diquark_spin
        )
    ]
    if not candidates:
        raise ValueError(
            f"表格中没有同时满足 diquark_P={target_parity}, "
            f"isospin={diquark_isospin}, spin={diquark_spin} 的算符。"
        )
    return candidates[0]


def print_dirac_table_summary():
    print("\nImported Dirac Bilinear Table & Derived Diquark Properties")
    print("=" * 98)
    print(
        f"{'Name':4s} | {'Bilinear':24s} | {'Meson(C,P,T)':12s} | "
        f"{'Diquark P':9s} | {'(C*G)^T':8s} | {'Req I':5s} | {'2-spinor?':9s}"
    )
    print("-" * 98)
    for name, e in DIRAC_BILINEAR_TABLE.items():
        cpt = f"({e['C']:+d},{e['P']:+d},{e['T']:+d})"
        sym_str = "Sym(+1)" if e["spin_symmetry"] == 1 else "Anti(-1)"
        u2_str = "Yes" if e["upper_2x2_nonzero"] else "No (need 4)"
        print(
            f"{name:4s} | {e['expr']:24s} | {cpt:12s} | "
            f"{e['diquark_P']:+9d} | {sym_str:8s} | I={e['required_isospin']:<3d} | {u2_str:9s}"
        )
    print("=" * 98)


# ============================================================
# 3. 随机传播子矩阵
# ============================================================

def make_random_propagators(dimension, rng):
    """
    生成随机复传播子矩阵。
    真实格点 QCD 中应为 S = D^{-1}；此处用随机复高斯矩阵代替。
    """
    scale = np.sqrt(2.0 * dimension)
    Su = (
        rng.normal(size=(dimension, dimension))
        + 1j * rng.normal(size=(dimension, dimension))
    ) / scale
    Sd = (
        rng.normal(size=(dimension, dimension))
        + 1j * rng.normal(size=(dimension, dimension))
    ) / scale
    return {"u": Su, "d": Sd}


# ============================================================
# 4A. 算符构造模式 1：随机算符项
# ============================================================

def make_random_operator_terms(n_u, n_d, dimension, n_terms, rng):
    if dimension < max(n_u, n_d):
        raise ValueError("传播子矩阵维度不足。")

    terms = []
    norm = np.sqrt(2.0 * n_terms)
    for _ in range(n_terms):
        u_indices = tuple(int(x) for x in rng.choice(dimension, size=n_u, replace=False))
        d_indices = tuple(int(x) for x in rng.choice(dimension, size=n_d, replace=False))
        coefficient = (rng.normal() + 1j * rng.normal()) / norm
        terms.append({
            "u": u_indices,
            "d": d_indices,
            "coefficient": complex(coefficient),
        })
    return terms


# ============================================================
# 4B. 算符构造模式 2：基于 Dirac 表驱动的 QCD 插值算符构造
# ============================================================

def qcd_flat_index(site, spin, color, n_spins):
    """将 (site, spin, color) 复合指标映射为传播子矩阵的一维下标。"""
    return (site * n_spins + spin) * 3 + color


def make_nucleon_monomials(kind, spin_gamma, site, n_spins, diquark_matrix):
    """
    使用自动挑选出的 4x4 双夸克矩阵 M_dq = C * Gamma 构造单个重子的夸克级单项式：
      kind="p"     : eps_{abc} (u_a^T M_dq d_b) u_{c, spin_gamma}
      kind="n"     : eps_{abc} (d_a^T M_dq u_b) d_{c, spin_gamma}
      kind="delta" : eps_{abc} (u_a^T M_dq u_b) u_{c, spin_gamma}  (用于同味泡利测试)
    """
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
            monomials.append((
                complex(eps_sign * dq_val),
                ((f1, idx1), (f2, idx2), (f3, idx3)),
            ))
    return monomials


def canonicalize_grassmann_quarks(quarks):
    """
    Grassmann 反对易重排：所有 u 升序在前，所有 d 升序在后；同指标直接因泡利阻塞返回 None。
    """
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
            return [
                (1.0 / np.sqrt(2.0), [("p", 0, 0), ("n", 0, 1)]),
                (-1.0 / np.sqrt(2.0), [("n", 0, 0), ("p", 0, 1)]),
            ]
        return [(1.0, [("p", 0, 0), ("n", 0, 0)])]

    if A == 3 and Z == 2:
        if n_sites >= 2:
            s2 = 2 if n_sites >= 3 else 0
            return [
                (1.0 / np.sqrt(2.0), [("p", 0, 0), ("p", 1, 1), ("n", 0, s2)]),
                (-1.0 / np.sqrt(2.0), [("p", 1, 0), ("p", 0, 1), ("n", 0, s2)]),
            ]
        return [(1.0, [("p", 0, 0), ("p", 1, 0), ("n", 0, 0)])]

    if A == 3 and Z == 1:
        if n_sites >= 2:
            s2 = 2 if n_sites >= 3 else 0
            return [
                (1.0 / np.sqrt(2.0), [("n", 0, 0), ("n", 1, 1), ("p", 0, s2)]),
                (-1.0 / np.sqrt(2.0), [("n", 1, 0), ("n", 0, 1), ("p", 0, s2)]),
            ]
        return [(1.0, [("n", 0, 0), ("n", 1, 0), ("p", 0, 0)])]

    if A == 4 and Z == 2:
        return [(
            1.0,
            [
                ("p", 0, 0),
                ("p", 1, 1 % n_sites),
                ("n", 0, 0),
                ("n", 1, 1 % n_sites),
            ],
        )]

    nucleons = []
    for i in range(Z):
        nucleons.append(("p", i % 2, (i // 2) % n_sites))
    for j in range(N):
        nucleons.append(("n", j % 2, (j // 2) % n_sites))
    return [(1.0, nucleons)]


def build_qcd_operator_terms(
    A,
    Z,
    n_sites,
    n_spins,
    rng,
    diquark_matrices,
    smearing_phase=False,
):
    """
    diquark_matrices:
      长度为 A 的列表（或单一矩阵），指定核中第 k 个核子使用的双夸克矩阵 C*Gamma。
    """
    spec = build_qcd_nuclear_spec(A, Z, n_sites)
    merged = defaultdict(complex)

    for weight, nucleon_list in spec:
        local_weight = complex(weight)
        if smearing_phase:
            local_weight *= (rng.normal() + 1j * rng.normal()) / np.sqrt(2.0)

        nucleon_monomial_lists = []
        for idx_nuc, (kind, spin_g, site) in enumerate(nucleon_list):
            dq_mat = (
                diquark_matrices[idx_nuc]
                if isinstance(diquark_matrices, (list, tuple))
                else diquark_matrices
            )
            nucleon_monomial_lists.append(
                make_nucleon_monomials(kind, spin_g, site, n_spins, dq_mat)
            )

        for combo in itertools.product(*nucleon_monomial_lists):
            coeff = local_weight
            quarks = []
            for c_sub, q_sub in combo:
                coeff *= c_sub
                quarks.extend(q_sub)

            canon = canonicalize_grassmann_quarks(quarks)
            if canon is None:
                continue
            u_tuple, d_tuple, g_sign = canon
            merged[(u_tuple, d_tuple)] += coeff * g_sign

    terms = []
    for (u_tuple, d_tuple), coeff in merged.items():
        if abs(coeff) > 1e-13:
            terms.append({
                "u": u_tuple,
                "d": d_tuple,
                "coefficient": complex(coeff),
            })

    if not terms:
        raise RuntimeError(f"A={A}, Z={Z} 在当前 QCD 参数与双线性算符下所有项均因泡利原理消去。")

    norm = np.sqrt(sum(abs(t["coefficient"]) ** 2 for t in terms))
    for t in terms:
        t["coefficient"] /= norm

    return terms


def select_operator_terms(terms, K, reference_count=None):
    if K > len(terms):
        raise ValueError(f"请求 K={K} 超过了已有算符项数 {len(terms)}。")
    if reference_count is None:
        reference_count = len(terms)
    scale = np.sqrt(reference_count / K)
    return [
        {
            "u": term["u"],
            "d": term["d"],
            "coefficient": term["coefficient"] * scale,
        }
        for term in terms[:K]
    ]


# ============================================================
# 5. 三种关联函数收缩算法
# ============================================================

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

    Su = propagators["u"]
    Sd = propagators["d"]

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
    Su = propagators["u"]
    Sd = propagators["d"]

    for sink in sink_terms:
        for source in source_terms:
            coefficient = np.conj(sink["coefficient"]) * source["coefficient"]
            Mu = build_flavor_matrix(Su, sink["u"], source["u"])
            Md = build_flavor_matrix(Sd, sink["d"], source["d"])
            C += coefficient * lu_determinant(Mu) * lu_determinant(Md)
            determinant_calls += 2
            pair_count += 1

    return {
        "correlator": C,
        "pair_count": pair_count,
        "determinant_calls": determinant_calls,
    }


def correlator_lu_optimized(source_terms, sink_terms, propagators):
    Su = propagators["u"]
    Sd = propagators["d"]

    sink_canon = [
        (
            np.conj(term["coefficient"]),
            *canonicalize_indices(term["u"]),
            *canonicalize_indices(term["d"]),
        )
        for term in sink_terms
    ]
    source_canon = [
        (
            term["coefficient"],
            *canonicalize_indices(term["u"]),
            *canonicalize_indices(term["d"]),
        )
        for term in source_terms
    ]

    cache_u = {}
    cache_d = {}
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

    unique_u = len(cache_u)
    unique_d = len(cache_d)
    unique_total = unique_u + unique_d
    logical_calls = 2 * pair_count

    return {
        "correlator": C,
        "pair_count": pair_count,
        "logical_determinant_calls": logical_calls,
        "unique_u_determinants": unique_u,
        "unique_d_determinants": unique_d,
        "unique_determinants": unique_total,
        "cache_hits": logical_calls - unique_total,
        "reuse_factor": logical_calls / max(unique_total, 1),
    }


# ============================================================
# 6. 测试问题构造（整合自动双线性算符选择）
# ============================================================

def resolve_qcd_diquarks(A, target_parity, diquark_isospin, diquark_spin, bilinear_name, requested_spins):
    """
    根据目标宇称和量子数从 Dirac 表自动选择 C*Gamma；
    若选中的算符在 2 分量上块全零（如 S, V0, Ai, Tij），自动升级为 4 分量 Dirac 空间。
    """
    pos_entry = select_diquark_bilinear(
        target_parity=+1,
        diquark_isospin=diquark_isospin,
        diquark_spin=diquark_spin,
        bilinear_name="auto" if bilinear_name == "auto" else bilinear_name,
    )
    target_entry = select_diquark_bilinear(
        target_parity=target_parity,
        diquark_isospin=diquark_isospin,
        diquark_spin=diquark_spin,
        bilinear_name=bilinear_name,
    )

    if bilinear_name != "auto":
        entries = [target_entry] * A
    else:
        # 总宇称 P = target_parity: 第一个核子带 target_parity，其余 A-1 个取正宇称
        entries = [target_entry] + [pos_entry] * (A - 1)

    effective_spins = requested_spins
    if effective_spins == 2 and any(not e["upper_2x2_nonzero"] for e in entries):
        effective_spins = 4

    return entries, effective_spins


def make_nucleus_problem(
    A,
    Z,
    n_terms,
    seed,
    operator_mode="random",
    extra_dim=2,
    qcd_sites=2,
    qcd_spins=2,
    target_parity=+1,
    diquark_isospin=0,
    diquark_spin=0,
    bilinear_name="auto",
    shuffle_qcd_pool=True,
):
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
        entries, effective_spins = resolve_qcd_diquarks(
            A, target_parity, diquark_isospin, diquark_spin, bilinear_name, qcd_spins
        )
        selected_bilinears = [e["name"] for e in entries]
        dq_mats = [e["diquark_matrix"] for e in entries]

        effective_sites = max(qcd_sites, math.ceil(max(Z, N) / 2))
        cap_per_site = 6 if effective_spins == 2 else 12
        effective_sites = max(effective_sites, math.ceil(max(n_u, n_d) / cap_per_site))

        dimension = effective_sites * effective_spins * 3
        propagators = make_random_propagators(dimension, rng)

        source_pool = build_qcd_operator_terms(
            A, Z, effective_sites, effective_spins, rng, dq_mats, smearing_phase=False
        )
        sink_pool = build_qcd_operator_terms(
            A, Z, effective_sites, effective_spins, rng, dq_mats, smearing_phase=True
        )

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
        "A": A,
        "Z": Z,
        "N": N,
        "n_u": n_u,
        "n_d": n_d,
        "dimension": dimension,
        "operator_mode": operator_mode,
        "effective_spins": effective_spins,
        "selected_bilinears": "+".join(selected_bilinears) if selected_bilinears else "random",
        "source_terms": source_terms,
        "sink_terms": sink_terms,
        "propagators": propagators,
    }


# ============================================================
# 7. 计时统计与画图
# ============================================================

def summarize_stats(values):
    if not values:
        return np.nan, np.nan, np.nan
    arr = np.asarray(values, dtype=float)
    return float(np.median(arr)), float(np.mean(arr)), float(np.std(arr, ddof=1 if len(arr) > 1 else 0))


def benchmark_problem(problem, repeats, run_wick=True, label=""):
    source_terms = problem["source_terms"]
    sink_terms = problem["sink_terms"]
    propagators = problem["propagators"]

    wick_times, lu_naive_times, lu_opt_times = [], [], []
    raw_rows = []
    wick_res = lu_naive_res = lu_opt_res = None

    _ = correlator_lu_naive(source_terms[:1], sink_terms[:1], propagators)
    _ = correlator_lu_optimized(source_terms[:1], sink_terms[:1], propagators)

    for rep in range(repeats):
        t_wick = np.nan
        if run_wick:
            t0 = time.perf_counter()
            wick_res = correlator_wick(source_terms, sink_terms, propagators)
            t_wick = time.perf_counter() - t0
            wick_times.append(t_wick)

        t0 = time.perf_counter()
        lu_naive_res = correlator_lu_naive(source_terms, sink_terms, propagators)
        t_naive = time.perf_counter() - t0
        lu_naive_times.append(t_naive)

        t0 = time.perf_counter()
        lu_opt_res = correlator_lu_optimized(source_terms, sink_terms, propagators)
        t_opt = time.perf_counter() - t0
        lu_opt_times.append(t_opt)

        raw_rows.append({
            "nucleus": label,
            "A": problem["A"],
            "Z": problem["Z"],
            "operator_mode": problem["operator_mode"],
            "bilinears": problem["selected_bilinears"],
            "K_source": len(source_terms),
            "K_sink": len(sink_terms),
            "repeat_index": rep,
            "wick_time_seconds": t_wick,
            "lu_naive_time_seconds": t_naive,
            "lu_opt_time_seconds": t_opt,
        })

    C_naive = lu_naive_res["correlator"]
    C_opt = lu_opt_res["correlator"]
    err_opt_vs_naive = abs(C_opt - C_naive) / max(abs(C_naive), 1e-14)

    if run_wick:
        C_wick = wick_res["correlator"]
        err_naive_vs_wick = abs(C_naive - C_wick) / max(abs(C_wick), 1e-14)
        err_opt_vs_wick = abs(C_opt - C_wick) / max(abs(C_wick), 1e-14)
        wick_med, wick_mean, wick_std = summarize_stats(wick_times)
    else:
        err_naive_vs_wick = err_opt_vs_wick = np.nan
        wick_med = wick_mean = wick_std = np.nan

    naive_med, naive_mean, naive_std = summarize_stats(lu_naive_times)
    opt_med, opt_mean, opt_std = summarize_stats(lu_opt_times)

    n_u, n_d = problem["n_u"], problem["n_d"]
    pair_count = len(source_terms) * len(sink_terms)
    perms_per_pair = math.factorial(n_u) * math.factorial(n_d)

    summary = {
        "nucleus": label,
        "operator_mode": problem["operator_mode"],
        "bilinears": problem["selected_bilinears"],
        "spins_used": problem["effective_spins"],
        "A": problem["A"],
        "Z": problem["Z"],
        "N": problem["N"],
        "n_u": n_u,
        "n_d": n_d,
        "dimension": problem["dimension"],
        "source_terms": len(source_terms),
        "sink_terms": len(sink_terms),
        "term_pairs": pair_count,
        "permutations_per_pair": perms_per_pair,
        "total_expected_permutations": pair_count * perms_per_pair,
        "repeats": repeats,
        "wick_median_s": wick_med,
        "wick_mean_s": wick_mean,
        "wick_std_s": wick_std,
        "lu_naive_median_s": naive_med,
        "lu_naive_mean_s": naive_mean,
        "lu_naive_std_s": naive_std,
        "lu_opt_median_s": opt_med,
        "lu_opt_mean_s": opt_mean,
        "lu_opt_std_s": opt_std,
        "wick_time_per_pair_s": (wick_med / pair_count) if run_wick else np.nan,
        "lu_naive_time_per_pair_s": naive_med / pair_count,
        "lu_opt_time_per_pair_s": opt_med / pair_count,
        "wick_over_lu_naive": (wick_med / max(naive_med, 1e-15)) if run_wick else np.nan,
        "wick_over_lu_opt": (wick_med / max(opt_med, 1e-15)) if run_wick else np.nan,
        "lu_naive_over_lu_opt": naive_med / max(opt_med, 1e-15),
        "lu_naive_det_calls": lu_naive_res["determinant_calls"],
        "lu_opt_unique_u_dets": lu_opt_res["unique_u_determinants"],
        "lu_opt_unique_d_dets": lu_opt_res["unique_d_determinants"],
        "lu_opt_unique_dets": lu_opt_res["unique_determinants"],
        "lu_opt_cache_hits": lu_opt_res["cache_hits"],
        "lu_opt_reuse_factor": lu_opt_res["reuse_factor"],
        "err_lu_naive_vs_wick": err_naive_vs_wick,
        "err_lu_opt_vs_wick": err_opt_vs_wick,
        "err_lu_opt_vs_naive": err_opt_vs_naive,
        "correlator_abs": abs(C_opt),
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
    lower = np.minimum(std, 0.90 * med)
    return [lower, std]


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
        has_wick = all(not np.isnan(r["wick_median_s"]) for r in subset)
        use_log_x = max(K) >= 32

        plt.figure(figsize=(7.5, 5.2))
        if has_wick:
            w_med = [r["wick_median_s"] for r in subset]
            w_std = [r["wick_std_s"] for r in subset]
            plt.errorbar(K, w_med, yerr=_safe_log_errorbar(w_med, w_std),
                         marker="o", capsize=4, linewidth=2, label="Explicit Wick")

        n_med = [r["lu_naive_median_s"] for r in subset]
        n_std = [r["lu_naive_std_s"] for r in subset]
        plt.errorbar(K, n_med, yerr=_safe_log_errorbar(n_med, n_std),
                     marker="s", capsize=4, linewidth=2, label="LU-naive")

        o_med = [r["lu_opt_median_s"] for r in subset]
        o_std = [r["lu_opt_std_s"] for r in subset]
        plt.errorbar(K, o_med, yerr=_safe_log_errorbar(o_med, o_std),
                     marker="^", capsize=4, linewidth=2, label="LU-optimized (cached)")

        plt.xlabel("Number of source/sink operator terms K")
        plt.ylabel("Median execution time (s) ± std")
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

        plt.figure(figsize=(7.5, 5.2))
        if has_wick:
            plt.plot(K, [r["wick_time_per_pair_s"] for r in subset],
                     marker="o", linewidth=2, label="Explicit Wick / pair")
        plt.plot(K, [r["lu_naive_time_per_pair_s"] for r in subset],
                 marker="s", linewidth=2, label="LU-naive / pair")
        plt.plot(K, [r["lu_opt_time_per_pair_s"] for r in subset],
                 marker="^", linewidth=2, label="LU-optimized / pair")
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

    plt.figure(figsize=(7.5, 5.2))
    all_K = sorted({r["source_terms"] for r in results})
    for name in nuclei_names:
        subset = [r for r in results if r["nucleus"] == name]
        if not subset:
            continue
        subset.sort(key=lambda r: r["source_terms"])
        K = [r["source_terms"] for r in subset]
        plt.plot(K, [r["lu_naive_over_lu_opt"] for r in subset],
                 marker="o", linewidth=2, label=f"{name} speedup (naive/opt)")
        plt.plot(K, [r["lu_opt_reuse_factor"] for r in subset],
                 marker="x", linestyle="--", linewidth=1.6, label=f"{name} det reuse factor")
    plt.axhline(1.0, linestyle=":", color="gray")
    if max(all_K) >= 32:
        plt.xscale("log")
    plt.xlabel("Number of source/sink operator terms K")
    plt.ylabel("Ratio")
    plt.title(f"LU-optimized speedup & determinant reuse ({op_mode} mode)")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"lu_opt_speedup_reuse_{op_mode}.png", dpi=200)
    plt.close()


def save_all_nuclei_plots(results, output_dir, op_mode):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [r["nucleus"] for r in results]
    x = np.arange(len(labels))
    has_wick = all(not np.isnan(r["wick_median_s"]) for r in results)

    plt.figure(figsize=(9, 5.2))
    if has_wick:
        w_med = [r["wick_median_s"] for r in results]
        w_std = [r["wick_std_s"] for r in results]
        plt.errorbar(x, w_med, yerr=_safe_log_errorbar(w_med, w_std),
                     marker="o", capsize=4, linewidth=2, label="Explicit Wick")

    n_med = [r["lu_naive_median_s"] for r in results]
    n_std = [r["lu_naive_std_s"] for r in results]
    plt.errorbar(x, n_med, yerr=_safe_log_errorbar(n_med, n_std),
                 marker="s", capsize=4, linewidth=2, label="LU-naive")

    o_med = [r["lu_opt_median_s"] for r in results]
    o_std = [r["lu_opt_std_s"] for r in results]
    plt.errorbar(x, o_med, yerr=_safe_log_errorbar(o_med, o_std),
                 marker="^", capsize=4, linewidth=2, label="LU-optimized")

    plt.xticks(x, labels, rotation=25)
    plt.ylabel("Median execution time (s) ± std")
    plt.title(f"All-nuclei comparison ({op_mode} mode)")
    plt.yscale("log")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"all_nuclei_timing_{op_mode}.png", dpi=200)
    plt.close()

    plt.figure(figsize=(9, 5.2))
    width = 0.36
    plt.bar(x - width / 2, [r["lu_naive_det_calls"] for r in results], width=width, label="LU-naive calls (2 K^2)")
    plt.bar(x + width / 2, [r["lu_opt_unique_dets"] for r in results], width=width, label="LU-optimized unique dets")
    plt.xticks(x, labels, rotation=25)
    plt.ylabel("Determinant evaluations")
    plt.title(f"Determinant deduplication across nuclei ({op_mode} mode)")
    plt.yscale("log")
    plt.grid(True, which="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"all_nuclei_det_counts_{op_mode}.png", dpi=200)
    plt.close()


# ============================================================
# 8. 实验调度与 dirac-demo 演示模式
# ============================================================

def default_nucleus_label(A, Z):
    known = {(1, 0): "n", (1, 1): "p", (2, 1): "d", (3, 1): "3H", (3, 2): "3He", (4, 2): "4He"}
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
        print(
            f"  - {desc}\n"
            f"    => Selected: {entry['name']} ({entry['expr']}), "
            f"diquark_P={entry['diquark_P']:+d}, req_I={entry['required_isospin']} | "
            f"raw_monomials={len(monos)}, surviving_terms={nonzero}"
        )


def run_all_nuclei(args, output_dir):
    results, raw_rows = [], []
    print(
        f"\n[Mode: all-nuclei | Operator: {args.operator_mode} | "
        f"Bilinear: {args.bilinear} (target_P={args.target_parity:+d}) | Repeats: {args.repeats}]"
    )
    print("=" * 105)

    for A in range(1, args.max_A + 1):
        for Z in range(0, A + 1):
            N, n_u, n_d = quark_numbers(A, Z)
            label = default_nucleus_label(A, Z)
            run_wick = (not args.skip_wick) and (max(n_u, n_d) <= args.max_n)
            seed = args.seed + 100 * A + Z
            n_terms_arg = None if (args.operator_mode == "qcd" and args.full_qcd_terms) else args.terms

            problem = make_nucleus_problem(
                A=A, Z=Z, n_terms=n_terms_arg, seed=seed,
                operator_mode=args.operator_mode, extra_dim=args.extra_dim,
                qcd_sites=args.qcd_sites, qcd_spins=args.qcd_spins,
                target_parity=args.target_parity, diquark_isospin=args.diquark_isospin,
                diquark_spin=args.diquark_spin, bilinear_name=args.bilinear,
            )
            summary, rows = benchmark_problem(problem, repeats=args.repeats, run_wick=run_wick, label=label)
            results.append(summary)
            raw_rows.extend(rows)

            wick_str = f"{summary['wick_median_s']:.3e}s" if run_wick else "skipped"
            print(
                f"{label:6s} | [{summary['bilinears']:10s} sp={summary['spins_used']}] | "
                f"dim={summary['dimension']:2d} | K={summary['source_terms']:3d} | "
                f"Wick={wick_str:>10s} | LU-naive={summary['lu_naive_median_s']:.3e}s | "
                f"LU-opt={summary['lu_opt_median_s']:.3e}s | "
                f"dets={summary['lu_opt_unique_dets']}/{summary['lu_naive_det_calls']} "
                f"({summary['lu_opt_reuse_factor']:.2f}x) | err={summary['err_lu_opt_vs_naive']:.2e}"
            )

    write_csv(output_dir / f"summary_all_nuclei_{args.operator_mode}.csv", results)
    write_csv(output_dir / f"raw_timings_all_nuclei_{args.operator_mode}.csv", raw_rows)
    save_all_nuclei_plots(results, output_dir, args.operator_mode)

    print("=" * 105)
    print(f"Max relative error (LU-optimized vs LU-naive): {max(r['err_lu_opt_vs_naive'] for r in results):.3e}")
    print(f"All outputs saved under: {output_dir.resolve()}")


def run_scaling(args, output_dir):
    nuclei = [(1, 1, "p"), (2, 1, "d"), (3, 2, "3He")]
    if args.include_4he:
        nuclei.append((4, 2, "4He"))

    results, raw_rows = [], []
    K_max = max(args.k_values)

    print(
        f"\n[Mode: scaling | Operator: {args.operator_mode} | "
        f"Bilinear: {args.bilinear} (target_P={args.target_parity:+d}) | K={args.k_values} | Repeats: {args.repeats}]"
    )
    print("=" * 105)

    for A, Z, name in nuclei:
        N, n_u, n_d = quark_numbers(A, Z)
        run_wick = (not args.skip_wick) and (max(n_u, n_d) <= args.max_n)
        seed = args.seed + 100 * A + Z

        base_problem = make_nucleus_problem(
            A=A, Z=Z, n_terms=(None if args.operator_mode == "qcd" else K_max), seed=seed,
            operator_mode=args.operator_mode, extra_dim=args.extra_dim,
            qcd_sites=args.qcd_sites, qcd_spins=args.qcd_spins,
            target_parity=args.target_parity, diquark_isospin=args.diquark_isospin,
            diquark_spin=args.diquark_spin, bilinear_name=args.bilinear,
        )

        pool_size = min(len(base_problem["source_terms"]), len(base_problem["sink_terms"]))
        print(
            f"\nNucleus: {name} | (nu,nd)=({n_u},{n_d}) | bilinears={base_problem['selected_bilinears']} "
            f"| spins={base_problem['effective_spins']} | dim={base_problem['dimension']} "
            f"| pool={pool_size} | run_wick={run_wick}"
        )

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

            summary, rows = benchmark_problem(test_problem, repeats=args.repeats, run_wick=run_wick, label=name)
            results.append(summary)
            raw_rows.extend(rows)

            wick_str = f"{summary['wick_median_s']:.3e}s" if run_wick else "skipped"
            print(
                f"  K={K:3d} (pairs={K*K:6d}) | Wick={wick_str:>10s} | "
                f"LU-naive={summary['lu_naive_median_s']:.3e}s | LU-opt={summary['lu_opt_median_s']:.3e}s | "
                f"naive/opt={summary['lu_naive_over_lu_opt']:.2f}x | "
                f"dets={summary['lu_opt_unique_dets']}/{summary['lu_naive_det_calls']} "
                f"(reuse={summary['lu_opt_reuse_factor']:.2f}x) | err={summary['err_lu_opt_vs_naive']:.2e}"
            )

    if not results:
        raise RuntimeError("没有可执行的测试组合。")

    write_csv(output_dir / f"summary_scaling_{args.operator_mode}.csv", results)
    write_csv(output_dir / f"raw_timings_scaling_{args.operator_mode}.csv", raw_rows)
    save_scaling_plots(results, output_dir, [n[2] for n in nuclei], args.operator_mode)

    print("\n" + "=" * 105)
    print(f"Max relative error (LU-optimized vs LU-naive): {max(r['err_lu_opt_vs_naive'] for r in results):.3e}")
    print(f"All outputs saved under: {output_dir.resolve()}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="轻核关联函数 Wick、LU-naive 与 LU-optimized 对比程序（含 Dirac 双线性表驱动）"
    )
    parser.add_argument(
        "--mode", choices=["all-nuclei", "scaling", "dirac-demo"], default="scaling",
        help="实验模式：all-nuclei 遍历 (A,Z)；scaling 测试 K 标度；dirac-demo 演示双线性表格推导"
    )
    parser.add_argument("--operator-mode", choices=["random", "qcd"], default="random")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--max-A", type=int, default=3)
    parser.add_argument("--terms", type=int, default=4)
    parser.add_argument("--k-values", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--max-n", type=int, default=5)
    parser.add_argument("--skip-wick", action="store_true")
    parser.add_argument("--include-4he", action="store_true")
    parser.add_argument("--extra-dim", type=int, default=2)
    parser.add_argument("--qcd-sites", type=int, default=2)
    parser.add_argument("--qcd-spins", type=int, choices=[2, 4], default=2)
    parser.add_argument("--full-qcd-terms", action="store_true")
    parser.add_argument("--seed", type=int, default=20261122)

    # 新增：Dirac 双线性表选择参数
    parser.add_argument("--show-dirac-table", action="store_true", help="打印导入的双线性算符表与双夸克转换结果")
    parser.add_argument("--target-parity", type=int, choices=[1, -1], default=1, help="目标宇称 +1 或 -1")
    parser.add_argument("--diquark-isospin", type=int, choices=[0, 1], default=0, help="双夸克同位旋 0 或 1")
    parser.add_argument("--diquark-spin", type=int, choices=[0, 1], default=0, help="双夸克自旋 0 或 1")
    parser.add_argument(
        "--bilinear", type=str, default="auto",
        choices=["auto", "S", "P", "V0", "Vi", "A0", "Ai", "T0i", "Tij"],
        help="自动选择 (auto) 或显式指定双线性算符行"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.mode == "dirac-demo":
        run_dirac_demo()
        return

    if args.show_dirac_table:
        print_dirac_table_summary()

    if args.repeats < 1 or args.max_A < 1 or args.terms < 1:
        raise ValueError("repeats、max-A 和 terms 必须为正整数。")

    if args.output_dir is None:
        output_dir = Path("outputs") / f"{args.mode}_{args.operator_mode}"
    else:
        output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "all-nuclei":
        run_all_nuclei(args, output_dir)
    else:
        run_scaling(args, output_dir)


if __name__ == "__main__":
    main()
