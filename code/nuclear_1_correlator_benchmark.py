"""
nuclear_correlator_benchmark.py

轻核关联函数 Wick 收缩、LU-naive 与 LU-optimized（重复 determinant 识别与复用）比较程序。

支持两种算符构造模式：
1. random : 随机抽样算符项（延续早期 toy model，便于控制变量对照）
2. qcd    : 贴近真实格点 QCD 的色单态 (epsilon_abc)、Dirac (C*gamma_5)、
            Grassmann 反对易重排与自旋-同位旋投影插值算符构造

支持两种实验模式：
1. all-nuclei : 遍历 A=1..max_A, Z=0..A 的核素比较
2. scaling    : 对 p, d, 3He 等代表核素改变算符项数 K 的标度测试

传播子矩阵仍采用随机复矩阵作为合成模型（非真实格点 Dirac 算符逆 S = D^{-1}），
本程序用于验证收缩算法等价性、去重率与算法复杂度行为。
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
# 1. 物理常数与基础结构：核素组成、epsilon_abc、C*gamma_5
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

# 欧氏 Dirac 表象下 C*gamma_5 = diag(-i*sigma_2, -i*sigma_2)
C_GAMMA5_2 = ((0, 1, -1.0), (1, 0, 1.0))
C_GAMMA5_4 = ((0, 1, -1.0), (1, 0, 1.0), (2, 3, -1.0), (3, 2, 1.0))


# ============================================================
# 2. 随机传播子矩阵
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
# 3A. 算符构造模式 1：随机算符项（原方案 A 对照基线）
# ============================================================

def make_random_operator_terms(n_u, n_d, dimension, n_terms, rng):
    """
    随机抽取不重复的 u/d 夸克下标元组（顺序随机，保留置换结构以检验去重能力）
    和复高斯展开系数。
    """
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
# 3B. 算符构造模式 2：贴近实际 QCD 的轻核插值算符构造
# ============================================================

def qcd_flat_index(site, spin, color, n_spins):
    """将 (site, spin, color) 复合指标映射为传播子矩阵的一维下标。"""
    return (site * n_spins + spin) * 3 + color


def make_nucleon_monomials(kind, spin_gamma, site, n_spins):
    """
    构造单个质子或中子的夸克级单项式列表：
      p_gamma(x) = eps_{abc} (u_a^T C*gamma_5 d_b) u_{c,gamma}
      n_gamma(x) = eps_{abc} (d_a^T C*gamma_5 u_b) d_{c,gamma}

    每个单项式格式为：
      (coeff, ((flavor_0, idx_0), (flavor_1, idx_1), (flavor_2, idx_2)))
    """
    cg5 = C_GAMMA5_2 if n_spins == 2 else C_GAMMA5_4
    f_outer = "u" if kind == "p" else "d"
    f_inner = "d" if kind == "p" else "u"

    monomials = []
    for (a, b, c), eps_sign in LEVI_CIVITA_3:
        for alpha, beta, cg_val in cg5:
            idx1 = qcd_flat_index(site, alpha, a, n_spins)
            idx2 = qcd_flat_index(site, beta, b, n_spins)
            idx3 = qcd_flat_index(site, spin_gamma, c, n_spins)
            monomials.append((
                complex(eps_sign * cg_val),
                ((f_outer, idx1), (f_inner, idx2), (f_outer, idx3)),
            ))
    return monomials


def canonicalize_grassmann_quarks(quarks):
    """
    将一串混排的 (flavor, idx) 费米子场按 Grassmann 反对易关系重排为：
      所有 u 在前（按 idx 升序），所有 d 在后（按 idx 升序）。

    若同一味道中出现相同 idx，则因泡利不相容原理 (psi^2 = 0) 返回 None。
    否则返回 (u_tuple, d_tuple, grassmann_sign)。
    """
    keys = [(0 if flv == "u" else 1, idx) for flv, idx in quarks]
    n = len(keys)
    inversions = 0
    for i in range(n):
        for j in range(i + 1, n):
            if keys[i] == keys[j]:
                return None  # Pauli blocking
            if keys[i] > keys[j]:
                inversions += 1

    sign = -1 if (inversions % 2) else 1
    u_sorted = tuple(sorted(idx for flv, idx in quarks if flv == "u"))
    d_sorted = tuple(sorted(idx for flv, idx in quarks if flv == "d"))
    return u_sorted, d_sorted, sign


def build_qcd_nuclear_spec(A, Z, n_sites):
    """
    为核素 (A, Z) 构造核子级自旋-同位旋波函数描述：
      返回列表 [(weight, [(kind, spin_gamma, site), ...]), ...]
    """
    N = A - Z

    # 单个质子 / 中子（J=1/2, Jz=+1/2）：若有多格点则做零动量叠加 sum_x N(x)
    if A == 1 and Z == 1:
        w = 1.0 / np.sqrt(n_sites)
        return [(w, [("p", 0, s)]) for s in range(n_sites)]
    if A == 1 and Z == 0:
        w = 1.0 / np.sqrt(n_sites)
        return [(w, [("n", 0, s)]) for s in range(n_sites)]

    # 氘核 d (A=2, Z=1, I=0, J=1, Jz=+1)
    if A == 2 and Z == 1:
        if n_sites >= 2:
            s0, s1 = 0, 1
            return [
                (1.0 / np.sqrt(2.0), [("p", 0, s0), ("n", 0, s1)]),
                (-1.0 / np.sqrt(2.0), [("n", 0, s0), ("p", 0, s1)]),
            ]
        return [(1.0, [("p", 0, 0), ("n", 0, 0)])]

    # He-3 (A=3, Z=2, I=1/2, I3=+1/2, J=1/2, Jz=+1/2)
    if A == 3 and Z == 2:
        if n_sites >= 2:
            s0, s1, s2 = 0, 1, (2 if n_sites >= 3 else 0)
            return [
                (1.0 / np.sqrt(2.0), [("p", 0, s0), ("p", 1, s1), ("n", 0, s2)]),
                (-1.0 / np.sqrt(2.0), [("p", 1, s0), ("p", 0, s1), ("n", 0, s2)]),
            ]
        return [(1.0, [("p", 0, 0), ("p", 1, 0), ("n", 0, 0)])]

    # H-3 / Triton (A=3, Z=1)
    if A == 3 and Z == 1:
        if n_sites >= 2:
            s0, s1, s2 = 0, 1, (2 if n_sites >= 3 else 0)
            return [
                (1.0 / np.sqrt(2.0), [("n", 0, s0), ("n", 1, s1), ("p", 0, s2)]),
                (-1.0 / np.sqrt(2.0), [("n", 1, s0), ("n", 0, s1), ("p", 0, s2)]),
            ]
        return [(1.0, [("n", 0, 0), ("n", 1, 0), ("p", 0, 0)])]

    # He-4 (A=4, Z=2, I=0, J=0 闭壳层)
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

    # 其余一般 (A, Z) 组合（如 pp, nn, nnn, ppp 等测试通道）：
    # 按不同 spin 和 site 槽位安放，避免同种核子在同一 (site, spin) 上泡利阻塞为零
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
    smearing_phase=False,
):
    """
    将核子级插值算符展开为完整的夸克级规范化项列表，合并相同 (u, d) 单项式，
    并做 L2 归一化。
    """
    spec = build_qcd_nuclear_spec(A, Z, n_sites)
    merged = defaultdict(complex)

    for weight, nucleon_list in spec:
        # 可选：为不同格点/核子分量引入复数 smearing 权重（如区别 source 与 sink 波函数）
        local_weight = complex(weight)
        if smearing_phase:
            local_weight *= (rng.normal() + 1j * rng.normal()) / np.sqrt(2.0)

        nucleon_monomial_lists = [
            make_nucleon_monomials(kind, spin_g, site, n_spins)
            for kind, spin_g, site in nucleon_list
        ]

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
        raise RuntimeError(f"A={A}, Z={Z} 在当前 QCD 参数下所有项均因泡利原理消去。")

    # L2 归一化 sum |c_i|^2 = 1
    norm = np.sqrt(sum(abs(t["coefficient"]) ** 2 for t in terms))
    for t in terms:
        t["coefficient"] /= norm

    return terms


def select_operator_terms(terms, K, reference_count=None):
    """
    从算符项池中选取前 K 项，并保持总体归一化约定一致。
    """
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
# 4. 传播子子矩阵与三种关联函数收缩算法
# ============================================================

def build_flavor_matrix(propagator, sink_indices, source_indices):
    """M_ij = S[sink_leg_i, source_leg_j]"""
    return propagator[np.ix_(sink_indices, source_indices)]


def permutation_sign(perm):
    """计算排列的奇偶性。"""
    inversions = 0
    n = len(perm)
    for i in range(n):
        for j in range(i + 1, n):
            if perm[i] > perm[j]:
                inversions += 1
    return -1 if inversions % 2 else 1


def lu_determinant(M):
    """
    使用 SciPy 的 LU 分解计算 det(M)：
      P M = L U  =>  det(M) = det(P)^{-1} * prod_i U_ii
    """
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
    """
    将夸克下标元组规范化为升序元组，并追踪行列置换产生的符号。
    若出现重复下标，返回 sign = 0（行列式必为零）。
    """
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
    """
    算法 1：完整显式 Wick 排列枚举（总排列数 n_u! * n_d!）。
    """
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

            nu = Mu.shape[0]
            nd = Md.shape[0]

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
    """
    算法 2：LU-naive，对每一对 (sink, source) 独立计算两个味道的 LU 行列式。
    """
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

            det_u = lu_determinant(Mu)
            det_d = lu_determinant(Md)
            determinant_calls += 2

            C += coefficient * det_u * det_d
            pair_count += 1

    return {
        "correlator": C,
        "pair_count": pair_count,
        "determinant_calls": determinant_calls,
    }


def correlator_lu_optimized(source_terms, sink_terms, propagators):
    """
    算法 3：LU-optimized，识别并缓存重复 determinant（含行列置换等价）。

    关键步骤：
    1. 仅对源端/汇端各自 K 个项做一次指标规范化，获得 (sorted_key, sign)；
    2. 在外层 (sink, source) 求和时，按 (sink_key, source_key) 查表复用 det(M_u) 与 det(M_d)，
       仅对未命中键执行切片与 LU 分解，再乘上行列置换总符号。
    """
    Su = propagators["u"]
    Sd = propagators["d"]

    # 在外层双重循环之前先规范化每个端点的指标，避免重复排序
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
    cache_hits = logical_calls - unique_total
    reuse_factor = logical_calls / max(unique_total, 1)

    return {
        "correlator": C,
        "pair_count": pair_count,
        "logical_determinant_calls": logical_calls,
        "unique_u_determinants": unique_u,
        "unique_d_determinants": unique_d,
        "unique_determinants": unique_total,
        "cache_hits": cache_hits,
        "reuse_factor": reuse_factor,
    }


# ============================================================
# 5. 测试问题构造
# ============================================================

def make_nucleus_problem(
    A,
    Z,
    n_terms,
    seed,
    operator_mode="random",
    extra_dim=2,
    qcd_sites=2,
    qcd_spins=2,
    shuffle_qcd_pool=True,
):
    N, n_u, n_d = quark_numbers(A, Z)
    rng = np.random.default_rng(seed)

    if operator_mode == "random":
        dimension = max(n_u, n_d) + extra_dim
        propagators = make_random_propagators(dimension, rng)
        source_terms = make_random_operator_terms(n_u, n_d, dimension, n_terms, rng)
        sink_terms = make_random_operator_terms(n_u, n_d, dimension, n_terms, rng)
    elif operator_mode == "qcd":
        # 保证对于任意 (A, Z) 都有足够的格点槽位使插值算符不致因泡利阻塞全灭
        effective_sites = max(qcd_sites, math.ceil(max(Z, N) / 2))
        if qcd_spins == 2:
            # 2-spinor 下单个 site 最多容纳 6 个同味夸克
            effective_sites = max(effective_sites, math.ceil(max(n_u, n_d) / 6))
        else:
            effective_sites = max(effective_sites, math.ceil(max(n_u, n_d) / 12))

        dimension = effective_sites * qcd_spins * 3
        propagators = make_random_propagators(dimension, rng)

        source_pool = build_qcd_operator_terms(
            A, Z, effective_sites, qcd_spins, rng, smearing_phase=False
        )
        # 汇端使用带格点抹匀随机复权重的同一物理算符（若只有一个核子项则相当于对称算符）
        sink_pool = build_qcd_operator_terms(
            A, Z, effective_sites, qcd_spins, rng, smearing_phase=True
        )

        if shuffle_qcd_pool:
            src_perm = rng.permutation(len(source_pool))
            snk_perm = rng.permutation(len(sink_pool))
            source_pool = [source_pool[i] for i in src_perm]
            sink_pool = [sink_pool[i] for i in snk_perm]

        if n_terms is None:
            source_terms = source_pool
            sink_terms = sink_pool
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
        "source_terms": source_terms,
        "sink_terms": sink_terms,
        "propagators": propagators,
    }


# ============================================================
# 6. 计时统计与误差检查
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

    wick_times = []
    lu_naive_times = []
    lu_opt_times = []
    raw_rows = []

    wick_res = None
    lu_naive_res = None
    lu_opt_res = None

    # 预热一次，减少首次调用缓存/SciPy 初始化抖动对第一轮计时的影响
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
        err_naive_vs_wick = np.nan
        err_opt_vs_wick = np.nan
        wick_med, wick_mean, wick_std = np.nan, np.nan, np.nan

    naive_med, naive_mean, naive_std = summarize_stats(lu_naive_times)
    opt_med, opt_mean, opt_std = summarize_stats(lu_opt_times)

    n_u = problem["n_u"]
    n_d = problem["n_d"]
    pair_count = len(source_terms) * len(sink_terms)
    perms_per_pair = math.factorial(n_u) * math.factorial(n_d)

    wick_per_pair = (wick_med / pair_count) if run_wick else np.nan
    naive_per_pair = naive_med / pair_count
    opt_per_pair = opt_med / pair_count

    wick_over_naive = (wick_med / max(naive_med, 1e-15)) if run_wick else np.nan
    wick_over_opt = (wick_med / max(opt_med, 1e-15)) if run_wick else np.nan
    naive_over_opt = naive_med / max(opt_med, 1e-15)

    summary = {
        "nucleus": label,
        "operator_mode": problem["operator_mode"],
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
        "wick_time_per_pair_s": wick_per_pair,
        "lu_naive_time_per_pair_s": naive_per_pair,
        "lu_opt_time_per_pair_s": opt_per_pair,
        "wick_over_lu_naive": wick_over_naive,
        "wick_over_lu_opt": wick_over_opt,
        "lu_naive_over_lu_opt": naive_over_opt,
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


# ============================================================
# 7. CSV 与画图（全部保存至指定子文件夹）
# ============================================================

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

        # 图 1：总执行时间随 K 变化（带误差棒）
        plt.figure(figsize=(7.5, 5.2))
        if has_wick:
            w_med = [r["wick_median_s"] for r in subset]
            w_std = [r["wick_std_s"] for r in subset]
            plt.errorbar(
                K, w_med, yerr=_safe_log_errorbar(w_med, w_std),
                marker="o", capsize=4, linewidth=2, label="Explicit Wick"
            )

        n_med = [r["lu_naive_median_s"] for r in subset]
        n_std = [r["lu_naive_std_s"] for r in subset]
        plt.errorbar(
            K, n_med, yerr=_safe_log_errorbar(n_med, n_std),
            marker="s", capsize=4, linewidth=2, label="LU-naive"
        )

        o_med = [r["lu_opt_median_s"] for r in subset]
        o_std = [r["lu_opt_std_s"] for r in subset]
        plt.errorbar(
            K, o_med, yerr=_safe_log_errorbar(o_med, o_std),
            marker="^", capsize=4, linewidth=2, label="LU-optimized (cached)"
        )

        plt.xlabel("Number of source/sink operator terms K")
        plt.ylabel("Median execution time (s) ± std")
        plt.title(f"Operator-term scaling: {name} ({op_mode} mode)")
        plt.yscale("log")
        plt.xticks(K)
        plt.grid(True, which="both", alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"scaling_{name}_{op_mode}.png", dpi=200)
        plt.close()

        # 图 2：每对源汇项的平均耗时（检验是否真正按 K^2 标度）
        plt.figure(figsize=(7.5, 5.2))
        if has_wick:
            plt.plot(
                K, [r["wick_time_per_pair_s"] for r in subset],
                marker="o", linewidth=2, label="Explicit Wick / pair"
            )
        plt.plot(
            K, [r["lu_naive_time_per_pair_s"] for r in subset],
            marker="s", linewidth=2, label="LU-naive / pair"
        )
        plt.plot(
            K, [r["lu_opt_time_per_pair_s"] for r in subset],
            marker="^", linewidth=2, label="LU-optimized / pair"
        )
        plt.xlabel("Number of source/sink operator terms K")
        plt.ylabel("Median time per (sink, source) pair (s)")
        plt.title(f"Per-pair amortized cost: {name} ({op_mode} mode)")
        plt.yscale("log")
        plt.xticks(K)
        plt.grid(True, which="both", alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"per_pair_cost_{name}_{op_mode}.png", dpi=200)
        plt.close()

    # 图 3：LU-naive / LU-optimized 加速比与复用倍率
    plt.figure(figsize=(7.5, 5.2))
    for name in nuclei_names:
        subset = [r for r in results if r["nucleus"] == name]
        if not subset:
            continue
        subset.sort(key=lambda r: r["source_terms"])
        K = [r["source_terms"] for r in subset]
        plt.plot(
            K, [r["lu_naive_over_lu_opt"] for r in subset],
            marker="o", linewidth=2, label=f"{name} speedup (naive/opt)"
        )
        plt.plot(
            K, [r["lu_opt_reuse_factor"] for r in subset],
            marker="x", linestyle="--", linewidth=1.6, label=f"{name} det reuse factor"
        )
    plt.axhline(1.0, linestyle=":", color="gray")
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
        plt.errorbar(
            x, w_med, yerr=_safe_log_errorbar(w_med, w_std),
            marker="o", capsize=4, linewidth=2, label="Explicit Wick"
        )

    n_med = [r["lu_naive_median_s"] for r in results]
    n_std = [r["lu_naive_std_s"] for r in results]
    plt.errorbar(
        x, n_med, yerr=_safe_log_errorbar(n_med, n_std),
        marker="s", capsize=4, linewidth=2, label="LU-naive"
    )

    o_med = [r["lu_opt_median_s"] for r in results]
    o_std = [r["lu_opt_std_s"] for r in results]
    plt.errorbar(
        x, o_med, yerr=_safe_log_errorbar(o_med, o_std),
        marker="^", capsize=4, linewidth=2, label="LU-optimized"
    )

    plt.xticks(x, labels, rotation=25)
    plt.ylabel("Median execution time (s) ± std")
    plt.title(f"All-nuclei comparison ({op_mode} mode)")
    plt.yscale("log")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"all_nuclei_timing_{op_mode}.png", dpi=200)
    plt.close()

    # 逻辑 determinant 数 vs 实际独立 determinant 数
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
# 8. 统一主程序
# ============================================================

def default_nucleus_label(A, Z):
    known = {
        (1, 0): "n",
        (1, 1): "p",
        (2, 1): "d",
        (3, 1): "3H",
        (3, 2): "3He",
        (4, 2): "4He",
    }
    return known.get((A, Z), f"A{A}_Z{Z}")


def run_all_nuclei(args, output_dir):
    results = []
    raw_rows = []

    print(f"\n[Mode: all-nuclei | Operator: {args.operator_mode} | Repeats: {args.repeats}]")
    print("=" * 95)

    for A in range(1, args.max_A + 1):
        for Z in range(0, A + 1):
            N, n_u, n_d = quark_numbers(A, Z)
            label = default_nucleus_label(A, Z)
            run_wick = (not args.skip_wick) and (max(n_u, n_d) <= args.max_n)

            if (not args.skip_wick) and (not run_wick):
                print(
                    f"Note {label}: max(n_u,n_d)={max(n_u,n_d)} > max-n={args.max_n}, "
                    f"skipping Explicit Wick (running LU-naive vs LU-optimized)."
                )

            seed = args.seed + 100 * A + Z
            n_terms_arg = None if (args.operator_mode == "qcd" and args.full_qcd_terms) else args.terms

            problem = make_nucleus_problem(
                A=A,
                Z=Z,
                n_terms=n_terms_arg,
                seed=seed,
                operator_mode=args.operator_mode,
                extra_dim=args.extra_dim,
                qcd_sites=args.qcd_sites,
                qcd_spins=args.qcd_spins,
            )

            summary, rows = benchmark_problem(
                problem, repeats=args.repeats, run_wick=run_wick, label=label
            )
            results.append(summary)
            raw_rows.extend(rows)

            wick_str = f"{summary['wick_median_s']:.3e}s" if run_wick else "skipped"
            print(
                f"{label:6s} | (nu,nd)=({n_u},{n_d}) | dim={summary['dimension']:2d} | "
                f"K={summary['source_terms']:3d} | "
                f"Wick={wick_str:>10s} | "
                f"LU-naive={summary['lu_naive_median_s']:.3e}s | "
                f"LU-opt={summary['lu_opt_median_s']:.3e}s | "
                f"dets={summary['lu_opt_unique_dets']}/{summary['lu_naive_det_calls']} "
                f"({summary['lu_opt_reuse_factor']:.2f}x) | "
                f"opt_err={summary['err_lu_opt_vs_naive']:.2e}"
            )

    write_csv(output_dir / f"summary_all_nuclei_{args.operator_mode}.csv", results)
    write_csv(output_dir / f"raw_timings_all_nuclei_{args.operator_mode}.csv", raw_rows)
    save_all_nuclei_plots(results, output_dir, args.operator_mode)

    max_opt_err = max(r["err_lu_opt_vs_naive"] for r in results)
    print("=" * 95)
    print(f"Max relative error (LU-optimized vs LU-naive): {max_opt_err:.3e}")
    print(f"All outputs saved under: {output_dir.resolve()}")


def run_scaling(args, output_dir):
    nuclei = [
        (1, 1, "p"),
        (2, 1, "d"),
        (3, 2, "3He"),
    ]
    if args.include_4he:
        nuclei.append((4, 2, "4He"))

    results = []
    raw_rows = []
    K_max = max(args.k_values)

    print(f"\n[Mode: scaling | Operator: {args.operator_mode} | K={args.k_values} | Repeats: {args.repeats}]")
    print("=" * 95)

    for A, Z, name in nuclei:
        N, n_u, n_d = quark_numbers(A, Z)
        run_wick = (not args.skip_wick) and (max(n_u, n_d) <= args.max_n)

        seed = args.seed + 100 * A + Z
        base_problem = make_nucleus_problem(
            A=A,
            Z=Z,
            n_terms=(None if args.operator_mode == "qcd" else K_max),
            seed=seed,
            operator_mode=args.operator_mode,
            extra_dim=args.extra_dim,
            qcd_sites=args.qcd_sites,
            qcd_spins=args.qcd_spins,
        )

        pool_size = min(len(base_problem["source_terms"]), len(base_problem["sink_terms"]))
        print(
            f"\nNucleus: {name} | (nu,nd)=({n_u},{n_d}) | dim={base_problem['dimension']} "
            f"| available_pool_terms={pool_size} | run_wick={run_wick}"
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
            test_problem["source_terms"] = select_operator_terms(
                base_problem["source_terms"], K, reference_count=ref_count
            )
            test_problem["sink_terms"] = select_operator_terms(
                base_problem["sink_terms"], K, reference_count=ref_count
            )

            summary, rows = benchmark_problem(
                test_problem, repeats=args.repeats, run_wick=run_wick, label=name
            )
            results.append(summary)
            raw_rows.extend(rows)

            wick_str = f"{summary['wick_median_s']:.3e}s" if run_wick else "skipped"
            print(
                f"  K={K:3d} (pairs={K*K:5d}) | "
                f"Wick={wick_str:>10s} | "
                f"LU-naive={summary['lu_naive_median_s']:.3e}s | "
                f"LU-opt={summary['lu_opt_median_s']:.3e}s | "
                f"naive/opt={summary['lu_naive_over_lu_opt']:.2f}x | "
                f"dets={summary['lu_opt_unique_dets']}/{summary['lu_naive_det_calls']} "
                f"(reuse={summary['lu_opt_reuse_factor']:.2f}x) | "
                f"err={summary['err_lu_opt_vs_naive']:.2e}"
            )

    if not results:
        raise RuntimeError("没有可执行的测试组合。")

    write_csv(output_dir / f"summary_scaling_{args.operator_mode}.csv", results)
    write_csv(output_dir / f"raw_timings_scaling_{args.operator_mode}.csv", raw_rows)
    save_scaling_plots(results, output_dir, [n[2] for n in nuclei], args.operator_mode)

    max_opt_err = max(r["err_lu_opt_vs_naive"] for r in results)
    print("\n" + "=" * 95)
    print(f"Max relative error (LU-optimized vs LU-naive): {max_opt_err:.3e}")
    print(f"All outputs saved under: {output_dir.resolve()}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="轻核关联函数 Wick、LU-naive 与 LU-optimized 对比程序"
    )
    parser.add_argument(
        "--mode", choices=["all-nuclei", "scaling"], default="scaling",
        help="实验模式：all-nuclei 遍历 (A,Z)；scaling 测试 K 标度"
    )
    parser.add_argument(
        "--operator-mode", choices=["random", "qcd"], default="random",
        help="算符构造方式：random 随机模型；qcd 格点色-自旋-Grassmann 插值算符"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="输出子文件夹路径（默认 outputs/<mode>_<operator-mode>）"
    )
    parser.add_argument(
        "--max-A", type=int, default=3,
        help="all-nuclei 模式下的最大质量数"
    )
    parser.add_argument(
        "--terms", type=int, default=4,
        help="all-nuclei 模式下源/汇各自算符项数 K"
    )
    parser.add_argument(
        "--k-values", type=int, nargs="+", default=[1, 2, 4, 8],
        help="scaling 模式下的 K 值列表"
    )
    parser.add_argument(
        "--repeats", type=int, default=30,
        help="每种算法重复计时次数（建议 30 次）"
    )
    parser.add_argument(
        "--max-n", type=int, default=5,
        help="允许运行显式 Wick 的最大单味维度（3He max(nu,nd)=5，4He=6）"
    )
    parser.add_argument(
        "--skip-wick", action="store_true",
        help="跳过显式 Wick（适合大 K 或 4He 下单独对比 LU-naive 与 LU-optimized）"
    )
    parser.add_argument(
        "--include-4he", action="store_true",
        help="在 scaling 模式中加入 4He"
    )
    parser.add_argument(
        "--extra-dim", type=int, default=2,
        help="random 模式下传播子矩阵额外维数：dimension = max(n_u,n_d) + extra_dim"
    )
    parser.add_argument(
        "--qcd-sites", type=int, default=2,
        help="qcd 模式下的空间/抹匀格点数"
    )
    parser.add_argument(
        "--qcd-spins", type=int, choices=[2, 4], default=2,
        help="qcd 模式下的 Dirac 自旋分量数（2=宇称投影上二分量，4=完整Dirac）"
    )
    parser.add_argument(
        "--full-qcd-terms", action="store_true",
        help="在 qcd 模式下测试完整展开后的所有物理算符项（注意较大 K 时建议配合 --skip-wick）"
    )
    parser.add_argument(
        "--seed", type=int, default=20261122,
        help="随机种子"
    )
    return parser.parse_args()


def main():
    args = parse_args()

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
