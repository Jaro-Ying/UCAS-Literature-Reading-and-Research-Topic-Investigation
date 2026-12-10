
"""
nuclear_correlator_benchmark.py

随机传播子下的轻核关联函数 toy model。

比较：
1. 显式 Wick 排列枚举
2. 按味道分块的 LU determinant 方法

关联函数：
C = sum_{sink, source} conj(d_sink) * c_source
    * det(M_u) * det(M_d)

随机 toy model，不是真实格点 QCD 计算。
"""

import argparse
import csv
import itertools
import math
import time
import warnings

import numpy as np
from scipy.linalg import lu_factor, LinAlgWarning


# ============================================================
# 1. 核素组成
# ============================================================

def quark_numbers(A, Z):
    """只考虑 u、d 两种味道。"""
    N = A - Z
    n_u = A + Z
    n_d = 2 * A - Z
    return N, n_u, n_d


# ============================================================
# 2. 随机源端/汇端算符项
# ============================================================

def make_operator_terms(n_u, n_d, dimension, n_terms, rng):
    """
    每个算符项由以下信息组成：
      u_indices: u 味夸克腿对应的指标
      d_indices: d 味夸克腿对应的指标
      coefficient: 复数展开系数

    每个味道内部的指标不重复。
    """

    if dimension < max(n_u, n_d):
        raise ValueError("传播子矩阵维度不足。")

    terms = []

    for _ in range(n_terms):
        u_indices = tuple(
            rng.choice(dimension, size=n_u, replace=False)
        )

        d_indices = tuple(
            rng.choice(dimension, size=n_d, replace=False)
        )

        coefficient = (
            rng.normal() + 1j * rng.normal()
        ) / np.sqrt(2.0 * n_terms)

        terms.append({
            "u": u_indices,
            "d": d_indices,
            "coefficient": coefficient,
        })

    return terms


# ============================================================
# 3. 随机传播子矩阵
# ============================================================

def make_random_propagators(dimension, rng):
    """
    生成随机复传播子矩阵。

    实际 QCD 中传播子来自 Dirac 算符的逆；
    此处用随机复矩阵代替。
    """

    Su = (
        rng.normal(size=(dimension, dimension))
        + 1j * rng.normal(size=(dimension, dimension))
    ) / np.sqrt(2.0 * dimension)

    Sd = (
        rng.normal(size=(dimension, dimension))
        + 1j * rng.normal(size=(dimension, dimension))
    ) / np.sqrt(2.0 * dimension)

    return {"u": Su, "d": Sd}


# ============================================================
# 4. 从源端、汇端算符项构造味道矩阵
# ============================================================

def build_flavor_matrix(propagator, sink_indices, source_indices):
    """
    M_ij = S[sink_leg_i, source_leg_j]
    """

    return propagator[
        np.ix_(sink_indices, source_indices)
    ]


# ============================================================
# 5. 显式 Wick 排列枚举
# ============================================================

def permutation_sign(perm):
    """计算排列的奇偶性。"""

    inversions = 0

    for i in range(len(perm)):
        for j in range(i + 1, len(perm)):
            if perm[i] > perm[j]:
                inversions += 1

    return -1 if inversions % 2 else 1


def wick_determinant(M):
    """
    直接执行 Leibniz 展开：

    det(M) = sum_sigma sign(sigma) prod_i M[i,sigma(i)]

    返回：
      determinant
      permutation_count
      scalar_multiplication_count
    """

    n = M.shape[0]

    result = 0.0 + 0.0j
    permutation_count = 0
    multiplication_count = 0

    for perm in itertools.permutations(range(n)):

        sign = permutation_sign(perm)

        term = complex(sign)

        for i in range(n):
            term *= M[i, perm[i]]
            multiplication_count += 1

        result += term
        permutation_count += 1

    return result, permutation_count, multiplication_count


# ============================================================
# 6. LU determinant
# ============================================================

def lu_determinant(M):
    """
    使用 scipy 的 LU 分解：

       P M = L U

    det(M) = det(P)^(-1) * prod_i U_ii

    L 的对角元为 1。
    """

    with warnings.catch_warnings():
        warnings.simplefilter("error", LinAlgWarning)
        lu, piv = lu_factor(M)

    n = M.shape[0]

    # piv 记录逐步行交换
    swap_count = sum(
        int(piv[i] != i) for i in range(n)
    )

    permutation_factor = (-1) ** swap_count

    return permutation_factor * np.prod(np.diag(lu))


# ============================================================
# 7. 完整 toy correlator：显式 Wick 枚举
# ============================================================

def correlator_wick(source_terms, sink_terms, propagators):
    """
    真正的完整显式 Wick 枚举。

    同时遍历：
       u 味道的所有排列
       d 味道的所有排列

    总排列组合数：
       n_u! * n_d!

    不先分别计算两个味道的 determinant。
    """

    C = 0.0 + 0.0j

    total_permutations = 0
    total_multiplications = 0
    pair_count = 0

    for sink in sink_terms:
        for source in source_terms:

            coefficient = (
                np.conj(sink["coefficient"])
                * source["coefficient"]
            )

            Mu = build_flavor_matrix(
                propagators["u"],
                sink["u"],
                source["u"],
            )

            Md = build_flavor_matrix(
                propagators["d"],
                sink["d"],
                source["d"],
            )

            nu = Mu.shape[0]
            nd = Md.shape[0]

            # 同时遍历 u、d 两种味道的排列
            for perm_u in itertools.permutations(range(nu)):

                sign_u = permutation_sign(perm_u)

                for perm_d in itertools.permutations(range(nd)):

                    sign_d = permutation_sign(perm_d)

                    product_u = complex(sign_u)
                    product_d = complex(sign_d)

                    for i in range(nu):
                        product_u *= Mu[i, perm_u[i]]
                        total_multiplications += 1

                    for j in range(nd):
                        product_d *= Md[j, perm_d[j]]
                        total_multiplications += 1

                    contribution = (
                        coefficient
                        * product_u
                        * product_d
                    )

                    C += contribution

                    total_permutations += 1

            pair_count += 1

    return {
        "correlator": C,
        "pair_count": pair_count,
        "permutations": total_permutations,
        "multiplications": total_multiplications,
    }



# ============================================================
# 8. 完整 toy correlator：LU determinant
# ============================================================

def correlator_lu(source_terms, sink_terms, propagators):

    C = 0.0 + 0.0j

    determinant_count = 0

    for sink in sink_terms:
        for source in source_terms:

            coefficient = (
                np.conj(sink["coefficient"])
                * source["coefficient"]
            )

            flavor_determinants = {}

            for flavor in ("u", "d"):

                M = build_flavor_matrix(
                    propagators[flavor],
                    sink[flavor],
                    source[flavor],
                )

                flavor_determinants[flavor] = lu_determinant(M)

                determinant_count += 1

            contribution = (
                coefficient
                * flavor_determinants["u"]
                * flavor_determinants["d"]
            )

            C += contribution

    return {
        "correlator": C,
        "determinant_count": determinant_count,
    }


# ============================================================
# 9. 构造一个核素的完整随机测试问题
# ============================================================

def make_nucleus_problem(A, Z, n_terms, seed):

    N, n_u, n_d = quark_numbers(A, Z)

    # 给传播子矩阵留出额外的随机指标空间
    dimension = max(n_u, n_d) + 2

    rng = np.random.default_rng(seed)

    propagators = make_random_propagators(
        dimension, rng
    )

    source_terms = make_operator_terms(
        n_u, n_d, dimension, n_terms, rng
    )

    sink_terms = make_operator_terms(
        n_u, n_d, dimension, n_terms, rng
    )

    return {
        "A": A,
        "Z": Z,
        "N": N,
        "n_u": n_u,
        "n_d": n_d,
        "dimension": dimension,
        "source_terms": source_terms,
        "sink_terms": sink_terms,
        "propagators": propagators,
    }





def select_operator_terms(terms, K, K_max=8):
    """
    从固定的 K_max 个随机算符项中选取前 K 项。

    重新调整系数归一化，使不同 K 的系数
    具有相同的总体归一化约定。

    这样不同 K 的数据是嵌套的：
    K=1 使用第1项；
    K=2 使用第1、2项；
    K=4 使用第1至4项；
    K=8 使用全部8项。
    """

    if K > len(terms):
        raise ValueError("K 不能大于已有算符项数")

    selected = []

    scale = np.sqrt(K_max / K)

    for term in terms[:K]:

        selected.append({
            "u": term["u"],
            "d": term["d"],
            "coefficient": term["coefficient"] * scale,
        })

    return selected






# ============================================================
# 10. 对同一个核素执行两种方法并计时
# ============================================================

def benchmark_problem(problem, repeats):

    source_terms = problem["source_terms"]
    sink_terms = problem["sink_terms"]
    propagators = problem["propagators"]

    wick_times = []
    lu_times = []

    wick_result = None
    lu_result = None

    # 两种算法使用完全相同的数据
    for _ in range(repeats):

        start = time.perf_counter()

        wick_result = correlator_wick(
            source_terms, sink_terms, propagators
        )

        wick_times.append(time.perf_counter() - start)

        start = time.perf_counter()

        lu_result = correlator_lu(
            source_terms, sink_terms, propagators
        )

        lu_times.append(time.perf_counter() - start)

    C_wick = wick_result["correlator"]
    C_lu = lu_result["correlator"]

    relative_error = abs(C_wick - C_lu) / max(
        abs(C_lu), 1e-14
    )

    wick_time = float(np.median(wick_times))
    lu_time = float(np.median(lu_times))

    speed_ratio = wick_time / max(lu_time, 1e-15)

    n_u = problem["n_u"]
    n_d = problem["n_d"]

    pair_count = len(source_terms) * len(sink_terms)

    permutations_per_pair = (
        math.factorial(n_u) * math.factorial(n_d)
    )

    total_expected_permutations = (
        pair_count * permutations_per_pair
    )

    return {
        "A": problem["A"],
        "Z": problem["Z"],
        "N": problem["N"],
        "n_u": n_u,
        "n_d": n_d,
        "dimension": problem["dimension"],
        "source_terms": len(source_terms),
        "sink_terms": len(sink_terms),
        "term_pairs": pair_count,
        "permutations_per_pair": permutations_per_pair,
        "total_expected_permutations": total_expected_permutations,
        "wick_time_seconds": wick_time,
        "lu_time_seconds": lu_time,
        "wick_over_lu_time": speed_ratio,
        "relative_error": relative_error,
        "wick_correlator_abs": abs(C_wick),
        "lu_correlator_abs": abs(C_lu),
        "wick_scalar_multiplications": wick_result["multiplications"],
        "lu_determinant_calls": lu_result["determinant_count"],
    }


# ============================================================
# 11. 主程序：遍历 A、Z 并写出 CSV
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-A", type=int, default=3,
        help="最大质量数，默认 3"
    )

    parser.add_argument(
        "--terms", type=int, default=2,
        help="源端和汇端各自的随机算符项数"
    )

    parser.add_argument(
        "--repeats", type=int, default=3,
        help="每种算法重复计时次数"
    )

    parser.add_argument(
        "--output", type=str,
        default="full_correlator_benchmark.csv"
    )

    parser.add_argument(
        "--max-n", type=int, default=7,
        help="允许显式枚举的最大单味道矩阵维度"
    )

    args = parser.parse_args()

    if args.max_A < 1 or args.terms < 1 or args.repeats < 1:
        raise ValueError("max-A、terms 和 repeats 必须为正整数。")

    results = []

    print("\nRandom nuclear correlator benchmark")
    print("=" * 78)

    for A in range(1, args.max_A + 1):

        for Z in range(0, A + 1):

            N, n_u, n_d = quark_numbers(A, Z)

            # 防止显式枚举意外进入不可执行规模
            if max(n_u, n_d) > args.max_n:
                print(
                    f"Skip A={A}, Z={Z}: "
                    f"max(n_u,n_d)={max(n_u,n_d)} "
                    f"> max-n={args.max_n}"
                )
                continue

            seed = 10000 + 100 * A + Z

            problem = make_nucleus_problem(
                A, Z, args.terms, seed
            )

            result = benchmark_problem(
                problem, args.repeats
            )

            results.append(result)

            print(
                f"A={A}, Z={Z}, "
                f"(nu,nd)=({n_u},{n_d}), "
                f"perms/pair={result['permutations_per_pair']}, "
                f"Wick={result['wick_time_seconds']:.4e}s, "
                f"LU={result['lu_time_seconds']:.4e}s, "
                f"ratio={result['wick_over_lu_time']:.3e}, "
                f"error={result['relative_error']:.3e}"
            )

    if not results:
        raise RuntimeError("没有可执行的核素组合。")

    # CSV
    fieldnames = list(results[0].keys())

    with open(args.output, "w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(
            f, fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    # 理论 toy-model 首个实测反超节点
    crossovers = [
        r for r in results
        if r["wick_over_lu_time"] > 1.0
    ]

    print("\n" + "=" * 78)

    if crossovers:
        first = crossovers[0]
        print(
            "First measured timing crossover: "
            f"A={first['A']}, Z={first['Z']}"
        )
    else:
        print("No measured timing crossover in tested cases.")

    max_error = max(r["relative_error"] for r in results)

    print(f"Maximum relative error: {max_error:.3e}")
    print(f"CSV saved to: {args.output}")


if __name__ == "__main__":
   
  def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--repeats", type=int, default=7
    )

    parser.add_argument(
        "--output", type=str,
        default="operator_term_scaling.csv"
    )

    parser.add_argument(
        "--max-n", type=int, default=7
    )

    args = parser.parse_args()

    if args.repeats < 1:
        raise ValueError("repeats 必须大于0")

    # 系统地改变源端和汇端算符项数量
    K_values = [1, 2, 4, 8]

    # 代表性核素
    nuclei = [
        (1, 1, "p"),
        (2, 1, "d"),
        (3, 2, "3He"),
    ]

    results = []

    print("\nOperator-term scaling benchmark")
    print("=" * 85)

    for A, Z, name in nuclei:

        N, n_u, n_d = quark_numbers(A, Z)

        if max(n_u, n_d) > args.max_n:
            print(f"Skip {name}: matrix dimension exceeds max-n")
            continue

        # 每个核素只生成一次随机问题，最多8个算符项
        seed = 20261122 + 100 * A + Z

        problem = make_nucleus_problem(
            A=A,
            Z=Z,
            n_terms=8,
            seed=seed,
        )

        print(f"\nNucleus: {name}, (nu, nd)=({n_u},{n_d})")

        for K in K_values:

            # 从相同的随机算符项池中选取前K项
            source = select_operator_terms(
                problem["source_terms"], K
            )

            sink = select_operator_terms(
                problem["sink_terms"], K
            )

            # 构造本次测试问题
            test_problem = dict(problem)
            test_problem["source_terms"] = source
            test_problem["sink_terms"] = sink

            result = benchmark_problem(
                test_problem,
                repeats=args.repeats,
            )

            result["nucleus"] = name
            result["K"] = K
            result["expected_term_pairs"] = K * K

            results.append(result)

            print(
                f"K={K:2d}, pairs={K*K:3d}, "
                f"Wick={result['wick_time_seconds']:.6e}s, "
                f"LU={result['lu_time_seconds']:.6e}s, "
                f"ratio={result['wick_over_lu_time']:.3e}, "
                f"error={result['relative_error']:.3e}"
            )

    if not results:
        raise RuntimeError("没有成功完成的测试。")

    # 保存CSV
    fieldnames = list(results[0].keys())

    with open(
        args.output, "w",
        newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nCSV saved:", args.output)

    for r in results:
      pairs = r["expected_term_pairs"]
 
    r["wick_time_per_pair"] = (
        r["wick_time_seconds"] / pairs
    )

    r["lu_time_per_pair"] = (
        r["lu_time_seconds"] / pairs
    )

    # ========================================================
    # 画图：每个核素单独生成一张图
    # ========================================================

    import matplotlib.pyplot as plt

    for A, Z, name in nuclei:

        subset = [
            r for r in results
            if r["nucleus"] == name
        ]

        if not subset:
            continue

        subset.sort(key=lambda r: r["K"])

        K = [r["K"] for r in subset]

        wick_times = [
            r["wick_time_seconds"] for r in subset
        ]

        lu_times = [
            r["lu_time_seconds"] for r in subset
        ]

        plt.figure(figsize=(7, 5))

        plt.plot(
            K, wick_times,
            marker="o",
            linewidth=2,
            label="Explicit Wick enumeration",
        )

        plt.plot(
            K, lu_times,
            marker="s",
            linewidth=2,
            label="LU determinant method",
        )

        plt.xlabel("Number of source/sink operator terms K")
        plt.ylabel("Median execution time (seconds)")

        plt.title(f"Operator-term scaling: {name}")

        plt.yscale("log")
        plt.xticks(K)
        plt.grid(True, which="both", alpha=0.3)
        plt.legend()
        plt.tight_layout()

        filename = f"scaling_{name}.png"

        plt.savefig(filename, dpi=200)
        plt.close()

        print("Figure saved:", filename)

    # ========================================================
    # 额外画图：实测 Wick/LU 时间比
    # ========================================================

    plt.figure(figsize=(7, 5))

    for A, Z, name in nuclei:

        subset = [
            r for r in results
            if r["nucleus"] == name
        ]

        if not subset:
            continue

        subset.sort(key=lambda r: r["K"])

        plt.plot(
            [r["K"] for r in subset],
            [r["wick_over_lu_time"] for r in subset],
            marker="o",
            linewidth=2,
            label=name,
        )

    plt.axhline(
        1.0,
        linestyle="--",
        label="Equal execution time",
    )

    plt.xlabel("Number of source/sink operator terms K")
    plt.ylabel("Wick time / LU time")
    plt.title("Speed ratio vs operator-term count")

    plt.yscale("log")
    plt.xticks(K_values)
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig("operator_term_speed_ratio.png", dpi=200)
    plt.close()

    print("Figure saved: operator_term_speed_ratio.png")


if __name__ == "__main__":
    main()


