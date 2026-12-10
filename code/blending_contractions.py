"""
blending_contractions.py
整合两部分核心收缩引擎：
A. 单核子 Blending 空间张量收缩 (对齐 nucleon_blending/elementals.py 与 wick.py)；
B. 轻核 shared-center 位掩码算符 (对齐 nuclear_laph/operators.py)
   + 2024-MethodB (Schwartz-Zippel + Theta_csr + slogdet + 余子式环境矩阵导数)，
   在纯 Python 下实现与 NuclearContractor.contract_batch 1-to-1 等价的 C2 与 3pt 插入计算。
"""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import permutations

import numpy as np
from scipy.sparse import coo_matrix

from blending_conventions import CHARGE_C, GAMMA, GAMMA5, IDENTITY, P_PLUS


# ============================================================
# Part A: Nucleon Blending 元素张量与 Wick 收缩 (对齐 wick.py)
# ============================================================

def compute_elemental(
    low_vectors: np.ndarray,
    L: int,
    momentum: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """
    构造单核子 Laplace 模式空间的 Elemental Tensor:
      Phi_{i,j,k}(p, t) = sum_x e^{-i p.x} eps_{abc} phi_i^a(x) phi_j^b(x) phi_k^c(x)
    """
    Ne, D = low_vectors.shape
    V3 = L ** 3
    if 3 * V3 != D:
        raise ValueError("low_vectors 维度与 L^3 不匹配")

    px, py, pz = momentum
    coords = np.arange(L)
    zz, yy, xx = np.meshgrid(coords, coords, coords, indexing="ij")
    phase = np.exp(-1j * (2.0 * np.pi / L) * (px * xx + py * yy + pz * zz)).reshape(V3)

    v = low_vectors.reshape(Ne, V3, 3)
    phi = np.zeros((Ne, Ne, Ne), dtype=np.complex128)
    for a, b, c in permutations(range(3)):
        sgn = -1 if sum((a, b, c)[i] > (a, b, c)[j] for i in range(3) for j in range(i + 1, 3)) % 2 else 1
        phi += sgn * np.einsum("x,ix,jx,kx->ijk", phase, v[:, :, a], v[:, :, b], v[:, :, c], optimize=True)
    return phi


def baryon_vertices(elemental: np.ndarray, diquark: np.ndarray, gamma4: np.ndarray,
                    source_elemental: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    phi = np.asarray(elemental, dtype=np.complex128)
    phi_src = phi if source_elemental is None else np.asarray(source_elemental, dtype=np.complex128)
    a = np.asarray(diquark, dtype=np.complex128)
    g4 = np.asarray(gamma4, dtype=np.complex128)
    nlow = int(phi.shape[0])
    eye4 = np.eye(4, dtype=np.complex128)
    raw = np.einsum("ijk,ab,cd->caibjdk", phi, a, eye4, optimize=True)
    raw_src = np.einsum("ijk,ab,cd->caibjdk", phi_src, a, eye4, optimize=True)
    sink = raw.reshape(4, 4 * nlow, 4 * nlow, 4 * nlow)
    source = -np.einsum("xaibjdk,xy,ra,sb,td->yrisjtk", raw_src.conj(), g4, g4, g4, g4, optimize=True)
    return sink, source.reshape(4, 4 * nlow, 4 * nlow, 4 * nlow)


def baryon_spin_matrix(sink_v: np.ndarray, source_v: np.ndarray, u_line: np.ndarray, d_line: np.ndarray) -> np.ndarray:
    direct = np.einsum("aijk,bABC,iA,jB,kC->ab", sink_v, source_v, u_line, d_line, u_line, optimize=True)
    exchange = np.einsum("aijk,bABC,iC,jB,kA->ab", sink_v, source_v, u_line, d_line, u_line, optimize=True)
    return -(direct - exchange)


def open_line_environments(sink_v: np.ndarray, source_v: np.ndarray,
                           u_line: np.ndarray, d_line: np.ndarray,
                           projectors: np.ndarray, *, flavor: str) -> np.ndarray:
    p = np.asarray(projectors, dtype=np.complex128)
    if flavor == "u":
        direct_1 = np.einsum("aijk,bABC,jB,kC->iAab", sink_v, source_v, d_line, u_line, optimize=True)
        direct_3 = np.einsum("aijk,bABC,iA,jB->kCab", sink_v, source_v, u_line, d_line, optimize=True)
        exch_1 = np.einsum("aijk,bABC,jB,kA->iCab", sink_v, source_v, d_line, u_line, optimize=True)
        exch_3 = np.einsum("aijk,bABC,iC,jB->kAab", sink_v, source_v, u_line, d_line, optimize=True)
        first = np.einsum("pba,iAab->piA", p, direct_1 + direct_3, optimize=True)
        second = np.einsum("pba,iAab->piA", p, exch_1 + exch_3, optimize=True)
        return -(first - second)
    direct = np.einsum("aijk,bABC,iA,kC->jBab", sink_v, source_v, u_line, u_line, optimize=True)
    exch = np.einsum("aijk,bABC,iC,kA->jBab", sink_v, source_v, u_line, u_line, optimize=True)
    return -np.einsum("pba,jBab->pjB", p, direct - exch, optimize=True)


def quark_loop_blending(tau_same_t: np.ndarray, omega_op: np.ndarray) -> complex:
    """计算 -Tr(Omega * Gamma * S(t, t))，含费米子闭合圈负号。"""
    n_tot_4 = omega_op.shape[0]
    prop = tau_same_t.reshape(n_tot_4, n_tot_4)
    return complex(-np.trace(omega_op @ prop))


# ============================================================
# Part B: 轻核位掩码算符 (对齐 nuclear_laph/operators.py)
# ============================================================

Polynomial = dict[int, complex]
_G = np.asarray(CHARGE_C @ GAMMA5, dtype=np.complex128)
_P_MINUS = (np.asarray(IDENTITY) - np.asarray(GAMMA[3])) / 2.0
_G_PLUS = _G @ np.asarray(P_PLUS)
_G_MINUS = _G @ _P_MINUS


def _wedge_sign(left: int, right: int) -> int:
    if left & right:
        return 0
    parity = 0
    bits = left
    while bits:
        bit = bits & -bits
        parity ^= (right & (bit - 1)).bit_count() & 1
        bits ^= bit
    return 1 if parity == 0 else -1


def _poly_add(target: Polynomial, source: Polynomial, scale: complex = 1.0) -> None:
    for mask, coeff in source.items():
        val = target.get(mask, 0j) + scale * coeff
        if abs(val) < 1e-14:
            target.pop(mask, None)
        else:
            target[mask] = val


def _poly_mul(left: Polynomial, right: Polynomial) -> Polynomial:
    result: defaultdict[int, complex] = defaultdict(complex)
    for a, ca in left.items():
        for b, cb in right.items():
            sgn = _wedge_sign(a, b)
            if sgn:
                result[a | b] += sgn * ca * cb
    return {m: v for m, v in result.items() if abs(v) >= 1e-14}


def _poly_scale(poly: Polynomial, coeff: complex) -> Polynomial:
    return {m: coeff * v for m, v in poly.items()}


def _eps3(abc: tuple[int, int, int]) -> int:
    return -1 if sum(abc[i] > abc[j] for i in range(3) for j in range(i + 1, 3)) % 2 else 1


def _field_bit(flavor: str, spin: int, color: int) -> int:
    return (0 if flavor == "u" else 12) + 3 * int(spin) + int(color)


def _baryon_poly(flavor: str, external: np.ndarray, diquark: np.ndarray = _G) -> Polynomial:
    ext = np.asarray(external, dtype=np.complex128)
    pair = np.asarray(diquark, dtype=np.complex128)
    major, minor = ("u", "d") if flavor == "p" else ("d", "u")
    result: Polynomial = {}
    for abc in permutations(range(3)):
        a, b, c = abc
        csgn = _eps3(abc)
        for alpha in range(4):
            if abs(ext[alpha]) < 1e-14:
                continue
            for beta in range(4):
                for delta in range(4):
                    coeff = csgn * ext[alpha] * pair[beta, delta]
                    if abs(coeff) < 1e-14:
                        continue
                    ordered = [_field_bit(major, alpha, a), _field_bit(major, beta, b), _field_bit(minor, delta, c)]
                    mask = (1 << ordered[0]) | (1 << ordered[1]) | (1 << ordered[2])
                    sgn = 1
                    seen = 0
                    for idx in ordered:
                        sgn *= _wedge_sign(seen, 1 << idx)
                        seen |= 1 << idx
                    if sgn:
                        result[mask] = result.get(mask, 0j) + sgn * coeff
    return {m: v for m, v in result.items() if abs(v) >= 1e-14}


def _spin_states() -> tuple[np.ndarray, np.ndarray]:
    from blending_conventions import PROJECTORS
    pplus = np.asarray(P_PLUS, dtype=np.complex128)
    spin3 = np.asarray(PROJECTORS["p3"], dtype=np.complex128)
    states = []
    for proj in ((pplus + spin3) / 2.0, (pplus - spin3) / 2.0):
        vals, vecs = np.linalg.eigh(proj)
        st = vecs[:, int(np.argmax(vals))]
        piv = int(np.argmax(np.abs(st)))
        st *= np.exp(-1j * np.angle(st[piv]))
        states.append(st.conj())
    return states[0], states[1]


SPIN_UP, SPIN_DOWN = _spin_states()


def build_laph_operator_components() -> dict[str, list[Polynomial]]:
    pu, pd = _baryon_poly("p", SPIN_UP), _baryon_poly("p", SPIN_DOWN)
    nu, nd = _baryon_poly("n", SPIN_UP), _baryon_poly("n", SPIN_DOWN)

    d_mid: Polynomial = {}
    _poly_add(d_mid, _poly_mul(pu, nd), 1.0 / np.sqrt(2.0))
    _poly_add(d_mid, _poly_mul(pd, nu), 1.0 / np.sqrt(2.0))

    he3_list = []
    eye4 = np.eye(4, dtype=np.complex128)
    for ext in (SPIN_UP, SPIN_DOWN):
        res: Polynomial = {}
        for alpha in range(4):
            for beta in range(4):
                c = _G[alpha, beta]
                if abs(c) < 1e-14:
                    continue
                pm = _baryon_poly("p", eye4[alpha], _G_MINUS)
                np_ = _baryon_poly("n", eye4[beta], _G_PLUS)
                pp = _baryon_poly("p", ext, _G_PLUS)
                _poly_add(res, _poly_mul(_poly_mul(pm, np_), pp), c)
        he3_list.append(res)

    he4_poly = _poly_scale(_poly_mul(_poly_mul(_poly_mul(pu, pd), nu), nd), 1.0 / np.sqrt(24.0))

    return {
        "p": [pu, pd],
        "n": [nu, nd],
        "D": [_poly_mul(pu, nu), d_mid, _poly_mul(pd, nd)],
        "He3": he3_list,
        "He4": [he4_poly],
    }


def mask_to_tuple(mask: int) -> tuple[int, ...]:
    return tuple(i for i in range(12) if (mask >> i) & 1)


def polynomial_to_terms(poly: Polynomial) -> list[dict[str, object]]:
    terms = []
    for mask, coeff in sorted(poly.items()):
        u_t = mask_to_tuple(mask & 0xFFF)
        d_t = mask_to_tuple((mask >> 12) & 0xFFF)
        terms.append({"u": u_t, "d": d_t, "coefficient": complex(coeff)})
    return terms


# ============================================================
# Part C: 2024-MethodB + 精确余子式导数 Contractor (对齐 NuclearContractor)
# ============================================================

def _batch_det_and_cofactor(S: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    批量计算 M 个 n x n 子矩阵的 (行列式 det, 余子式矩阵 cof)：
      满足 delta det(M) = sum_{ij} cof[i, j] * delta M[i, j]
      对 n <= 3 使用无除法解析公式（奇异矩阵也精确）；
      对 n >= 4 优先批量 inv（奇异/病态样本自动回退到精确 SVD 共轭公式）。
    """
    M = rows.shape[0]
    if M == 0:
        return np.zeros((0,), dtype=np.complex128), np.zeros((0, 0, 0), dtype=np.complex128)
    n = rows.shape[1]
    if n == 0:
        return np.ones((M,), dtype=np.complex128), np.zeros((M, 0, 0), dtype=np.complex128)

    mats = S[rows[:, :, None], cols[:, None, :]]  # (M, n, n)

    if n == 1:
        return mats[:, 0, 0].copy(), np.ones((M, 1, 1), dtype=np.complex128)

    if n == 2:
        a, b = mats[:, 0, 0], mats[:, 0, 1]
        c, d = mats[:, 1, 0], mats[:, 1, 1]
        dets = a * d - b * c
        cofs = np.empty((M, 2, 2), dtype=np.complex128)
        cofs[:, 0, 0], cofs[:, 0, 1] = d, -c
        cofs[:, 1, 0], cofs[:, 1, 1] = -b, a
        return dets, cofs

    if n == 3:
        m = mats
        c00 = m[:, 1, 1] * m[:, 2, 2] - m[:, 1, 2] * m[:, 2, 1]
        c01 = -(m[:, 1, 0] * m[:, 2, 2] - m[:, 1, 2] * m[:, 2, 0])
        c02 = m[:, 1, 0] * m[:, 2, 1] - m[:, 1, 1] * m[:, 2, 0]
        c10 = -(m[:, 0, 1] * m[:, 2, 2] - m[:, 0, 2] * m[:, 2, 1])
        c11 = m[:, 0, 0] * m[:, 2, 2] - m[:, 0, 2] * m[:, 2, 0]
        c12 = -(m[:, 0, 0] * m[:, 2, 1] - m[:, 0, 1] * m[:, 2, 0])
        c20 = m[:, 0, 1] * m[:, 1, 2] - m[:, 0, 2] * m[:, 1, 1]
        c21 = -(m[:, 0, 0] * m[:, 1, 2] - m[:, 0, 2] * m[:, 1, 0])
        c22 = m[:, 0, 0] * m[:, 1, 1] - m[:, 0, 1] * m[:, 1, 0]
        dets = m[:, 0, 0] * c00 + m[:, 0, 1] * c01 + m[:, 0, 2] * c02
        cofs = np.stack([
            np.stack([c00, c01, c02], axis=1),
            np.stack([c10, c11, c12], axis=1),
            np.stack([c20, c21, c22], axis=1),
        ], axis=1)
        return dets, cofs

    # n >= 4：先用条件数筛出良态矩阵批量 inv，奇异/病态矩阵回退 SVD 精确余子式
    dets = np.linalg.det(mats)
    cofs = np.empty((M, n, n), dtype=np.complex128)
    norms = np.linalg.norm(mats, axis=(1, 2))
    good = np.abs(dets) > (1e-11 * (norms ** n) + 1e-30)

    if np.any(good):
        invs = np.linalg.inv(mats[good])
        cofs[good] = dets[good, None, None] * np.transpose(invs, (0, 2, 1))

    if not np.all(good):
        for idx in np.flatnonzero(~good):
            U, s, Vh = np.linalg.svd(mats[idx])
            duv = np.linalg.det(U) * np.linalg.det(Vh)
            # cof_diag[k] = prod_{j != k} s[j]
            cof_diag = np.array([np.prod(np.delete(s, k)) for k in range(n)], dtype=np.complex128)
            cofs[idx] = duv * ((U.conj() * cof_diag[None, :]) @ Vh.conj())

    return dets, cofs


class MethodBContractor:
    """
    纯 Python 版共享余子式 + Schwartz-Zippel 去重轻核收缩器，
    接口与逻辑 1-to-1 对齐课题组 C++ NuclearContractor。
    """

    def __init__(self, components: list[Polynomial], sz_trials: int = 8, sz_seed: int = 2025):
        from nuclear_5_correlator_benchmark import preprocess_2024_method_b
        self.n_groups = len(components)
        self._preprocs = []

        # 注意约定：sink 用原系数 c_alpha；source 用 Dirac 伴随共轭系数 c_beta^*
        # 在 preprocess_2024_method_b 中，它对 sink_terms 取 conj、对 source_terms 取原值；
        # 故此处传入 conj(c) 作为 sink_terms、原值 c 作为 source_terms 即可等价于 c_sink * conj(c_src)!
        # Wait：若令 A=c，传入 source_terms=[原值], sink_terms=[原值] 时 preprocess 算的是 conj(sink)*source，
        # 这正是我们需要的 sum_{sink, source} c_sink * conj(c_source) 的共轭转置?
        # 仔细核对：若 C = sum c_sink * conj(c_src) * det(S)，令传入 preprocess 的:
        #   arg_sink 系数为 conj(c) -> preprocess 再取 conj -> 得到 c_sink!
        #   arg_source 系数为 conj(c) -> preprocess 不取 conj -> 得到 conj(c_src)!
        # 完美！这样精确得到 c_sink * conj(c_source)！
        for g_idx, poly in enumerate(components):
            raw_terms = polynomial_to_terms(poly)
            conj_terms = [
                {"u": t["u"], "d": t["d"], "coefficient": np.conj(t["coefficient"])}
                for t in raw_terms
            ]
            pre = preprocess_2024_method_b(
                source_terms=conj_terms,
                sink_terms=conj_terms,
                dimension=12,
                trials=sz_trials,
                sz_seed=sz_seed + g_idx * 101,
            )
            self._preprocs.append({
                "pre": pre,
                "n_raw_terms": len(raw_terms),
                "theta_T": pre["theta_csr"].T.tocsr(),
            })

    def summary_stats(self) -> dict[str, int | float]:
        raw = sum(p["n_raw_terms"] for p in self._preprocs)
        logical = sum(2 * (p["n_raw_terms"] ** 2) for p in self._preprocs)
        unique_z = sum(
            p["pre"]["zeta_u_rows"].shape[0] + p["pre"]["zeta_d_rows"].shape[0]
            for p in self._preprocs
        )
        return {
            "groups": self.n_groups,
            "raw_terms_sum": raw,
            "logical_dets": logical,
            "unique_zeta": unique_z,
            "reuse_factor": logical / max(unique_z, 1),
        }

    def _eval_group_c2_and_envs(
        self,
        g_idx: int,
        su: np.ndarray,
        sd: np.ndarray,
        need_envs: bool,
    ) -> tuple[complex, np.ndarray | None, np.ndarray | None]:
        item = self._preprocs[g_idx]
        pre = item["pre"]
        theta_csr = pre["theta_csr"]
        if theta_csr.nnz == 0:
            z12 = np.zeros((12, 12), dtype=np.complex128) if need_envs else None
            return 0.0 + 0.0j, z12, z12

        u_rows, u_cols = pre["zeta_u_rows"], pre["zeta_u_cols"]
        d_rows, d_cols = pre["zeta_d_rows"], pre["zeta_d_cols"]

        if need_envs:
            det_u, cof_u = _batch_det_and_cofactor(su, u_rows, u_cols)
            det_d, cof_d = _batch_det_and_cofactor(sd, d_rows, d_cols)
        else:
            from nuclear_5_correlator_benchmark import batch_determinants_scaled
            ph_u, lu = batch_determinants_scaled(su, u_rows, u_cols)
            ph_d, ld = batch_determinants_scaled(sd, d_rows, d_cols)
            det_u = np.where(np.isfinite(lu), ph_u * np.exp(np.where(np.isfinite(lu), lu, 0.0)), 0.0 + 0.0j)
            det_d = np.where(np.isfinite(ld), ph_d * np.exp(np.where(np.isfinite(ld), ld, 0.0)), 0.0 + 0.0j)

        alpha_u = theta_csr @ det_d  # dC2 / d(det_u)
        c2 = complex(np.dot(det_u, alpha_u))
        if not need_envs:
            return c2, None, None

        beta_d = item["theta_T"] @ det_u  # dC2 / d(det_d)
        env_u = np.zeros((12, 12), dtype=np.complex128)
        env_d = np.zeros((12, 12), dtype=np.complex128)
        np.add.at(env_u, (u_rows[:, :, None], u_cols[:, None, :]), alpha_u[:, None, None] * cof_u)
        np.add.at(env_d, (d_rows[:, :, None], d_cols[:, None, :]), beta_d[:, None, None] * cof_d)
        return c2, env_u, env_d

    def contract(
        self,
        su: np.ndarray,
        sd: np.ndarray,
        ku: np.ndarray | None = None,
        kd: np.ndarray | None = None,
        *,
        derivatives: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c2_arr = np.zeros((self.n_groups,), dtype=np.complex128)
        ci_u_arr = np.zeros((self.n_groups,), dtype=np.complex128)
        ci_d_arr = np.zeros((self.n_groups,), dtype=np.complex128)
        for g in range(self.n_groups):
            c2, eu, ed = self._eval_group_c2_and_envs(g, su, sd, need_envs=derivatives)
            c2_arr[g] = c2
            if derivatives:
                if ku is not None:
                    ci_u_arr[g] = np.sum(eu * ku)
                if kd is not None:
                    ci_d_arr[g] = np.sum(ed * kd)
        return c2_arr, ci_u_arr, ci_d_arr

    def contract_batch(
        self,
        su: np.ndarray,
        sd: np.ndarray,
        ku: np.ndarray,
        kd: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_ins = ku.shape[0]
        c2_arr = np.zeros((self.n_groups,), dtype=np.complex128)
        ci_u_arr = np.zeros((n_ins, self.n_groups), dtype=np.complex128)
        ci_d_arr = np.zeros((n_ins, self.n_groups), dtype=np.complex128)
        for g in range(self.n_groups):
            c2, eu, ed = self._eval_group_c2_and_envs(g, su, sd, need_envs=True)
            c2_arr[g] = c2
            ci_u_arr[:, g] = np.einsum("ij,nij->n", eu, ku)
            ci_d_arr[:, g] = np.einsum("ij,nij->n", ed, kd)
        return c2_arr, ci_u_arr, ci_d_arr
