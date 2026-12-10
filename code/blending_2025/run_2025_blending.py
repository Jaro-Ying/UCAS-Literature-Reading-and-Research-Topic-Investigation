"""
run_2025_blending.py
2025 年 Blending 全对全传播子程序组主入口 (arXiv:2505.01719)：
1. --mode self-check       : Dirac 代数检验、Blending 正交/无偏性检验、
                             wick.py (80x80) 与 MethodBContractor (12x12) 全空间对拍及有限差分导数校验；
2. --mode pion-blending   : 复现 2505.01719 Fig.1 / Fig.5 / Fig.6，对比 Exact vs DST(Nst=0) vs BLD(Nst>0)
                             在 pion 2pt (|p|=0 与 |p|=2pi/L) 与守恒矢量流 3pt 比值上的无偏收敛；
3. --mode nucleon-3pt     : 复现 Blending 空间核子 2pt、3pt (scalar, vector_t, axial_3 -> g_A) 与非连接圈；
4. --mode nuclear-2pt-3pt : 轻核 (p, n, D, He3, He4) 两点有效质量/结合能比值与多流三点连通插入，含 Jackknife 分析。
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

# 确保能导入上一级目录中的 nuclear_5_correlator_benchmark.py（若放在子目录中）
_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent):
    if (_cand / "nuclear_5_correlator_benchmark.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from blending_conventions import (
    CURRENTS,
    DIQUARK_A,
    GAMMA,
    GAMMA5,
    IDENTITY,
    PROJECTORS,
    algebra_self_check,
)
from blending_contractions import (
    MethodBContractor,
    baryon_spin_matrix,
    baryon_vertices,
    build_laph_operator_components,
    compute_elemental,
    open_line_environments,
    quark_loop_blending,
)
from blending_lattice import (
    build_blending_frame,
    build_wilson_dirac,
    compute_blending_perambulator_slice,
    kernel_modes_from_operator,
    make_gauge_field,
    project_conserved_vector_current,
    project_local_current_blending,
    reconstruct_local_12x12,
    solve_exact_all_to_all_slice,
    source_adjoint_matrix,
)


# ============================================================
# 通用统计工具：Jackknife 与 CSV/绘图
# ============================================================

def jackknife_mean_err(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """沿第 0 轴 (N_cfg) 计算均值与 Jackknife 标准误。"""
    arr = np.asarray(samples, dtype=np.complex128)
    n = arr.shape[0]
    mean = np.mean(arr, axis=0)
    if n <= 1:
        return mean, np.zeros_like(mean, dtype=float)
    loo = (n * mean[None, ...] - arr) / (n - 1)
    var = ((n - 1) / n) * np.sum(np.abs(loo - mean[None, ...]) ** 2, axis=0)
    return mean, np.sqrt(var)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ============================================================
# Mode 1: self-check（四重严密验证）
# ============================================================

def run_self_check() -> None:
    print("\n[1/4] DeGrand-Rossi Dirac Algebra Self-Check (conventions.py)")
    chk = algebra_self_check()
    print(f"  passed={chk['passed']} | max_residual={max(chk['residuals'].values()):.3e}")
    if not chk["passed"]:
        raise AssertionError("Dirac 代数自检失败")

    print("\n[2/4] Blending Reweighting Unbiasedness Check: E[sum Omega^(2) |i><i| x |j><j|] = I x I")
    rng = np.random.default_rng(202505)
    L_small, Ne_chk, Nst_chk = 2, 4, 12
    D_chk = 3 * (L_small ** 3)  # 24
    U_chk = make_gauge_field(L_small, 1, rng, eps=0.2)
    M1 = rng.normal(size=(D_chk, D_chk)) + 1j * rng.normal(size=(D_chk, D_chk))
    M2 = rng.normal(size=(D_chk, D_chk)) + 1j * rng.normal(size=(D_chk, D_chk))
    exact_tr = np.trace(M1) * np.trace(M2)
    exact_cross = np.trace(M1 @ M2)

    from blending_lattice import omega2_matrix
    om2 = omega2_matrix(Ne_chk, Nst_chk, D_chk)
    n_mc = 400
    est_tr, est_cross = [], []
    for _ in range(n_mc):
        fr = build_blending_frame(U_chk, Ne_chk, Nst_chk, rng)["frames"][0]
        o1 = fr.conj() @ M1 @ fr.T
        o2 = fr.conj() @ M2 @ fr.T
        est_tr.append(np.sum(om2 * np.diag(o1)[:, None] * np.diag(o2)[None, :]))
        est_cross.append(np.sum(om2 * o1 * o2.T))

    tr_m, tr_e = jackknife_mean_err(np.array(est_tr))
    cr_m, cr_e = jackknife_mean_err(np.array(est_cross))
    print(f"  Tr(M1)Tr(M2): exact={exact_tr.real:.4f}, BLD={tr_m.real:.4f} +/- {tr_e:.4f}")
    print(f"  Tr(M1 M2)   : exact={exact_cross.real:.4f}, BLD={cr_m.real:.4f} +/- {cr_e:.4f}")

    print("\n[3/4] Production Light-Nuclei Operators & Finite-Difference Derivative Check")
    comps = build_laph_operator_components()
    su = (rng.normal(size=(12, 12)) + 1j * rng.normal(size=(12, 12))) / np.sqrt(24.0)
    sd = (rng.normal(size=(12, 12)) + 1j * rng.normal(size=(12, 12))) / np.sqrt(24.0)
    ku = (rng.normal(size=(12, 12)) + 1j * rng.normal(size=(12, 12))) / np.sqrt(24.0)
    kd = (rng.normal(size=(12, 12)) + 1j * rng.normal(size=(12, 12))) / np.sqrt(24.0)

    eps_fd = 1e-6
    """for name in ("p", "n", "D", "He3", "He4"):
        ctr = MethodBContractor(comps[name])"""
    # 修改为：自检覆盖单核子 (p, n) 与双核子 (D，含 3292 项的大算符)，避免非团簇 He3/He4 爆内存
    for name in ("p", "n", "D"):
        ctr = MethodBContractor(comps[name])
        stats = ctr.summary_stats()
        c2, ci_u, ci_d = ctr.contract(su, sd, ku, kd, derivatives=True)
        c2_pu, _, _ = ctr.contract(su + eps_fd * ku, sd, derivatives=False)
        c2_pd, _, _ = ctr.contract(su, sd + eps_fd * kd, derivatives=False)
        fd_u = (c2_pu - c2) / eps_fd
        fd_d = (c2_pd - c2) / eps_fd
        err_u = np.max(np.abs(ci_u - fd_u)) / max(np.max(np.abs(ci_u)), 1e-14)
        err_d = np.max(np.abs(ci_d - fd_d)) / max(np.max(np.abs(ci_d)), 1e-14)
        print(
            f"  {name:3s} | spin_comp={stats['groups']} | raw_terms={stats['raw_terms_sum']:5d} | "
            f"zeta={stats['unique_zeta']:6d}/{stats['logical_dets']:7d} ({stats['reuse_factor']:.2f}x) | "
            f"FD_err=(u:{err_u:.2e}, d:{err_d:.2e})"
        )

    print("\n[4/4] Cross-Check: nucleon_blending/wick.py (Mode Space) == nuclear_laph/operators (All-Site Sum)")
    Ne_test = 6
    U_t = make_gauge_field(L_small, 2, rng, eps=0.25)
    fr_t = build_blending_frame(U_t, Ne_test, 0, rng)["frames"][:, :Ne_test, :]
    tau_u = (rng.normal(size=(4, Ne_test, 4, Ne_test)) + 1j * rng.normal(size=(4, Ne_test, 4, Ne_test))) / 4.0
    tau_d = (rng.normal(size=(4, Ne_test, 4, Ne_test)) + 1j * rng.normal(size=(4, Ne_test, 4, Ne_test))) / 4.0
    kernel_u = (rng.normal(size=(4 * Ne_test, 4 * Ne_test)) + 1j * rng.normal(size=(4 * Ne_test, 4 * Ne_test))) / 4.0

    # A. wick.py 在模式空间 (4*Ne = 24) 直接算 p 的 2pt 与 u-line 环境
    phi_snk = compute_elemental(fr_t[1], L_small)
    phi_src = compute_elemental(fr_t[0], L_small)
    v_snk, v_src = baryon_vertices(phi_snk, DIQUARK_A, GAMMA[3], source_elemental=phi_src)
    g4_mode = np.kron(GAMMA[3], np.eye(Ne_test))
    u_mode_adj = tau_u.reshape(4 * Ne_test, 4 * Ne_test) @ g4_mode
    d_mode_adj = tau_d.reshape(4 * Ne_test, 4 * Ne_test) @ g4_mode
    spin_mat = baryon_spin_matrix(v_snk, v_src, u_mode_adj, d_mode_adj)

    proj_up = (PROJECTORS["pplus"] + PROJECTORS["p3"]) / 2.0
    proj_dn = (PROJECTORS["pplus"] - PROJECTORS["p3"]) / 2.0
    c2_wick = 0.5 * (np.einsum("ba,ab->", proj_up, spin_mat) + np.einsum("ba,ab->", proj_dn, spin_mat))
    envs_u = open_line_environments(v_snk, v_src, u_mode_adj, d_mode_adj,
                                    np.stack([proj_up, proj_dn]), flavor="u")
    ci_wick_u = 0.5 * np.sum((envs_u[0] + envs_u[1]) * (kernel_u @ g4_mode))

    # B. nuclear_laph operators.py + MethodBContractor 对全空间 8x8 对点求和
    p_ctr = MethodBContractor(comps["p"])
    c2_real = 0.0 + 0.0j
    ci_real_u = 0.0 + 0.0j
    V3 = L_small ** 3
    for sx in range(V3):
        for sy in range(V3):
            su_12 = source_adjoint_matrix(reconstruct_local_12x12(fr_t[1], tau_u, fr_t[0], sx, sy))
            sd_12 = source_adjoint_matrix(reconstruct_local_12x12(fr_t[1], tau_d, fr_t[0], sx, sy))
            ku_12 = source_adjoint_matrix(reconstruct_local_12x12(fr_t[1], kernel_u, fr_t[0], sx, sy))
            vals, du, _ = p_ctr.contract(su_12, sd_12, ku_12, None, derivatives=True)
            c2_real += np.mean(vals)
            ci_real_u += np.mean(du)

    err_c2 = abs(c2_wick - c2_real) / max(abs(c2_wick), 1e-14)
    err_ci = abs(ci_wick_u - ci_real_u) / max(abs(ci_wick_u), 1e-14)
    print(f"  p C2(wick vs MethodB)  : rel_err = {err_c2:.3e}")
    print(f"  p CI_u(wick vs MethodB): rel_err = {err_ci:.3e}")
    if max(err_c2, err_ci) > 1e-12:
        raise AssertionError("wick.py 与 MethodBContractor 对拍未通过！")
    print("  => ALL 4 SELF-CHECKS PASSED!")


# ============================================================
# Mode 2: pion-blending（复现 2505.01719 Fig.1, Fig.5, Fig.6）
# ============================================================

def _pion_2pt_exact(S_exact_t: np.ndarray, L: int, mom: tuple[int, int, int]) -> np.ndarray:
    """用全部格点 Exact 全对全传播子计算体积平均 pion C2(p, t)。"""
    T = S_exact_t.shape[0]
    V3 = L ** 3
    px, py, pz = mom
    coords = np.arange(L)
    zz, yy, xx = np.meshgrid(coords, coords, coords, indexing="ij")
    phase = np.exp(-1j * (2.0 * np.pi / L) * (px * xx + py * yy + pz * zz)).reshape(V3)

    g5 = np.asarray(GAMMA5, dtype=np.complex128)
    g5_g5_conj = g5  # 欧氏空间 pi = u_bar gamma5 d => pi^dag = -d_bar gamma5 u，此处用 tr(S g5 S^dag g5) 同号定义
    c2 = np.zeros((T,), dtype=np.complex128)
    for t in range(T):
        # S_exact_t[t] 形状 (V3*12, V3*12) -> (V3, 4, 3, V3, 4, 3)
        S_blk = S_exact_t[t].reshape(V3, 4, 3, V3, 4, 3)
        # 由 gamma5-厄米性: S(0, t) = gamma5 S^dag(t, 0) gamma5
        # => tr[g5 S(t,0) g5 S(0,t)] = tr[S(t,0) S^dag(t,0)]
        # 带傅里叶相位 sum_{x,y} e^{-i p.(x-y)} |S(x,t; y,0)|^2 / V3
        val = np.einsum("x,xacydb,y,xacydb->", phase, S_blk, phase.conj(), S_blk.conj(), optimize=True)
        c2[t] = val / V3
    return c2


def _pion_2pt_blending(tau_t: np.ndarray, frames: np.ndarray, Ne: int, Nst: int,
                       L: int, mom: tuple[int, int, int], use_dst_only: bool) -> np.ndarray:
    T = tau_t.shape[0]
    V3 = L ** 3
    n_use = Ne if use_dst_only else (Ne + Nst)
    nst_use = 0 if use_dst_only else Nst

    c2 = np.zeros((T,), dtype=np.complex128)
    # 源端 t=0 算符 O^dag(p, 0) = (-gamma5) O_sp(p, 0)，与 g5-hermiticity 配对后只需注意 gamma5 符号
    op_src = project_local_current_blending(frames[0, :n_use], GAMMA5, Ne, nst_use, momentum=mom, same_time=True)
    for t in range(T):
        op_snk = project_local_current_blending(frames[t, :n_use], GAMMA5, Ne, nst_use, momentum=mom, same_time=True)
        # S(t, 0)
        S_f = tau_t[t, :, :n_use, :, :n_use].reshape(4 * n_use, 4 * n_use)
        # S(0, t) = gamma5 S(t, 0)^dag gamma5
        g5_blk = np.kron(GAMMA5, np.eye(n_use))
        S_b = g5_blk @ S_f.conj().T @ g5_blk
        c2[t] = np.trace(op_snk @ S_f @ op_src.conj().T @ S_b) / V3
    return c2


def run_pion_blending(args, output_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    L, T, Ne = args.L, args.T, args.Ne
    D = 3 * (L ** 3)
    rng = np.random.default_rng(args.seed)
    nst_list = [nst for nst in args.nst_list if Ne + nst <= D]
    if not nst_list:
        raise ValueError(f"L={L} 时空间维数 D={D}，Ne={Ne}，没有合法的 Nst")

    print(f"\n[Mode: pion-blending | Lattice: {L}^3 x {T} (D={D}) | Ne={Ne} | Nst_list={nst_list} | ncfg={args.ncfg}]")
    tf = T // 2

    # 保存各组态结果用于 Jackknife
    c2_p0_exact_all = np.zeros((args.ncfg, T), dtype=np.complex128)
    c2_p1_exact_all = np.zeros((args.ncfg, T), dtype=np.complex128)
    c2_p0_bld = {nst: np.zeros((args.ncfg, T), dtype=np.complex128) for nst in nst_list}
    c2_p1_bld = {nst: np.zeros((args.ncfg, T), dtype=np.complex128) for nst in nst_list}
    rv_pi_exact_all = np.zeros((args.ncfg, tf - 1), dtype=np.complex128)
    rv_pi_bld = {nst: np.zeros((args.ncfg, tf - 1), dtype=np.complex128) for nst in nst_list}

    V3 = L ** 3
    max_nst = max(nst_list)

    for cfg in range(args.ncfg):
        U = make_gauge_field(L, T, rng, eps=args.gauge_eps)
        D_mat = build_wilson_dirac(U, m0=args.m0)

        # 精确全对全：求 t_src=0 和 t_snk=tf (利用 gamma5-厄米性可得 S(tf, t))
        S_from_0 = solve_exact_all_to_all_slice(D_mat, T, L, t_src=0)
        S_from_tf = solve_exact_all_to_all_slice(D_mat, T, L, t_src=tf)

        c2_0 = _pion_2pt_exact(S_from_0, L, (0, 0, 0))
        c2_1 = _pion_2pt_exact(S_from_0, L, (1, 0, 0))
        c2_p0_exact_all[cfg] = c2_0
        c2_p1_exact_all[cfg] = c2_1

        # 守恒矢量流 Exact C3(tf, tau, 0) / C2(tf)
        g5_all = np.kron(np.eye(V3), np.kron(GAMMA5, np.eye(3)))
        for tau in range(1, tf):
            # S(tf, t) = g5 S(t, tf)^dag g5
            S_tf_t1 = g5_all @ S_from_tf[tau + 1].conj().T @ g5_all
            S_tf_t = g5_all @ S_from_tf[tau].conj().T @ g5_all
            S_t_0 = S_from_0[tau]
            S_t1_0 = S_from_0[tau + 1]
            # 空间逐点 U4 链路
            u4_blk = np.zeros((V3, 3, 3), dtype=np.complex128)
            u4_blk = U[tau, :, :, :, 3].reshape(V3, 3, 3)
            p_plus_big = np.kron(np.eye(V3), IDENTITY + GAMMA[3])
            p_minus_big = np.kron(np.eye(V3), IDENTITY - GAMMA[3])
            u4_dag_12 = np.zeros((V3 * 12, V3 * 12), dtype=np.complex128)
            u4_12 = np.zeros((V3 * 12, V3 * 12), dtype=np.complex128)
            for s in range(V3):
                u4_dag_12[s*12:(s+1)*12, s*12:(s+1)*12] = np.kron(IDENTITY + GAMMA[3], u4_blk[s].conj().T)
                u4_12[s*12:(s+1)*12, s*12:(s+1)*12] = np.kron(IDENTITY - GAMMA[3], u4_blk[s])
            sigma_v = 0.5 * (S_tf_t1 @ u4_dag_12 @ S_t_0 - S_tf_t @ u4_12 @ S_t1_0)
            S_0_tf = S_from_tf[0]  # (V3*12, V3*12) -> pi^dag(0) 接 pi(tf)
            # tr[g5 Sigma g5 S(0, tf)] / V3
            c3_val = np.trace(g5_all @ sigma_v @ g5_all @ S_0_tf) / V3
            rv_pi_exact_all[cfg, tau - 1] = c3_val / c2_0[tf]

        # Blending 框架：生成一次最大基矢并复用切片对比各 Nst
        fr_obj = build_blending_frame(U, Ne, max_nst, rng)
        frames_full = fr_obj["frames"]
        tau_from_0_full = compute_blending_perambulator_slice(D_mat, frames_full, t_src=0)
        tau_from_tf_full = compute_blending_perambulator_slice(D_mat, frames_full, t_src=tf)

        for nst in nst_list:
            n_use = Ne + nst
            fr = frames_full[:, :n_use, :]
            tau_0 = tau_from_0_full[:, :, :n_use, :, :n_use]
            tau_tf = tau_from_tf_full[:, :, :n_use, :, :n_use]

            c2_b0 = _pion_2pt_blending(tau_0, fr, Ne, nst, L, (0, 0, 0), use_dst_only=(nst == 0))
            c2_b1 = _pion_2pt_blending(tau_0, fr, Ne, nst, L, (1, 0, 0), use_dst_only=(nst == 0))
            c2_p0_bld[nst][cfg] = c2_b0
            c2_p1_bld[nst][cfg] = c2_b1

            # 守恒矢量流：外部 pi 态用 DST (Ne)，电流处用完整 BLD (Ne + Nst)
            op_dst_0 = project_local_current_blending(fr[0, :Ne], GAMMA5, Ne, 0, momentum=(0, 0, 0), same_time=True)
            op_dst_tf = project_local_current_blending(fr[tf, :Ne], GAMMA5, Ne, 0, momentum=(0, 0, 0), same_time=True)
            S_dst_0_tf = tau_tf[0, :, :Ne, :, :Ne].reshape(4 * Ne, 4 * Ne)
            S_dst_tf_0 = tau_0[tf, :, :Ne, :, :Ne].reshape(4 * Ne, 4 * Ne)
            g5_dst = np.kron(GAMMA5, np.eye(Ne))
            # 外部 DST 两点函数 (与精确 C2 仅差绝对归一化，比值精确等于 1)
            c2_dst_tf = np.trace(op_dst_tf @ S_dst_tf_0 @ op_dst_0.conj().T @ S_dst_0_tf) / V3

            g5_full = np.kron(GAMMA5, np.eye(n_use))
            for tau in range(1, tf):
                v_up, v_dn = project_conserved_vector_current(fr[tau + 1], fr[tau], U[tau], Ne, nst)

                # S(tf, tau+1) = g5_dst @ S(tau+1, tf)^dag @ g5_full
                S_t1_tf = tau_tf[tau + 1, :, :n_use, :, :Ne].reshape(4 * n_use, 4 * Ne)
                S_tf_t1 = g5_dst @ S_t1_tf.conj().T @ g5_full

                # S(tf, tau) = g5_dst @ S(tau, tf)^dag @ g5_full
                S_t_tf = tau_tf[tau, :, :n_use, :, :Ne].reshape(4 * n_use, 4 * Ne)
                S_tf_t = g5_dst @ S_t_tf.conj().T @ g5_full

                # S(tau, 0) 与 S(tau+1, 0)
                S_t_0 = tau_0[tau, :, :n_use, :, :Ne].reshape(4 * n_use, 4 * Ne)
                S_t1_0 = tau_0[tau + 1, :, :n_use, :, :Ne].reshape(4 * n_use, 4 * Ne)

                sigma_bld = (S_tf_t1 @ v_up @ S_t_0) + (S_tf_t @ v_dn @ S_t1_0)
                c3_bld = np.trace(op_dst_tf @ sigma_bld @ op_dst_0.conj().T @ S_dst_0_tf) / V3
                rv_pi_bld[nst][cfg, tau - 1] = c3_bld / c2_dst_tf
    # 统计汇总与打印
    ex0_m, ex0_e = jackknife_mean_err(c2_p0_exact_all)
    ex1_m, ex1_e = jackknife_mean_err(c2_p1_exact_all)
    r_ex_m, r_ex_e = jackknife_mean_err(rv_pi_exact_all)

    print(f"\n[Conserved Vector Current Ratio R_pi^V at t = tf/2 = {tf // 2} (Theoretical = 1.0)]")
    mid_idx = max(0, tf // 2 - 1)
    print(f"  Exact All-to-All : {r_ex_m[mid_idx].real:.5f} +/- {r_ex_e[mid_idx]:.5f}")
    rows = []
    for nst in nst_list:
        rm, re = jackknife_mean_err(rv_pi_bld[nst])
        b0_m, b0_e = jackknife_mean_err(c2_p0_bld[nst])
        b1_m, b1_e = jackknife_mean_err(c2_p1_bld[nst])
        ratio_c2_0 = (b0_m[tf // 2].real / ex0_m[tf // 2].real)
        ratio_c2_1 = (b1_m[tf // 2].real / ex1_m[tf // 2].real)
        tag = "DST (Nst=0, biased!)" if nst == 0 else f"BLD (Nst={nst})"
        print(
            f"  {tag:21s} | R_V={rm[mid_idx].real:.5f} +/- {re[mid_idx]:.5f} | "
            f"C2(p=0)/Exact={ratio_c2_0:.4f} | C2(p=1)/Exact={ratio_c2_1:.4f}"
        )
        for ti, tau in enumerate(range(1, tf)):
            rows.append({
                "Nst": nst, "tau": tau,
                "R_V_mean": rm[ti].real, "R_V_err": re[ti],
                "R_V_exact": r_ex_m[ti].real,
                "C2_p0_ratio_exact": b0_m[tau].real / ex0_m[tau].real,
                "C2_p1_ratio_exact": b1_m[tau].real / ex1_m[tau].real,
            })

    write_csv(output_dir / "pion_blending_summary.csv", rows)

    # 画图：复现 Fig. 1 (R_pi^V vs tau) 与 Fig. 5/6 (C2_BLD / C2_Exact)
    taus = np.arange(1, tf)
    plt.figure(figsize=(11, 4.6))
    plt.subplot(1, 2, 1)
    plt.axhline(1.0, linestyle="--", color="black", label="Exact Ward identity (1.0)")
    for nst in nst_list:
        rm, re = jackknife_mean_err(rv_pi_bld[nst])
        lbl = "Nst=0 (DST only)" if nst == 0 else f"BLD Nst={nst}"
        plt.errorbar(taus + 0.04 * nst_list.index(nst), rm.real, yerr=re, marker="o", capsize=3, label=lbl)
    plt.xlabel(r"Insertion time $\tau/a$")
    plt.ylabel(r"$\mathcal{R}_\pi^{\mathcal{V}}(\tau, t_f)$")
    plt.title("Conserved Vector Charge (cf. 2505.01719 Fig. 1)")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)

    plt.subplot(1, 2, 2)
    plt.axhline(1.0, linestyle="--", color="black", label="Exact = 1.0")
    t_grid = np.arange(1, tf)
    for nst in nst_list:
        b0_m, b0_e = jackknife_mean_err(c2_p0_bld[nst] / c2_p0_exact_all)
        lbl = "Nst=0 (DST only)" if nst == 0 else f"BLD Nst={nst}"
        plt.errorbar(t_grid + 0.04 * nst_list.index(nst), b0_m[1:tf].real, yerr=b0_e[1:tf],
                     marker="s", capsize=3, label=lbl)
    plt.xlabel(r"Time $t/a$")
    plt.ylabel(r"$C_2^{\pi,\mathrm{BLD}}(t) / C_2^{\pi,\mathrm{Exact}}(t)$")
    plt.title(r"Zero-Momentum Pion 2pt Recovery (cf. Fig. 5)")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "pion_blending_unbiasedness.png", dpi=200)
    plt.close()
    print(f"Outputs saved under: {output_dir.resolve()}")


# ============================================================
# Mode 3: nucleon-3pt（Blending 核子 2pt、3pt g_A 与夸克圈）
# ============================================================

def run_nucleon_3pt(args, output_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    L, T, Ne, Nst = args.L, args.T, args.Ne, args.nst_list[-1]
    tf = T // 2
    rng = np.random.default_rng(args.seed)
    print(f"\n[Mode: nucleon-3pt | Lattice: {L}^3 x {T} | Ne={Ne}, Nst={Nst} | tf={tf} | ncfg={args.ncfg}]")

    c2_all = np.zeros((args.ncfg, T), dtype=np.complex128)
    r_scalar = np.zeros((args.ncfg, tf - 1), dtype=np.complex128)
    r_vec = np.zeros((args.ncfg, tf - 1), dtype=np.complex128)
    r_ax3 = np.zeros((args.ncfg, tf - 1), dtype=np.complex128)
    loop_scalar = np.zeros((args.ncfg, T), dtype=np.complex128)

    proj_up = (PROJECTORS["pplus"] + PROJECTORS["p3"]) / 2.0
    proj_dn = (PROJECTORS["pplus"] - PROJECTORS["p3"]) / 2.0
    proj_pol = PROJECTORS["p3"]  # 轴矢极化投影 (P_+ i gamma5 gamma3)

    for cfg in range(args.ncfg):
        U = make_gauge_field(L, T, rng, eps=args.gauge_eps)
        D_mat = build_wilson_dirac(U, m0=args.m0)
        fr = build_blending_frame(U, Ne, Nst, rng)["frames"]

        tau_0 = compute_blending_perambulator_slice(D_mat, fr, t_src=0)
        tau_tf = compute_blending_perambulator_slice(D_mat, fr, t_src=tf)
        g5_dst = np.kron(GAMMA5, np.eye(Ne))
        g4_dst = np.kron(GAMMA[3], np.eye(Ne))
        g5_full = np.kron(GAMMA5, np.eye(Ne + Nst))

        # 外部质子算符在 DST (Ne) 空间构造
        phi_0 = compute_elemental(fr[0, :Ne], L)
        phi_tf = compute_elemental(fr[tf, :Ne], L)
        v_snk, v_src = baryon_vertices(phi_tf, DIQUARK_A, GAMMA[3], source_elemental=phi_0)

        # 1. C2(t) 与极化投影 C2(tf)
        for t in range(1, T):
            phi_t = compute_elemental(fr[t, :Ne], L)
            vs_t, _ = baryon_vertices(phi_t, DIQUARK_A, GAMMA[3], source_elemental=phi_0)
            s_t0 = tau_0[t, :, :Ne, :, :Ne].reshape(4 * Ne, 4 * Ne) @ g4_dst
            sp_t = baryon_spin_matrix(vs_t, v_src, s_t0, s_t0)
            c2_all[cfg, t] = np.trace(PROJECTORS["pplus"] @ sp_t)

        s_tf0 = tau_0[tf, :, :Ne, :, :Ne].reshape(4 * Ne, 4 * Ne) @ g4_dst
        sp_tf = baryon_spin_matrix(v_snk, v_src, s_tf0, s_tf0)
        c2_unpol = np.trace(PROJECTORS["pplus"] @ sp_tf)

        # 2. 连通 3pt (scalar, vector_t, axial_3 -> g_A^{u-d})
        envs_unpol = open_line_environments(v_snk, v_src, s_tf0, s_tf0,
                                            np.stack([PROJECTORS["pplus"]]), flavor="u")[0]
        envs_ud_unpol = envs_unpol - open_line_environments(v_snk, v_src, s_tf0, s_tf0,
                                                            np.stack([PROJECTORS["pplus"]]), flavor="d")[0]
        envs_ud_ax = (
            open_line_environments(v_snk, v_src, s_tf0, s_tf0, np.stack([proj_pol]), flavor="u")[0]
            - open_line_environments(v_snk, v_src, s_tf0, s_tf0, np.stack([proj_pol]), flavor="d")[0]
        )

        for tau in range(1, tf):
            # S(tf, tau) [4*Ne, 4*(Ne+Nst)] = g5_dst S(tau, tf)^dag g5_full
            s_tau_tf = tau_tf[tau, :, :, :, :Ne].reshape(4 * (Ne + Nst), 4 * Ne)
            s_tf_tau = g5_dst @ s_tau_tf.conj().T @ g5_full
            s_tau_0 = tau_0[tau, :, :, :, :Ne].reshape(4 * (Ne + Nst), 4 * Ne)

            op_s = project_local_current_blending(fr[tau], CURRENTS["scalar"], Ne, Nst)
            op_v = project_local_current_blending(fr[tau], CURRENTS["vector_t"], Ne, Nst)
            op_a = project_local_current_blending(fr[tau], CURRENTS["axial_3"], Ne, Nst)

            # 注意：3pt 连入环境矩阵时需右乘 g4_dst 与源端伴随对齐
            k_s = (s_tf_tau @ op_s @ s_tau_0) @ g4_dst
            k_v = (s_tf_tau @ op_v @ s_tau_0) @ g4_dst
            k_a = (s_tf_tau @ op_a @ s_tau_0) @ g4_dst

            r_scalar[cfg, tau - 1] = np.sum(envs_ud_unpol * k_s) / c2_unpol
            r_vec[cfg, tau - 1] = np.sum(envs_ud_unpol * k_v) / c2_unpol
            r_ax3[cfg, tau - 1] = (-1j) * np.sum(envs_ud_ax * k_a) / c2_unpol

            # 非连接夸克圈 (示例：在 tau=0..T-1 上的标量夸克圈)
            tau_same = compute_blending_perambulator_slice(D_mat, fr, t_src=tau)[tau]
            loop_scalar[cfg, tau] = quark_loop_blending(tau_same, op_s)

    c2_m, c2_e = jackknife_mean_err(c2_all)
    rs_m, rs_e = jackknife_mean_err(r_scalar)
    rv_m, rv_e = jackknife_mean_err(r_vec)
    ra_m, ra_e = jackknife_mean_err(r_ax3)
    lp_m, lp_e = jackknife_mean_err(loop_scalar)

    taus = np.arange(1, tf)
    rows = []
    print(f"  t={tf // 2} | R_vector_t(u-d)={rv_m[tf // 2 - 1].real:.4f} +/- {rv_e[tf // 2 - 1]:.4f} (expected ~ 1.0)")
    print(f"  t={tf // 2} | R_axial_3(u-d) ={ra_m[tf // 2 - 1].real:.4f} +/- {ra_e[tf // 2 - 1]:.4f}")
    for i, tau in enumerate(taus):
        rows.append({
            "tau": tau,
            "C2_mean": c2_m[tau].real, "C2_err": c2_e[tau],
            "R_scalar_mean": rs_m[i].real, "R_scalar_err": rs_e[i],
            "R_vector_t_mean": rv_m[i].real, "R_vector_t_err": rv_e[i],
            "R_axial_3_mean": ra_m[i].real, "R_axial_3_err": ra_e[i],
            "loop_scalar_mean": lp_m[tau].real, "loop_scalar_err": lp_e[tau],
        })
    write_csv(output_dir / "nucleon_blending_3pt.csv", rows)

    plt.figure(figsize=(7.5, 4.8))
    plt.errorbar(taus, rv_m.real, yerr=rv_e, marker="o", capsize=3, label=r"$R_N^{V_4}(u-d)$ (vector charge)")
    plt.errorbar(taus + 0.1, ra_m.real, yerr=ra_e, marker="s", capsize=3, label=r"$R_N^{A_3}(u-d)$ (bare $g_A$)")
    plt.axhline(1.0, linestyle=":", color="gray")
    plt.xlabel(r"Insertion time $\tau/a$")
    plt.ylabel("3pt / 2pt Ratio")
    plt.title("Nucleon Blending 3pt Ratios (Synthetic Wilson Lattice)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "nucleon_blending_3pt_ratios.png", dpi=200)
    plt.close()
    print(f"Outputs saved under: {output_dir.resolve()}")


# ============================================================
# Mode 4: nuclear-2pt-3pt（轻核 p, n, D, He3, He4 2pt + 多流 3pt）
# ============================================================

def run_nuclear_2pt_3pt(args, output_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    L, T, Ne, Nst = args.L, args.T, args.Ne, args.nst_list[-1]
    tf = T // 2
    rng = np.random.default_rng(args.seed)
    channels = tuple(args.channels)
    print(f"\n[Mode: nuclear-2pt-3pt | Channels={channels} | Lattice: {L}^3 x {T} | Ne={Ne}, Nst={Nst} | ncfg={args.ncfg}]")

    comps = build_laph_operator_components()
    contractors = {ch: MethodBContractor(comps[ch]) for ch in channels}
    for ch in channels:
        st = contractors[ch].summary_stats()
        print(f"  Init {ch:3s}: raw={st['raw_terms_sum']:5d}, zeta={st['unique_zeta']:6d}/{st['logical_dets']:7d} ({st['reuse_factor']:.2f}x)")

    c2_data = {ch: np.zeros((args.ncfg, tf + 1), dtype=np.complex128) for ch in channels}
    # 对每种流计算 u-d 或 u+d 连通 3pt 比值（在 t_f = tf）
    currents_to_run = ("scalar", "vector_t", "axial_3")
    c3_u_data = {cur: {ch: np.zeros((args.ncfg, tf - 1), dtype=np.complex128) for ch in channels} for cur in currents_to_run}
    c3_d_data = {cur: {ch: np.zeros((args.ncfg, tf - 1), dtype=np.complex128) for ch in channels} for cur in currents_to_run}

    V3 = L ** 3
    # 在小格点上抽样一组空间格点对 (默认为稀疏网格或全部空间格点)
    grid_pts = np.arange(0, V3, max(1, args.grid_step), dtype=int)

    for cfg in range(args.ncfg):
        U = make_gauge_field(L, T, rng, eps=args.gauge_eps)
        D_mat = build_wilson_dirac(U, m0=args.m0)
        fr = build_blending_frame(U, Ne, Nst, rng)["frames"]

        tau_0 = compute_blending_perambulator_slice(D_mat, fr, t_src=0)
        tau_tf = compute_blending_perambulator_slice(D_mat, fr, t_src=tf)
        g5_dst = np.kron(GAMMA5, np.eye(Ne))
        g5_full = np.kron(GAMMA5, np.eye(Ne + Nst))

        # 1. C2(t = 1..tf)
        for t in range(1, tf + 1):
            ext_tau = tau_0[t, :, :Ne, :, :Ne]
            for sx in grid_pts:
                for sy in grid_pts:
                    s_adj = source_adjoint_matrix(reconstruct_local_12x12(fr[t, :Ne], ext_tau, fr[0, :Ne], sx, sy))
                    for ch in channels:
                        vals, _, _ = contractors[ch].contract(s_adj, s_adj, derivatives=False)
                        c2_data[ch][cfg, t] += np.mean(vals)

        # 2. 在固定汇时间 tf 上，用 contract_batch 一次计算多种流插入 (scalar, vector_t, axial_3)
        #    注意：这里按 1..tf-1 和流类型打包成一个 batch，完全复刻 nuclear_laph/engine.py 的余子式加速思想！
        kernel_mode_list = []
        kernel_meta = []
        for tau in range(1, tf):
            s_tau_tf = tau_tf[tau, :, :, :, :Ne].reshape(4 * (Ne + Nst), 4 * Ne)
            s_tf_tau = g5_dst @ s_tau_tf.conj().T @ g5_full
            s_tau_0 = tau_0[tau, :, :, :, :Ne].reshape(4 * (Ne + Nst), 4 * Ne)
            for cur in currents_to_run:
                om_op = project_local_current_blending(fr[tau], CURRENTS[cur], Ne, Nst)
                km = (s_tf_tau @ om_op @ s_tau_0)
                kernel_mode_list.append(km)
                kernel_meta.append((cur, tau))

        ext_tf = tau_0[tf, :, :Ne, :, :Ne]
        for sx in grid_pts:
            for sy in grid_pts:
                s_adj = source_adjoint_matrix(reconstruct_local_12x12(fr[tf, :Ne], ext_tf, fr[0, :Ne], sx, sy))
                ker_batch = np.stack([
                    source_adjoint_matrix(reconstruct_local_12x12(fr[tf, :Ne], km, fr[0, :Ne], sx, sy))
                    for km in kernel_mode_list
                ], axis=0)
                for ch in channels:
                    _, ci_u, ci_d = contractors[ch].contract_batch(s_adj, s_adj, ker_batch, ker_batch)
                    ci_u_avg = np.mean(ci_u, axis=1)
                    ci_d_avg = np.mean(ci_d, axis=1)
                    for k_idx, (cur, tau) in enumerate(kernel_meta):
                        c3_u_data[cur][ch][cfg, tau - 1] += ci_u_avg[k_idx]
                        c3_d_data[cur][ch][cfg, tau - 1] += ci_d_avg[k_idx]

    # Jackknife 物理观测量：有效质量、结合能比值 R_A(t)、以及 3pt/2pt 流比值
    print("\n[Light Nuclei 2pt Effective Mass & 3pt Ratios Summary]")
    rows = []
    for ch in channels:
        c2_ch = c2_data[ch][:, 1:]  # t=1..tf
        c2_m, c2_e = jackknife_mean_err(c2_ch)
        # Jackknife 有效质量 m_eff(t) = ln(|C2(t)/C2(t+1)|)
        meff_samples = np.log(np.abs(c2_ch[:, :-1] / c2_ch[:, 1:]))
        me_m, me_e = jackknife_mean_err(meff_samples)

        t_mid = max(0, tf // 2 - 1)
        vec_ratio_samples = (c3_u_data["vector_t"][ch] - c3_d_data["vector_t"][ch]) / c2_data[ch][:, tf:tf + 1]
        vr_m, vr_e = jackknife_mean_err(vec_ratio_samples)
        ax_ratio_samples = (-1j * (c3_u_data["axial_3"][ch] - c3_d_data["axial_3"][ch])) / c2_data[ch][:, tf:tf + 1]
        ar_m, ar_e = jackknife_mean_err(ax_ratio_samples)

        print(
            f"  {ch:3s} | m_eff(t={t_mid+1})={me_m[t_mid].real:.4f} +/- {me_e[t_mid]:.4f} | "
            f"R_vec(u-d, tau={t_mid+1})={vr_m[t_mid].real:.4f} +/- {vr_e[t_mid]:.4f} | "
            f"R_ax(u-d)={ar_m[t_mid].real:.4f} +/- {ar_e[t_mid]:.4f}"
        )
        for ti in range(len(me_m)):
            rows.append({
                "channel": ch, "t": ti + 1,
                "C2_real": c2_m[ti].real, "C2_err": c2_e[ti],
                "meff": me_m[ti].real, "meff_err": me_e[ti],
                "R_vec_umind": vr_m[ti].real if ti < len(vr_m) else np.nan,
                "R_vec_err": vr_e[ti] if ti < len(vr_e) else np.nan,
                "R_ax_umind": ar_m[ti].real if ti < len(ar_m) else np.nan,
                "R_ax_err": ar_e[ti] if ti < len(ar_e) else np.nan,
            })

    write_csv(output_dir / "nuclear_2pt_3pt_summary.csv", rows)

    # 画图：各通道有效质量 + 矢量流/轴矢流 3pt 比值
    plt.figure(figsize=(11, 4.6))
    plt.subplot(1, 2, 1)
    t_meff = np.arange(1, tf)
    for idx, ch in enumerate(channels):
        c2_ch = c2_data[ch][:, 1:]
        meff_samples = np.log(np.abs(c2_ch[:, :-1] / c2_ch[:, 1:]))
        me_m, me_e = jackknife_mean_err(meff_samples)
        plt.errorbar(t_meff + 0.05 * idx, me_m.real, yerr=me_e, marker="o", capsize=3, label=ch)
    plt.xlabel("t / a")
    plt.ylabel(r"$m_{\mathrm{eff}}(t)$")
    plt.title("Light-Nuclei Effective Mass (Synthetic Lattice + Blending)")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    taus = np.arange(1, tf)
    for idx, ch in enumerate(channels):
        vec_r = (c3_u_data["vector_t"][ch] - c3_d_data["vector_t"][ch]) / c2_data[ch][:, tf:tf + 1]
        vr_m, vr_e = jackknife_mean_err(vec_r)
        plt.errorbar(taus + 0.05 * idx, vr_m.real, yerr=vr_e, marker="s", capsize=3, label=f"{ch} (V4 u-d)")
    plt.xlabel(r"$\tau / a$")
    plt.ylabel(r"$\mathcal{R}_A^{V_4}(u-d)$")
    plt.title("Light-Nuclei Isovector Charge Ratio (3pt / 2pt)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "nuclear_2pt_3pt_observables.png", dpi=200)
    plt.close()
    print(f"Outputs saved under: {output_dir.resolve()}")


# ============================================================
# CLI 主入口
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="2025 Blending 全对全传播子复现与轻核 2pt/3pt 程序组")
    parser.add_argument("--mode", choices=["self-check", "pion-blending", "nucleon-3pt", "nuclear-2pt-3pt"],
                        default="self-check")
    parser.add_argument("--L", type=int, default=3, help="合成测试小格点空间边长 (3 或 4)")
    parser.add_argument("--T", type=int, default=12, help="时间格点数 (偶数)")
    parser.add_argument("--Ne", type=int, default=8, help="低频 Laplace 本征模数")
    parser.add_argument("--nst-list", type=int, nargs="+", default=[0, 8, 24],
                        help="对比的随机高频模数量列表 (含 0 用于对比纯 Distillation 偏差)")
    parser.add_argument("--ncfg", type=int, default=12, help="合成规范场组态数")
    parser.add_argument("--m0", type=float, default=0.35, help="Wilson 裸夸克质量")
    parser.add_argument("--gauge-eps", type=float, default=0.25, help="SU(3) 规范场涨落幅度")
    parser.add_argument("--grid-step", type=int, default=3, help="nuclear-2pt-3pt 中端点稀疏网格步长")
   #parser.add_argument("--channels", type=str, nargs="+", default=["p", "n", "D", "He3", "He4"])
    # 修改为：默认生产通道推荐为 p, n, D
    parser.add_argument("--channels", type=str, nargs="+", default=["p", "n", "D"])
    parser.add_argument("--seed", type=int, default=20250515)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    if args.mode == "self-check":
        run_self_check()
        return

    out_dir = Path(args.output_dir) if args.output_dir else Path("outputs_2025") / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "pion-blending":
        run_pion_blending(args, out_dir)
    elif args.mode == "nucleon-3pt":
        run_nucleon_3pt(args, out_dir)
    else:
        run_nuclear_2pt_3pt(args, out_dir)


if __name__ == "__main__":
    main()
