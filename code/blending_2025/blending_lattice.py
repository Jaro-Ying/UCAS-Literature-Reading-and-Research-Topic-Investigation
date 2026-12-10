"""
blending_lattice.py
2025 年 Blending 算法核心模块 (arXiv:2505.01719)：
1. 3D 协变离散 Laplace 算符与低频本征空间 L1 (Ne 个本征向量)；
2. 正交补高频空间 L2 中的正交随机向量 (Nst 个向量) 及无偏重权重 Omega^(1), Omega^(2)；
3. 小格点 (如 3^3x12 或 4^3x12) 4D SU(3) 规范场、Wilson-Dirac 矩阵与批处理 CGNR 求解器；
4. Blending 投影传播子 S_ij(t1, t2)、局域/动量/守恒矢量流算符与 inputs.py 同款 12x12 重建接口。
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from blending_conventions import GAMMA, IDENTITY


# ============================================================
# 1. SU(3) 规范场与 3D 协变离散 Laplace 算符
# ============================================================

def random_su3(rng: np.random.Generator, eps: float = 0.25) -> np.ndarray:
    """生成靠近单位矩阵的随机 SU(3) 矩阵 U = exp(i * eps * H)，保证小格点求解快速收敛。"""
    X = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    H = 0.5 * (X + X.conj().T)
    H -= np.trace(H) / 3.0 * np.eye(3)
    vals, vecs = np.linalg.eigh(H)
    U = (vecs * np.exp(1j * eps * vals)) @ vecs.conj().T
    det = np.linalg.det(U)
    U *= det ** (-1.0 / 3.0)
    return U


def make_gauge_field(L: int, T: int, rng: np.random.Generator, eps: float = 0.25) -> np.ndarray:
    """返回形状 (T, L, L, L, 4, 3, 3) 的 SU(3) 规范链，mu=0,1,2 为空间方向，3 为时间方向。"""
    U = np.zeros((T, L, L, L, 4, 3, 3), dtype=np.complex128)
    for t in range(T):
        for z in range(L):
            for y in range(L):
                for x in range(L):
                    for mu in range(4):
                        U[t, z, y, x, mu] = random_su3(rng, eps=eps)
    return U


def _site_id(z: int, y: int, x: int, L: int) -> int:
    return (z * L + y) * L + x


def build_3d_laplacian(U_t: np.ndarray, L: int) -> csr_matrix:
    """
    构造单个时间片上的 3D 协变离散 Laplace 算符 (正定厄米矩阵 -Delta)：
      (-Delta psi)(x) = 6 psi(x) - sum_{k=1..3} [U_k(x) psi(x+k) + U_k^dag(x-k) psi(x-k)]
    维度 D = 3 * L^3，排布为 site * 3 + color。
    """
    V3 = L ** 3
    D = 3 * V3
    rows, cols, data = [], [], []

    for z in range(L):
        for y in range(L):
            for x in range(L):
                s = _site_id(z, y, x, L)
                # 对角项 +6 * I_3
                for c in range(3):
                    rows.append(3 * s + c)
                    cols.append(3 * s + c)
                    data.append(6.0 + 0.0j)

                neighbors = [
                    ((z, y, (x + 1) % L), 2),
                    ((z, (y + 1) % L, x), 1),
                    (((z + 1) % L, y, x), 0),
                ]
                # 注意：U_t 维度为 (L, L, L, 4, 3, 3)，mu=0,1,2 对应 x,y,z 或 z,y,x 均可，只需与 Dirac 一致
                dirs = [
                    (_site_id(z, y, (x + 1) % L, L), U_t[z, y, x, 0]),
                    (_site_id(z, (y + 1) % L, x, L), U_t[z, y, x, 1]),
                    (_site_id((z + 1) % L, y, x, L), U_t[z, y, x, 2]),
                ]
                for s_fwd, U_link in dirs:
                    for a in range(3):
                        for b in range(3):
                            val = -U_link[a, b]
                            rows.append(3 * s + a)
                            cols.append(3 * s_fwd + b)
                            data.append(val)
                            rows.append(3 * s_fwd + b)
                            cols.append(3 * s + a)
                            data.append(val.conjugate())

    return coo_matrix((data, (rows, cols)), shape=(D, D), dtype=np.complex128).tocsr()


def build_blending_frame(
    U: np.ndarray,
    Ne: int,
    Nst: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray | int]:
    """
    对所有 T 个时间片构造 Blending 空间基矢：
      frames[t]: 形状 (Ne + Nst, 3 * L^3)，行向正交归一
      low[t]:    frames[t, :Ne]
    """
    T, L = U.shape[0], U.shape[1]
    D = 3 * (L ** 3)
    if Ne + Nst > D:
        raise ValueError(f"Ne+Nst={Ne + Nst} 不能大于空间颜色总维数 D={D}")

    frames = np.zeros((T, Ne + Nst, D), dtype=np.complex128)
    for t in range(T):
        lap = build_3d_laplacian(U[t], L).toarray()
        # 小格点直接 eigh 求精确低频本征模（从小到大排列）
        _, eigvecs = np.linalg.eigh(lap)
        low_vecs = eigvecs[:, :Ne].T  # (Ne, D)

        if Nst > 0:
            # 在 L2 = L / L1 中均匀采样并做正交化 (2505.01719 Sec. II.A)
            raw_noise = (rng.normal(size=(D, Nst)) + 1j * rng.normal(size=(D, Nst))) / np.sqrt(2.0)
            # 扣除 L1 分量
            proj = low_vecs.conj() @ raw_noise  # (Ne, Nst)
            perp = raw_noise - low_vecs.T @ proj
            # QR 正交归一化
            q_mat, _ = np.linalg.qr(perp, mode="reduced")
            noise_vecs = q_mat.T  # (Nst, D)
            # 再次微调扣除数值残留并归一化
            noise_vecs = noise_vecs - (noise_vecs @ low_vecs.conj().T) @ low_vecs
            for j in range(Nst):
                for k in range(j):
                    noise_vecs[j] -= np.vdot(noise_vecs[k], noise_vecs[j]) * noise_vecs[k]
                noise_vecs[j] /= np.linalg.norm(noise_vecs[j])
            frames[t, :Ne] = low_vecs
            frames[t, Ne:] = noise_vecs
        else:
            frames[t, :Ne] = low_vecs

    return {"frames": frames, "Ne": Ne, "Nst": Nst, "D": D, "L": L, "T": T}


# ============================================================
# 2. Blending 无偏重权重张量 Omega^(1), Omega^(2) (Eqs. 1, 3, 31)
# ============================================================

def omega1_vector(Ne: int, Nst: int, D: int) -> np.ndarray:
    L2 = D - Ne
    w = np.ones((Ne + Nst,), dtype=np.float64)
    if Nst > 0:
        w[Ne:] = L2 / Nst
    return w


def omega2_matrix(Ne: int, Nst: int, D: int) -> np.ndarray:
    """同时间片精确重权重张量 Omega^(2) (Eq. 3 / Eq. 31)。"""
    Ntot = Ne + Nst
    L2 = D - Ne
    mat = np.ones((Ntot, Ntot), dtype=np.float64)
    if Nst == 0:
        return mat
    w0 = L2 / Nst
    w1 = (L2 - 1) / (Nst - 1) if Nst > 1 else 0.0
    mat[:Ne, Ne:] = w0
    mat[Ne:, :Ne] = w0
    mat[Ne:, Ne:] = w0 * w1
    np.fill_diagonal(mat[Ne:, Ne:], w0)
    return mat


def project_local_current_blending(
    frames_t: np.ndarray,
    gamma: np.ndarray,
    Ne: int,
    Nst: int,
    momentum: tuple[int, int, int] = (0, 0, 0),
    same_time: bool = True,
) -> np.ndarray:
    """
    构造 Blending 空间的投影双线性流算符 (Eq. 31)：
      O_ij(p, t) = gamma * Omega_ij * sum_x e^{-i p . x} <phi_i(x,t) | phi_j(x,t)>
    返回形状 (4*(Ne+Nst), 4*(Ne+Nst))，spin-major 展平。
    """
    Ntot, D = frames_t.shape
    L = round((D // 3) ** (1.0 / 3.0))
    V3 = L ** 3
    if 3 * V3 != D:
        raise ValueError("空间维数与 L^3 不匹配")

    px, py, pz = momentum
    if (px, py, pz) == (0, 0, 0):
        # 零动量时因正交归一性 <phi_i | phi_j> = delta_ij，仅对角线保留 w_0 (无需平方！)
        w1 = omega1_vector(Ne, Nst, D)
        return np.kron(np.asarray(gamma, dtype=np.complex128), np.diag(w1))

    # 有限动量 p != 0 时，O_spatial 不再对角，必须使用完整的 Omega^(2) (含 i!=j>Ne 的 w0*w1!)
    coords = np.arange(L)
    zz, yy, xx = np.meshgrid(coords, coords, coords, indexing="ij")
    phase_site = np.exp(-1j * (2.0 * np.pi / L) * (px * xx + py * yy + pz * zz)).reshape(V3)
    phi_3d = frames_t.reshape(Ntot, V3, 3)  # (Ntot, V3, 3)
    spatial_mat = np.einsum("ixc,x,jxc->ij", phi_3d.conj(), phase_site, phi_3d, optimize=True)
    if same_time:
        om = omega2_matrix(Ne, Nst, D)
    else:
        w1 = omega1_vector(Ne, Nst, D)
        om = np.outer(w1, w1)
    return np.kron(np.asarray(gamma, dtype=np.complex128), spatial_mat * om)


def project_conserved_vector_current(
    frames_t1: np.ndarray,
    frames_t: np.ndarray,
    U_t: np.ndarray,
    Ne: int,
    Nst: int,
    momentum: tuple[int, int, int] = (0, 0, 0),
) -> tuple[np.ndarray, np.ndarray]:
    """
    构造 2505.01719 Eq. (6) 跨时间片守恒矢量流 V^c(t+1, t) 在 Blending 空间的投影：
      V^c = 1/2 [ (1+gamma4) U4^dag(t) delta_{x, y+4} - (1-gamma4) U4(t) delta_{x+4, y} ]
    因为夸克与反夸克处于相邻不同时间片 (t 与 t+1)，重权重直接简化为 Omega^(1)_i * Omega^(1)_j。
    返回 (V_bwd_to_fwd, V_fwd_to_bwd)，即 (t+1 <- t) 与 (t <- t+1) 两个 4*Ntot x 4*Ntot 矩阵。
    """
    D = frames_t.shape[1]
    L = round((D // 3) ** (1.0 / 3.0))
    V3 = L ** 3
    Ntot = Ne + Nst

    px, py, pz = momentum
    coords = np.arange(L)
    zz, yy, xx = np.meshgrid(coords, coords, coords, indexing="ij")
    phase_site = np.exp(-1j * (2.0 * np.pi / L) * (px * xx + py * yy + pz * zz)).reshape(V3)

    phi_t1 = frames_t1.reshape(Ntot, V3, 3)
    phi_t = frames_t.reshape(Ntot, V3, 3)
    u4 = U_t[:, :, :, 3].reshape(V3, 3, 3)  # (V3, 3, 3)

    # t -> t+1: sum_x e^{-ipx} <phi(t+1, x) | U4^dag(t, x) | phi(t, x)>
    link_up = np.einsum("ixc,x,xdc,jxd->ij", phi_t1.conj(), phase_site, u4.conj(), phi_t, optimize=True)
    # t+1 -> t: sum_x e^{-ipx} <phi(t, x) | U4(t, x) | phi(t+1, x)>
    link_dn = np.einsum("ixc,x,xcd,jxd->ij", phi_t.conj(), phase_site, u4, phi_t1, optimize=True)

    w1 = omega1_vector(Ne, Nst, D)
    om_cross = np.outer(w1, w1)

    p_plus_full = IDENTITY + GAMMA[3]   # (1 + gamma4)
    p_minus_full = IDENTITY - GAMMA[3]  # (1 - gamma4)

    v_t1_from_t = 0.5 * np.kron(p_plus_full, link_up * om_cross)
    v_t_from_t1 = -0.5 * np.kron(p_minus_full, link_dn * om_cross)
    return v_t1_from_t, v_t_from_t1


# ============================================================
# 3. 4D Wilson-Dirac 矩阵与批处理 CGNR 求解器 (生成测试传播子)
# ============================================================

def build_wilson_dirac(U: np.ndarray, m0: float = 0.35, r: float = 1.0) -> csr_matrix:
    """
    构建 DeGrand-Rossi 欧氏表象下的 4D Wilson-Dirac 稀疏矩阵 (时间反周期边界条件)：
      (D psi)(x) = (m0 + 4r) psi(x) - 0.5 sum_mu [(r - gamma_mu) U_mu(x) psi(x+mu)
                                                  + (r + gamma_mu) U_mu^dag(x-mu) psi(x-mu)]
    指标展平：((t * V3 + site) * 4 + spin) * 3 + color
    """
    T, L = U.shape[0], U.shape[1]
    V3 = L ** 3
    N_dof = T * V3 * 12
    I4 = np.eye(4, dtype=np.complex128)

    rows, cols, data = [], [], []
    diag_val = m0 + 4.0 * r

    # 对角元
    diag_idx = np.arange(N_dof, dtype=np.int64)
    rows.append(diag_idx)
    cols.append(diag_idx)
    data.append(np.full((N_dof,), diag_val, dtype=np.complex128))

    p_minus = [0.5 * (r * I4 - GAMMA[mu]) for mu in range(4)]
    p_plus = [0.5 * (r * I4 + GAMMA[mu]) for mu in range(4)]

    # 向量化构建四个方向跃迁
    for t in range(T):
        for z in range(L):
            for y in range(L):
                for x in range(L):
                    s = _site_id(z, y, x, L)
                    base_x = (t * V3 + s) * 12

                    hops = [
                        ((t, z, y, (x + 1) % L), 0, 1.0),
                        ((t, z, (y + 1) % L, x), 1, 1.0),
                        ((t, (z + 1) % L, y, x), 2, 1.0),
                        (((t + 1) % T, z, y, x), 3, -1.0 if t == T - 1 else 1.0),  # 时间反周期
                    ]
                    for (tn, zn, yn, xn), mu, bc in hops:
                        sn = _site_id(zn, yn, xn, L)
                        base_y = (tn * V3 + sn) * 12
                        u_link = bc * U[t, z, y, x, mu]  # (3, 3)

                        # Forward: -0.5*(r - gamma_mu) x U
                        blk_fwd = -np.kron(p_minus[mu], u_link)
                        nz_r, nz_c = np.nonzero(np.abs(blk_fwd) > 1e-14)
                        rows.append(base_x + nz_r)
                        cols.append(base_y + nz_c)
                        data.append(blk_fwd[nz_r, nz_c])

                        # Backward: -0.5*(r + gamma_mu) x U^dag
                        blk_bwd = -np.kron(p_plus[mu], u_link.conj().T)
                        nz_rb, nz_cb = np.nonzero(np.abs(blk_bwd) > 1e-14)
                        rows.append(base_y + nz_rb)
                        cols.append(base_x + nz_cb)
                        data.append(blk_bwd[nz_rb, nz_cb])

    return coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(N_dof, N_dof),
        dtype=np.complex128,
    ).tocsr()


def solve_wilson_cgnr(
    D_mat: csr_matrix,
    B: np.ndarray,
    tol: float = 1e-10,
    max_iter: int = 400,
) -> np.ndarray:
    """
    批处理 CGNR (求解 D^dag D X = D^dag B)，对正定厄米算符无崩溃风险，
    可一次同时解出上百列右端项 (例如 4*(Ne+Nst) 列)。
    """
    D_H = D_mat.getH().tocsr()
    rhs = D_H @ B
    X = np.zeros_like(B, dtype=np.complex128)
    R = rhs.copy()
    P = R.copy()
    rz_old = np.sum(R.conj() * R, axis=0).real
    rhs_norm = np.maximum(np.sqrt(rz_old), 1e-30)

    for _ in range(max_iter):
        if np.max(np.sqrt(rz_old) / rhs_norm) < tol:
            break
        DP = D_mat @ P
        AP = D_H @ DP
        pAp = np.sum(P.conj() * AP, axis=0).real
        alpha = np.where(pAp > 1e-30, rz_old / np.maximum(pAp, 1e-30), 0.0)
        X += P * alpha[None, :]
        R -= AP * alpha[None, :]
        rz_new = np.sum(R.conj() * R, axis=0).real
        beta = np.where(rz_old > 1e-30, rz_new / np.maximum(rz_old, 1e-30), 0.0)
        P = R + P * beta[None, :]
        rz_old = rz_new

    return X


def compute_blending_perambulator_slice(
    D_mat: csr_matrix,
    frames: np.ndarray,
    t_src: int,
    tol: float = 1e-10,
) -> np.ndarray:
    """
    从指定源时间片 t_src 出发，一次性求出所有汇时间片 t_snk 的 Blending 投影传播子：
      tau_all[t_snk] 形状为 (4, Ntot, 4, Ntot)
    对应论文 Eq. (4): S_ij(t_snk, t_src) = <phi_i(t_snk) | S(t_snk, t_src) | phi_j(t_src)>
    """
    T, Ntot, D3 = frames.shape
    N_dof = D_mat.shape[0]
    V3_x_12 = 4 * D3  # 4 * 3 * L^3

    # 构造源时间片 t_src 上的 4 * Ntot 个右端项 (spin-major)
    B = np.zeros((N_dof, 4 * Ntot), dtype=np.complex128)
    src_offset = t_src * V3_x_12
    phi_src = frames[t_src]  # (Ntot, D3)
    # 块排布：在每个时间片内，空间*12 为 ((site*4 + spin)*3 + color)
    phi_src_3d = phi_src.reshape(Ntot, D3 // 3, 3)  # (Ntot, V3, 3)
    B_slice = B[src_offset:src_offset + V3_x_12].reshape(D3 // 3, 4, 3, 4, Ntot)
    for sp in range(4):
        B_slice[:, sp, :, sp, :] = np.transpose(phi_src_3d, (1, 2, 0))

    # 批处理求解 D X = B
    X = solve_wilson_cgnr(D_mat, B, tol=tol)

    # 投影到每个汇时间片 t_snk 的基矢 frames[t_snk]
    tau_all = np.zeros((T, 4, Ntot, 4, Ntot), dtype=np.complex128)
    for t_snk in range(T):
        snk_offset = t_snk * V3_x_12
        X_slice = X[snk_offset:snk_offset + V3_x_12].reshape(D3 // 3, 4, 3, 4, Ntot)
        phi_snk_3d = frames[t_snk].reshape(Ntot, D3 // 3, 3)
        # S_ij(t_snk, t_src)[a, i, b, j] = sum_{x,c} phi_snk^*(i,x,c) X(x,a,c,b,j)
        tau_all[t_snk] = np.einsum("ixc,xacbj->aibj", phi_snk_3d.conj(), X_slice, optimize=True)

    return tau_all


def solve_exact_all_to_all_slice(D_mat: csr_matrix, T: int, L: int, t_src: int, tol: float = 1e-10) -> np.ndarray:
    """
    小格点测试专用：求指定源时间片 t_src 到所有汇时间片的精确全对全传播子 S_exact[t_snk]，
    形状 (T, L^3*12, L^3*12)，用于与 Blending 结果直接验证无偏性。
    """
    V3_x_12 = 12 * (L ** 3)
    N_dof = T * V3_x_12
    B = np.zeros((N_dof, V3_x_12), dtype=np.complex128)
    off = t_src * V3_x_12
    B[off:off + V3_x_12, :] = np.eye(V3_x_12, dtype=np.complex128)
    X = solve_wilson_cgnr(D_mat, B, tol=tol)
    return X.reshape(T, V3_x_12, V3_x_12)


# ============================================================
# 4. 严格对齐 nuclear_laph/inputs.py 的 12x12 局域传播子重建接口
# ============================================================

def reconstruct_local_12x12(
    low_sink: np.ndarray,
    tau_low: np.ndarray,
    low_source: np.ndarray,
    sink_site: int,
    source_site: int,
) -> np.ndarray:
    """对齐 inputs.reconstruct_local，返回行列按 (3*spin+color) 排布的 12x12 矩阵。"""
    Ne = low_sink.shape[0]
    block = np.asarray(tau_low, dtype=np.complex128).reshape(4, Ne, 4, Ne)
    vs = low_sink[:, int(sink_site) * 3:(int(sink_site) + 1) * 3]
    vt = low_source[:, int(source_site) * 3:(int(source_site) + 1) * 3]
    tensor = np.einsum("ic,aibj,jd->acbd", vs, block, vt.conj(), optimize=True)
    return np.ascontiguousarray(tensor.reshape(12, 12), dtype=np.complex128)


def kernel_modes_from_operator(
    left_tau: np.ndarray,
    right_tau: np.ndarray,
    omega_op: np.ndarray,
    Ne: int,
) -> np.ndarray:
    """
    对齐 inputs.scalar_kernel_modes，但支持任意 4*(Ne+Nst) x 4*(Ne+Nst) 流算符 omega_op
    (包含 scalar, vector_t, axial_k, tensor 等)。返回 (4*Ne, 4*Ne) 内核矩阵。
    """
    Ntot = left_tau.shape[1]
    left_m = left_tau[:, :Ne, :, :].reshape(4 * Ne, 4 * Ntot)
    right_m = right_tau[:, :, :, :Ne].reshape(4 * Ntot, 4 * Ne)
    return np.ascontiguousarray((left_m @ omega_op) @ right_m, dtype=np.complex128)


def source_adjoint_matrix(matrix: np.ndarray) -> np.ndarray:
    """对齐 inputs.source_adjoint_matrix：源端自旋指标右乘 DeGrand-Rossi gamma_4。"""
    gamma4_color = np.kron(np.asarray(GAMMA[3], dtype=np.complex128), np.eye(3))
    return np.ascontiguousarray(np.asarray(matrix, dtype=np.complex128) @ gamma4_color, dtype=np.complex128)
