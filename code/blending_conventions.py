"""
blending_conventions.py
严格对齐课题组 nucleon_blending/conventions.py 的 DeGrand-Rossi 欧氏表象与流算符定义。
"""

from __future__ import annotations

import numpy as np


CONVENTION_NAME = "DeGrand-Rossi Euclidean; gamma1..gamma4; gamma5=gamma1 gamma2 gamma3 gamma4"


def _matrix(rows: list[list[complex | int]]) -> np.ndarray:
    result = np.asarray(rows, dtype=np.complex128)
    result.setflags(write=False)
    return result


GAMMA = (
    _matrix([[0, 0, 0, 1j], [0, 0, 1j, 0], [0, -1j, 0, 0], [-1j, 0, 0, 0]]),
    _matrix([[0, 0, 0, -1], [0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]]),
    _matrix([[0, 0, 1j, 0], [0, 0, 0, -1j], [-1j, 0, 0, 0], [0, 1j, 0, 0]]),
    _matrix([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]]),
)
IDENTITY = _matrix(np.eye(4, dtype=np.complex128).tolist())
GAMMA5 = _matrix((GAMMA[0] @ GAMMA[1] @ GAMMA[2] @ GAMMA[3]).tolist())
CHARGE_C = _matrix((GAMMA[1] @ GAMMA[3]).tolist())  # C = gamma_2 gamma_4
DIQUARK_A = _matrix((CHARGE_C @ GAMMA5).tolist())
P_PLUS = _matrix(((IDENTITY + GAMMA[3]) / 2).tolist())
P_MINUS = _matrix(((IDENTITY - GAMMA[3]) / 2).tolist())

PROJECTORS = {
    "pplus": P_PLUS,
    "p1": _matrix((P_PLUS @ (1j * GAMMA5 @ GAMMA[0])).tolist()),
    "p2": _matrix((P_PLUS @ (1j * GAMMA5 @ GAMMA[1])).tolist()),
    "p3": _matrix((P_PLUS @ (1j * GAMMA5 @ GAMMA[2])).tolist()),
}


def _sigma(i: int, j: int) -> np.ndarray:
    return _matrix((0.5j * (GAMMA[i] @ GAMMA[j] - GAMMA[j] @ GAMMA[i])).tolist())


CURRENTS = {
    "scalar": IDENTITY,
    "vector_t": GAMMA[3],
    "axial_1": _matrix((GAMMA[0] @ GAMMA5).tolist()),
    "axial_2": _matrix((GAMMA[1] @ GAMMA5).tolist()),
    "axial_3": _matrix((GAMMA[2] @ GAMMA5).tolist()),
    "tensor_23": _sigma(1, 2),
    "tensor_31": _sigma(2, 0),
    "tensor_12": _sigma(0, 1),
}

_CURRENT_PROJECTOR = {
    "scalar": "pplus",
    "vector_t": "pplus",
    "axial_1": "p1",
    "axial_2": "p2",
    "axial_3": "p3",
    "tensor_23": "p1",
    "tensor_31": "p2",
    "tensor_12": "p3",
}


def projected_kappa(gamma: np.ndarray, projector: np.ndarray) -> complex:
    numerator = np.trace(projector @ P_PLUS @ gamma @ P_PLUS)
    denominator = np.trace(P_PLUS @ P_PLUS)
    return complex(numerator / denominator)


KAPPA = {
    name: projected_kappa(operator, PROJECTORS[_CURRENT_PROJECTOR[name]])
    for name, operator in CURRENTS.items()
}


def algebra_self_check(atol: float = 1e-13) -> dict[str, object]:
    eye = np.eye(4, dtype=np.complex128)
    clifford = max(
        float(np.max(np.abs(GAMMA[i] @ GAMMA[j] + GAMMA[j] @ GAMMA[i] - 2 * (i == j) * eye)))
        for i in range(4) for j in range(4)
    )
    gamma5_product = float(np.max(np.abs(GAMMA5 - GAMMA[0] @ GAMMA[1] @ GAMMA[2] @ GAMMA[3])))
    gamma5_square = float(np.max(np.abs(GAMMA5 @ GAMMA5 - eye)))
    charge_conj = max(
        float(np.max(np.abs(CHARGE_C @ g @ np.linalg.inv(CHARGE_C) + g.T)))
        for g in GAMMA
    )
    pplus_idem = float(np.max(np.abs(P_PLUS @ P_PLUS - P_PLUS)))
    expected = {
        "scalar": 1, "vector_t": 1,
        "axial_1": 1j, "axial_2": 1j, "axial_3": 1j,
        "tensor_23": -1, "tensor_31": -1, "tensor_12": -1,
    }
    kappa_err = max(abs(KAPPA[k] - v) for k, v in expected.items())
    residuals = {
        "clifford": clifford, "gamma5_product": gamma5_product,
        "gamma5_square": gamma5_square, "charge_conjugation": charge_conj,
        "pplus_idempotence": pplus_idem, "kappa": float(kappa_err),
    }
    return {"passed": max(residuals.values()) <= atol, "residuals": residuals, "kappa": dict(KAPPA)}
