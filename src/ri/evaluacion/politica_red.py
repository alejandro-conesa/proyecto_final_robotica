"""La red entrenada en NumPy puro, para usarla dentro del Docker de ROS sin PyTorch.

Los pesos salen de ``modelos/<nombre>.npz`` (``uv run python -m ri.red.exportar_modelo``).
La arquitectura es la de ``ri/red/red_neuronal.py``; ``exportar_modelo`` comprueba que
esta implementación da la misma salida que PyTorch.

También están aquí las funciones que convierten las lecturas del robot en la entrada de la
red, idénticas a las de ``ri/utils/data_prep.py``: si se cambia una, hay que cambiar la otra.
"""
import json
import math

import numpy as np

# (prefijo de la capa, stride, padding) de las tres Conv1d circulares de red_neuronal.py
CONVS = (("scan.0", 2, 2), ("scan.2", 2, 2), ("scan.4", 2, 1))


def _conv1d_circular(x, w, b, stride, pad):
    """x (C, L), w (O, C, K) -> (O, T); igual que nn.Conv1d(padding_mode='circular')."""
    xp = np.concatenate([x[:, -pad:], x, x[:, :pad]], axis=1) if pad else x
    k = w.shape[2]
    t = (xp.shape[1] - k) // stride + 1
    idx = np.arange(t)[:, None] * stride + np.arange(k)[None, :]   # (T, K)
    cols = xp[:, idx]                                               # (C, T, K)
    return np.einsum("ock,ctk->ot", w, cols, optimize=True) + b[:, None]


def _relu(x):
    return np.maximum(x, 0.0)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class PoliticaRed:
    """Carga modelos/<nombre>.npz y calcula (v, ω) en m/s y rad/s."""

    def __init__(self, path):
        d = np.load(path, allow_pickle=False)
        self.w = {k: d[k].astype(np.float32) for k in d.files if k != "meta"}
        self.meta = json.loads(str(d["meta"]))
        self.use_vel = bool(self.meta["use_vel"])
        st = self.meta["stats"]
        self.n_stack = int(st.get("n_stack", 3))
        self.n_beams = int(st["n_beams"])
        self.range_max = float(st["range_max"])
        self.goal_scale = float(st.get("goal_scale", 10.0))
        self.escala = np.array([st["v_max"], st["w_max"]], np.float32)

    # ------------------------------------------------------------- entradas
    def normalizar_scan(self, ranges):
        r = np.asarray(ranges, np.float32)
        if r.shape[0] != self.n_beams:
            raise ValueError(f"El scan tiene {r.shape[0]} rayos y la red espera {self.n_beams}")
        r = np.where(np.isfinite(r), r, self.range_max)
        return np.clip(r, 0.0, self.range_max) / self.range_max

    def entrada_goal(self, pose, goal_xy, goal_yaw):
        """Destino en el marco del robot, normalizado como en data_prep."""
        x, y, yaw = pose
        dx, dy = goal_xy[0] - x, goal_xy[1] - y
        c, s = math.cos(-yaw), math.sin(-yaw)
        return np.array([(c * dx - s * dy) / self.goal_scale, (s * dx + c * dy) / self.goal_scale,
                         wrap(goal_yaw - yaw) / math.pi], np.float32)

    def entrada_vel(self, v, w):
        return np.array([v, w], np.float32) / self.escala

    # ------------------------------------------------------------- red
    def forward(self, scan, goal, vel):
        """scan (n_stack, n_beams), goal (3,), vel (2,) normalizados -> salida en [-1, 1]."""
        W = self.w
        h = scan.astype(np.float32)
        for name, stride, pad in CONVS:
            h = _relu(_conv1d_circular(h, W[f"{name}.weight"], W[f"{name}.bias"], stride, pad))
        h = _relu(W["scan.7.weight"] @ h.reshape(-1) + W["scan.7.bias"])
        partes = [h, _relu(W["goal.0.weight"] @ goal + W["goal.0.bias"])]
        if self.use_vel:
            partes.append(_relu(W["vel.0.weight"] @ vel + W["vel.0.bias"]))
        z = np.concatenate(partes)
        z = _relu(W["concat.0.weight"] @ z + W["concat.0.bias"])
        z = _relu(W["concat.2.weight"] @ z + W["concat.2.bias"])
        return np.tanh(W["concat.4.weight"] @ z + W["concat.4.bias"])

    def comando(self, scans, pose, goal_xy, goal_yaw, v, w):
        """scans: lista de los n_stack últimos rangos (el más reciente primero)."""
        scan = np.stack([self.normalizar_scan(r) for r in scans])
        u = self.forward(scan, self.entrada_goal(pose, goal_xy, goal_yaw), self.entrada_vel(v, w))
        return float(u[0] * self.escala[0]), float(u[1] * self.escala[1])
