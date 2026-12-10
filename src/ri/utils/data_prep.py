"""Preparación del dataset de imitación a partir de los rosbags de la automatización.

1. Extracción (una vez, lee los .mcap sin necesitar ROS):

       uv run python -m ri.utils.data_prep --runs runs --out data

   Recorre runs/*/bags/*/ (solo episodios ``succeeded``), agrupa por el ``split`` de
   cada episode.json y escribe data/<split>.npz y data/stats.json.

2. Entrenamiento: RIDataset / RIDataModule leen esos .npz.

Cada muestra (a ``rate`` Hz, 10 por defecto: el ritmo del controlador de Nav2):
    scan  (3, n_rayos)  los 3 últimos scans (t, t-0.1, t-0.2) / range_max, inf -> 1
    goal  (3,)          destino en el marco del robot: dx/goal_scale, dy/goal_scale,
                        error de orientación final / pi
    vel   (2,)          velocidad actual (v, w) de /odom, normalizada
    label (2,)          último /cmd_vel enviado a la base (v, w), normalizado a [-1, 1]

La pose del robot en el mapa es map->odom (AMCL, en /tf) compuesta con /odom: /odom no
se reinicia al teletransportar el robot entre episodios, pero map->odom lo compensa.
Las constantes de normalización (v_max, w_max, range_max...) van en stats.json; el
modelo entrenado las guarda para poder desnormalizar (v, w) en el robot.
"""
import argparse
import json
import math
from pathlib import Path

import lightning as L
import numpy as np
import torch

SPLITS = ("train", "val", "test")
N_STACK = 3


# ----------------------------------------------------------------- utilidades
def _yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _latest(times, t):
    """Índice del último elemento con time <= t (o el primero si no hay)."""
    i = int(np.searchsorted(times, t, side="right")) - 1
    return max(i, 0)


def read_episode(bag_dir):
    """Lee un bag y devuelve arrays por topic (tiempos en segundos simulados)."""
    from rosbags.highlevel import AnyReader

    scans, scan_t, rmax = [], [], None
    odom_t, odom_pose, odom_vel = [], [], []
    cmd_t, cmd = [], []
    mo_t, mo = [], []   # transformada map->odom
    amcl_t, amcl = [], []
    with AnyReader([Path(bag_dir)]) as reader:
        wanted = [c for c in reader.connections if c.topic in ("/scan", "/odom", "/cmd_vel", "/tf", "/amcl_pose")]
        for conn, stamp, raw in reader.messages(connections=wanted):
            t = stamp * 1e-9
            msg = reader.deserialize(raw, conn.msgtype)
            if conn.topic == "/scan":
                r = np.asarray(msg.ranges, dtype=np.float32)
                rmax = float(msg.range_max)
                scans.append(r)
                scan_t.append(t)
            elif conn.topic == "/odom":
                p = msg.pose.pose
                odom_t.append(t)
                odom_pose.append((p.position.x, p.position.y, _yaw(p.orientation)))
                odom_vel.append((msg.twist.twist.linear.x, msg.twist.twist.angular.z))
            elif conn.topic == "/cmd_vel":
                tw = msg.twist if hasattr(msg, "twist") else msg   # TwistStamped o Twist
                cmd_t.append(t)
                cmd.append((tw.linear.x, tw.angular.z))
            elif conn.topic == "/amcl_pose":
                p = msg.pose.pose
                amcl_t.append(t)
                amcl.append((p.position.x, p.position.y, _yaw(p.orientation)))
            else:  # /tf
                for tf in msg.transforms:
                    if tf.header.frame_id == "map" and tf.child_frame_id == "odom":
                        tr = tf.transform
                        mo_t.append(t)
                        mo.append((tr.translation.x, tr.translation.y, _yaw(tr.rotation)))
    return {
        "scan_t": np.asarray(scan_t), "scans": np.stack(scans) if scans else None, "range_max": rmax,
        "odom_t": np.asarray(odom_t), "odom_pose": np.asarray(odom_pose), "odom_vel": np.asarray(odom_vel),
        "cmd_t": np.asarray(cmd_t), "cmd": np.asarray(cmd),
        "mo_t": np.asarray(mo_t), "mo": np.asarray(mo),
        "amcl_t": np.asarray(amcl_t), "amcl": np.asarray(amcl),
    }


def _map_odom_fallback(ep, meta):
    """map->odom cuando AMCL no lo publicó en /tf durante el bag.

    map->odom = pose_mapa ∘ inversa(pose_odom), con la pose del mapa tomada de /amcl_pose
    o, si no hay, del ``start`` del episodio (el robot se teletransporta allí).
    """
    if len(ep["amcl_t"]):
        refs = list(zip(ep["amcl_t"], ep["amcl"]))
    else:
        refs = [(ep["odom_t"][0], np.asarray(meta["start"][:3], float))]
    mo_t, mo = [], []
    for t, (mx, my, myaw) in refs:
        ox, oy, oyaw = ep["odom_pose"][_latest(ep["odom_t"], t)]
        yaw = myaw - oyaw
        c, s = math.cos(yaw), math.sin(yaw)
        mo_t.append(t)
        mo.append((mx - (c * ox - s * oy), my - (s * ox + c * oy), yaw))
    ep["mo_t"], ep["mo"] = np.asarray(mo_t), np.asarray(mo)


def episode_samples(ep, meta, rate=10.0):
    """Convierte un episodio en muestras crudas (sin normalizar velocidades)."""
    if ep["scans"] is None or len(ep["odom_t"]) == 0 or len(ep["cmd_t"]) == 0:
        return None
    if len(ep["mo_t"]) == 0:
        _map_odom_fallback(ep, meta)
    t0 = max(ep["scan_t"][0], ep["odom_t"][0], ep["cmd_t"][0], ep["mo_t"][0])
    t1 = min(ep["scan_t"][-1], ep["odom_t"][-1])
    if t1 - t0 < 1.0:
        return None
    times = np.arange(t0, t1, 1.0 / rate)
    gx, gy = map(float, meta["goal"][:2])
    gyaw = float(meta["goal_yaw"])
    rmax = ep["range_max"]

    scans, goals, vels, labels = [], [], [], []
    for t in times:
        r = ep["scans"][_latest(ep["scan_t"], t)]
        r = np.where(np.isfinite(r), r, rmax)
        scans.append(np.clip(r, 0.0, rmax) / rmax)
        # Pose en el mapa: map->odom ∘ odom->base_link
        ox, oy, oyaw = ep["odom_pose"][_latest(ep["odom_t"], t)]
        mx, my, myaw = ep["mo"][_latest(ep["mo_t"], t)]
        c, s = math.cos(myaw), math.sin(myaw)
        x, y, yaw = mx + c * ox - s * oy, my + s * ox + c * oy, myaw + oyaw
        # Destino en el marco del robot
        dx, dy = gx - x, gy - y
        c, s = math.cos(-yaw), math.sin(-yaw)
        goals.append((c * dx - s * dy, s * dx + c * dy, float(_wrap(gyaw - yaw))))
        vels.append(ep["odom_vel"][_latest(ep["odom_t"], t)])
        labels.append(ep["cmd"][_latest(ep["cmd_t"], t)])
    return (np.asarray(scans, np.float16), np.asarray(goals, np.float32),
            np.asarray(vels, np.float32), np.asarray(labels, np.float32))


def extract(runs="runs", out="data", rate=10.0, goal_scale=10.0, limit=None):
    """Lee todos los bags con éxito de runs/*/bags y escribe data/<split>.npz."""
    runs, out = Path(runs), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seen, per_split, skipped = set(), {s: [] for s in SPLITS}, 0
    bag_dirs = sorted(runs.glob("*/bags/*_ep_*"))
    for bag in bag_dirs:
        meta_path = bag / "episode.json"
        if not meta_path.exists() or meta_path.stat().st_size == 0:
            skipped += 1
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        key = (meta["world"], meta["episode_in_world"])
        # Las carpetas juntadas (p. ej. runs/test) repiten bags de test_a/test_b.
        if meta.get("status") != "succeeded" or key in seen or meta.get("split") not in per_split:
            continue
        seen.add(key)
        per_split[meta["split"]].append((bag, meta))

    stats = {"rate": rate, "goal_scale": goal_scale, "n_stack": N_STACK}
    raw = {}
    for split in SPLITS:
        items = per_split[split][:limit] if limit else per_split[split]
        parts = []
        for k, (bag, meta) in enumerate(items, 1):
            try:
                ep = read_episode(bag)
                res = episode_samples(ep, meta, rate)
            except Exception as exc:  # noqa: BLE001 - un bag roto no para la extracción
                print(f"  {bag}: ilegible ({type(exc).__name__}: {exc})")
                continue
            if res is None:
                print(f"  {bag}: sin datos suficientes, se omite")
                continue
            stats.setdefault("range_max", ep["range_max"])
            stats.setdefault("n_beams", int(res[0].shape[1]))
            if res[0].shape[1] != stats["n_beams"]:
                print(f"  {bag}: {res[0].shape[1]} rayos (se esperaban {stats['n_beams']}), se omite")
                continue
            parts.append((res, meta))
            if k % 50 == 0 or k == len(items):
                print(f"  {split}: {k}/{len(items)} episodios leídos", flush=True)
        raw[split] = parts

    if not raw["train"]:
        raise SystemExit("No hay episodios de train: no se pueden calcular las constantes")
    labels = np.concatenate([p[0][3] for p in raw["train"]])
    # Máximos de |v| y |w| en train: la salida Tanh de la red cubre [-1, 1].
    stats["v_max"] = float(max(np.abs(labels[:, 0]).max(), 1e-3))
    stats["w_max"] = float(max(np.abs(labels[:, 1]).max(), 1e-3))
    vel_scale = np.array([stats["v_max"], stats["w_max"]], np.float32)
    goal_div = np.array([goal_scale, goal_scale, np.pi], np.float32)

    for split, parts in raw.items():
        if not parts:
            print(f"{split}: sin episodios (no se escribe {split}.npz)")
            continue
        scans = np.concatenate([p[0][0] for p in parts])
        goals = np.concatenate([p[0][1] for p in parts]) / goal_div
        vels = np.concatenate([p[0][2] for p in parts]) / vel_scale
        labels = np.clip(np.concatenate([p[0][3] for p in parts]) / vel_scale, -1.0, 1.0)
        lengths = np.array([len(p[0][3]) for p in parts])
        episode_start = np.repeat(np.cumsum(np.r_[0, lengths[:-1]]), lengths)
        names = np.array([f"{m['world']}_ep_{m['episode_in_world']:02d}" for _, m in parts])
        np.savez(out / f"{split}.npz", scans=scans, goals=goals.astype(np.float32),
                 vels=vels.astype(np.float32), labels=labels.astype(np.float32),
                 episode_start=episode_start, episode_lengths=lengths, episodes=names)
        stats[f"{split}_episodes"] = len(parts)
        stats[f"{split}_samples"] = int(len(labels))
        print(f"{split}: {len(parts)} episodios, {len(labels)} muestras -> {out / (split + '.npz')}")
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Constantes en {out / 'stats.json'}: v_max={stats['v_max']:.3f} m/s, "
          f"w_max={stats['w_max']:.3f} rad/s, {stats['n_beams']} rayos" +
          (f"; {skipped} bags vacíos ignorados" if skipped else ""))
    return stats


# ------------------------------------------------------------------ PyTorch
class RIDataset(torch.utils.data.Dataset):
    """Dataset de un split. Devuelve (scan (3, n_rayos), goal (3,), vel (2,), label (2,)).

    worlds / exclude_worlds: quedarse solo con (o quitar) episodios de esos mapas. Sirve
    para separar validación de train por mapa cuando no hay val.npz.
    """

    def __init__(self, split, data_dir="data", worlds=None, exclude_worlds=None):
        path = Path(data_dir) / f"{split}.npz"
        if not path.exists():
            raise FileNotFoundError(f"No existe {path}: ejecuta antes "
                                    "'uv run python -m ri.utils.data_prep'")
        d = np.load(path)
        self.split = split
        # float32 en todo: MPS (Apple) no admite float64.
        self.scans = torch.from_numpy(d["scans"].astype(np.float32))
        self.goals = torch.from_numpy(d["goals"])
        self.vels = torch.from_numpy(d["vels"])
        self.labels = torch.from_numpy(d["labels"])
        self.episode_start = torch.from_numpy(d["episode_start"].astype(np.int64))
        self.offsets = torch.arange(N_STACK)  # 0, 1, 2 muestras atrás
        ep_world = np.array([n.rsplit("_ep_", 1)[0] for n in d["episodes"]])
        sample_world = np.repeat(ep_world, d["episode_lengths"])
        self.worlds = sorted(set(ep_world))
        keep = np.ones(len(sample_world), bool)
        if worlds is not None:
            keep &= np.isin(sample_world, list(worlds))
        if exclude_worlds is not None:
            keep &= ~np.isin(sample_world, list(exclude_worlds))
        self.index = torch.from_numpy(np.flatnonzero(keep))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        j = int(self.index[i])
        # Scans t, t-1, t-2 sin salirse del episodio (al principio se repite el primero).
        idx = (j - self.offsets).clamp(min=int(self.episode_start[j]))
        return self.scans[idx], self.goals[j], self.vels[j], self.labels[j]


class RIDataModule(L.LightningDataModule):
    """Train / val / test desde data/*.npz.

    Si no hay val.npz, se reservan ``val_worlds`` mapas de train (los últimos por nombre)
    para validar: la separación es por mapa, no por muestra, para no validar con
    episodios del mismo entorno que el entrenamiento.
    """

    def __init__(self, data_dir="data", batch_size=256, num_workers=0, val_worlds=3):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_worlds = val_worlds

    def setup(self, stage=None):
        if stage in ("fit", "validate", None) and not hasattr(self, "train_dataset"):
            if (Path(self.data_dir) / "val.npz").exists():
                self.train_dataset = RIDataset("train", self.data_dir)
                self.val_dataset = RIDataset("val", self.data_dir)
            else:
                held = [str(w) for w in RIDataset("train", self.data_dir).worlds[-self.val_worlds:]]
                print(f"AVISO: no hay val.npz; se valida con los mapas de train {held}")
                self.train_dataset = RIDataset("train", self.data_dir, exclude_worlds=held)
                self.val_dataset = RIDataset("train", self.data_dir, worlds=held)
        if stage in ("test", None) and not hasattr(self, "test_dataset"):
            self.test_dataset = RIDataset("test", self.data_dir)

    def _loader(self, ds, shuffle):
        return torch.utils.data.DataLoader(
            ds, batch_size=self.batch_size, shuffle=shuffle, num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0)

    def train_dataloader(self):
        return self._loader(self.train_dataset, True)

    def val_dataloader(self):
        return self._loader(self.val_dataset, False)

    def test_dataloader(self):
        return self._loader(self.test_dataset, False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs", help="Carpeta con las ejecuciones (runs/*/bags)")
    ap.add_argument("--out", default="data", help="Carpeta de salida de los .npz")
    ap.add_argument("--rate", type=float, default=10.0, help="Muestras por segundo")
    ap.add_argument("--limit", type=int, help="Máximo de episodios por split (pruebas)")
    args = ap.parse_args()
    extract(args.runs, args.out, args.rate, limit=args.limit)


if __name__ == "__main__":
    main()
