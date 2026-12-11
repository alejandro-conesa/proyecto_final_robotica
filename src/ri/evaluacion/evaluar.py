#!/usr/bin/env python3
"""Compara Nav2 con las redes en Gazebo: mismos mapas, mismos episodios, mismas métricas.

Se ejecuta dentro del Docker de ROS, con su python3 (como la automatización):

    python3 src/ri/evaluacion/evaluar.py --dry-run
    python3 src/ri/evaluacion/evaluar.py --maps map_005 --episodes 2 --run-name prueba --no-gui
    python3 src/ri/evaluacion/evaluar.py --episodes 10 --run-name eval_test --no-gui
    python3 src/ri/evaluacion/evaluar.py --resume --run-name eval_test --no-gui

Por defecto usa los 6 mapas de test y los controladores nav2, base y sin_vel. Por mapa:
1. Lanza el mundo con AMCL y Nav2 y ejecuta los episodios con Nav2 (/navigate_to_pose).
2. Relanza el mundo solo con AMCL (nav2:=false) y, para cada red, arranca
   ``nodo_red.py`` y le manda los mismos destinos por /goal_pose.

Lo mide un observador común (este script), igual para todos:
- llegada: a menos de 0,25 m del destino (pose map->odom ∘ /odom, como en el entrenamiento)
- choque: alguna lectura del lidar por debajo de 0,20 m (Nav2 nunca baja de 0,31 m en los
  datos de entrenamiento). Con la red, un choque termina el episodio.
- atascado (red): se mueve menos de 0,10 m en 15 s simulados. timeout: 120 s simulados.
- tiempo (simulado) hasta llegar, longitud del recorrido, eficiencia (recta / recorrido),
  velocidad media, distancia mínima a obstáculos, suavidad (cambios de la orden de giro)
- recursos del controlador: CPU (segundos de CPU de los procesos de navegación de Nav2, o
  del proceso de la red) y memoria (RSS). La localización (AMCL, map_server) y Gazebo no
  cuentan, porque son comunes a los dos.

Salida en runs/<run-name>/: resultados.csv (una fila por episodio y controlador),
trayectorias/<controlador>/<mapa>_ep_NN.npz y logs/. Las gráficas y tablas las hace
``uv run python -m ri.evaluacion.analizar --run runs/<run-name>``.
"""
import argparse
import csv
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "automatizacion"))
from nav2_episodes import goal_yaw, load_worlds  # noqa: E402

CAMPOS = ["controlador", "mapa", "episodio", "estado", "exito", "llegada", "choque",
          "t_llegada", "sim_s", "wall_s", "dist_inicial", "dist_final", "longitud", "eficiencia",
          "vel_media", "dist_min_obst", "suavidad_w", "suavidad_v", "cpu_s", "cpu_ms_por_s",
          "cpu_pct", "rss_mb", "inferencia_ms", "nav2_estado", "error"]
DEFINITIVOS = {"llegada", "choque", "atascado", "timeout", "nav2_fallo"}

TOLERANCIA = 0.25        # m, igual que xy_goal_tolerance de Nav2
UMBRAL_CHOQUE = 0.20     # m, lectura mínima del lidar
ATASCO_S, ATASCO_M = 15.0, 0.10

# Ejecutables de la navegación de Nav2 (sin la localización, que también usa la red).
NAV2_EJECUTABLES = {"controller_server", "planner_server", "smoother_server", "behavior_server",
                    "bt_navigator", "waypoint_follower", "velocity_smoother", "collision_monitor",
                    "docking_server", "route_server"}


def yaw_de(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def componer(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2])


# ---------------------------------------------------------------- recursos
def procesos_nav2():
    import psutil
    out = []
    for p in psutil.process_iter(["cmdline"]):
        cmd = p.info["cmdline"] or []
        if not cmd:
            continue
        exe = os.path.basename(cmd[0])
        if exe in NAV2_EJECUTABLES or (exe == "lifecycle_manager"
                                       and any("lifecycle_manager_navigation" in c for c in cmd)):
            out.append(p)
    return out


class Medidor:
    """CPU (user+system) y memoria de un conjunto de procesos entre start() y stop()."""

    def __init__(self, procesos):
        self.procesos = procesos

    def _cpu(self):
        total = 0.0
        for p in self.procesos:
            try:
                t = p.cpu_times()
                total += t.user + t.system
            except Exception:  # noqa: BLE001 - proceso terminado
                pass
        return total

    def _rss(self):
        total = 0
        for p in self.procesos:
            try:
                total += p.memory_info().rss
            except Exception:  # noqa: BLE001
                pass
        return total / 1e6

    def start(self):
        self.cpu0, self.wall0 = self._cpu(), time.monotonic()

    def stop(self):
        return self._cpu() - self.cpu0, time.monotonic() - self.wall0, self._rss()


# ----------------------------------------------------------- observador
class Observador:
    """Suscripciones comunes que registran la trayectoria y la seguridad del episodio."""

    def __init__(self, node):
        from geometry_msgs.msg import TwistStamped
        from nav_msgs.msg import Odometry
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import LaserScan
        from std_msgs.msg import Float32, String
        from tf2_msgs.msg import TFMessage

        self.node = node
        self.map_odom = None
        self.activo = False
        node.create_subscription(Odometry, "/odom", self._odom, qos_profile_sensor_data)
        node.create_subscription(TFMessage, "/tf", self._tf, 100)
        node.create_subscription(LaserScan, "/scan", self._scan, qos_profile_sensor_data)
        node.create_subscription(TwistStamped, "/cmd_vel", self._cmd, 50)
        node.create_subscription(Float32, "/red/inferencia_ms", self._inf, 50)
        node.create_subscription(String, "/red/estado", self._estado, 10)
        self.reset()

    def reset(self, goal=None):
        self.goal = goal
        self.tray = []          # (t, x, y, yaw, v, w)
        self.cmds = []          # (t, v, w)
        self.min_scan = float("inf")
        self.inferencias = []
        self.estado_red = None
        self.t_llegada = None

    def ahora(self):
        return self.node.get_clock().now().nanoseconds / 1e9

    def _odom(self, msg):
        if not self.activo or self.map_odom is None:
            return
        p = msg.pose.pose
        x, y, yaw = componer(self.map_odom, (p.position.x, p.position.y, yaw_de(p.orientation)))
        t = self.ahora()
        self.tray.append((t, x, y, yaw, msg.twist.twist.linear.x, msg.twist.twist.angular.z))
        if self.t_llegada is None and math.hypot(x - self.goal[0], y - self.goal[1]) < TOLERANCIA:
            self.t_llegada = t

    def _tf(self, msg):
        for tf in msg.transforms:
            if tf.header.frame_id == "map" and tf.child_frame_id == "odom":
                t = tf.transform
                self.map_odom = (t.translation.x, t.translation.y, yaw_de(t.rotation))

    def _scan(self, msg):
        if self.activo:
            finitos = [r for r in msg.ranges if math.isfinite(r) and r > 0.0]
            if finitos:
                self.min_scan = min(self.min_scan, min(finitos))

    def _cmd(self, msg):
        if self.activo:
            self.cmds.append((self.ahora(), msg.twist.linear.x, msg.twist.angular.z))

    def _inf(self, msg):
        if self.activo:
            self.inferencias.append(msg.data)

    def _estado(self, msg):
        self.estado_red = msg.data

    def pose(self):
        return self.tray[-1][1:4] if self.tray else None


def metricas(obs, start, goal, t0, t1):
    import numpy as np
    tray = np.array(obs.tray) if obs.tray else np.zeros((0, 6))
    fila = {"dist_inicial": round(math.hypot(goal[0] - start[0], goal[1] - start[1]), 3)}
    if len(tray) > 1:
        pasos = np.hypot(np.diff(tray[:, 1]), np.diff(tray[:, 2]))
        longitud = float(pasos.sum())
        fin = tray[-1]
        fila["longitud"] = round(longitud, 3)
        fila["dist_final"] = round(math.hypot(fin[1] - goal[0], fin[2] - goal[1]), 3)
        # Eficiencia del recorrido (recta / recorrido): solo tiene sentido si llega.
        llega = obs.t_llegada is not None
        fila["eficiencia"] = round(fila["dist_inicial"] / longitud, 3) if llega and longitud > 0.05 else ""
        dur = (obs.t_llegada or t1) - t0
        fila["vel_media"] = round(longitud / dur, 3) if dur > 0 else ""
    if len(obs.cmds) > 2:
        c = np.array(obs.cmds)
        dt = np.diff(c[:, 0])
        ok = dt > 1e-3
        # Suavidad: cambio medio de la orden por segundo simulado (menor = más suave).
        fila["suavidad_w"] = round(float(np.mean(np.abs(np.diff(c[:, 2]))[ok] / dt[ok])), 3) if ok.any() else ""
        fila["suavidad_v"] = round(float(np.mean(np.abs(np.diff(c[:, 1]))[ok] / dt[ok])), 3) if ok.any() else ""
    fila["dist_min_obst"] = round(obs.min_scan, 3) if math.isfinite(obs.min_scan) else ""
    fila["choque"] = int(obs.min_scan < UMBRAL_CHOQUE)
    fila["llegada"] = int(obs.t_llegada is not None)
    fila["t_llegada"] = round(obs.t_llegada - t0, 3) if obs.t_llegada is not None else ""
    if obs.inferencias:
        fila["inferencia_ms"] = round(sum(obs.inferencias) / len(obs.inferencias), 3)
    return fila


def guardar_trayectoria(path, obs, start, goal):
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, tray=np.array(obs.tray, dtype=np.float32),
                        cmds=np.array(obs.cmds, dtype=np.float32),
                        start=np.array(start, dtype=np.float32), goal=np.array(goal, dtype=np.float32))


# ----------------------------------------------------------- episodios
def preparar(manager, nav, episodio, config, con_nav2):
    settle = float(config.get("settle_seconds", 2))
    manager.teleport_robot(episodio["start"])
    nav.spin_sim(settle)
    nav.set_initial_pose(episodio["start"], timeout=float(config.get("initial_pose_timeout", 60)))
    nav.spin_sim(settle)
    if con_nav2:
        nav.clear_costmaps()
        nav.spin_sim(settle)


def episodio_nav2(nav, obs, medidor, episodio, timeout, wall_timeout):
    goal = (*episodio["goal"][:2], goal_yaw(episodio["goal"], episodio["start"]))
    obs.reset(goal)
    obs.activo = True
    medidor.start()
    t0 = obs.ahora()
    res = nav.navigate(episodio["goal"], episodio["start"], timeout=timeout, wall_timeout=wall_timeout)
    t1 = obs.ahora()
    cpu, wall, rss = medidor.stop()
    obs.activo = False
    fila = metricas(obs, episodio["start"], goal, t0, t1)
    fila["nav2_estado"] = res["status"]
    if fila["llegada"]:
        fila["estado"] = "llegada"
    elif res["status"] == "timeout":
        fila["estado"] = "timeout"
    else:
        fila["estado"] = "nav2_fallo"
    return fila, cpu, wall, rss, t1 - t0


def episodio_red(nav, obs, medidor, episodio, pub_goal, pub_cancel, timeout, wall_timeout):
    from geometry_msgs.msg import PoseStamped
    from std_msgs.msg import Empty

    yaw = goal_yaw(episodio["goal"], episodio["start"])
    goal = (*episodio["goal"][:2], yaw)
    obs.reset(goal)
    msg = PoseStamped()
    msg.header.frame_id = "map"
    msg.header.stamp = nav.node.get_clock().now().to_msg()
    msg.pose.position.x, msg.pose.position.y = map(float, episodio["goal"][:2])
    msg.pose.orientation.z, msg.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)

    obs.activo = True
    medidor.start()
    t0 = obs.ahora()
    wall_end = time.monotonic() + wall_timeout
    pub_goal.publish(msg)
    estado = "timeout"
    while True:
        nav.rclpy.spin_once(nav.node, timeout_sec=0.05)
        t = obs.ahora()
        pose = obs.pose()
        if obs.t_llegada is not None or obs.estado_red == "llegado":
            estado = "llegada"
            break
        if obs.min_scan < UMBRAL_CHOQUE:
            estado = "choque"
            break
        if t - t0 > timeout or time.monotonic() > wall_end:
            break
        if pose is not None and t - t0 > ATASCO_S:
            antes = [p for p in obs.tray if p[0] <= t - ATASCO_S]
            if antes and math.hypot(pose[0] - antes[-1][1], pose[1] - antes[-1][2]) < ATASCO_M:
                estado = "atascado"
                break
    t1 = obs.ahora()
    pub_cancel.publish(Empty())
    cpu, wall, rss = medidor.stop()
    nav.spin_sim(1.0, wall_cap=10.0)   # deja que el robot pare antes del siguiente episodio
    obs.activo = False
    fila = metricas(obs, episodio["start"], goal, t0, t1)
    fila["estado"] = estado
    return fila, cpu, wall, rss, t1 - t0


# ----------------------------------------------------------- orquestación
def leer_hechos(csv_path):
    hechos = set()
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as fp:
            for r in csv.DictReader(fp):
                if r["estado"] in DEFINITIVOS:
                    hechos.add((r["controlador"], r["mapa"], int(r["episodio"])))
    return hechos


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "automation_config.json")
    ap.add_argument("--maps", help="Mapas separados por comas (por defecto, los de test)")
    ap.add_argument("--split", default="test", help="Split si no se dan --maps")
    ap.add_argument("--episodes", type=int, default=20, help="Episodios por mapa (los primeros N)")
    ap.add_argument("--controladores", default="nav2,base,sin_vel",
                    help="nav2 y/o nombres de modelos de modelos/<nombre>.npz")
    ap.add_argument("--run-name", default="eval")
    ap.add_argument("--resume", action="store_true", help="Salta los episodios ya hechos")
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.no_gui:
        config["gazebo_gui"] = False
    manifest = ROOT / config.get("manifest", "dataset_maps/manifest.json")
    if args.maps:
        por_nombre = {w["name"]: w for w in load_worlds(manifest)}
        mundos = [por_nombre[m.strip()] for m in args.maps.split(",")]
    else:
        mundos = load_worlds(manifest, split=args.split)
    controladores = [c.strip() for c in args.controladores.split(",") if c.strip()]
    redes = [c for c in controladores if c != "nav2"]
    for r in redes:
        if not (ROOT / "modelos" / f"{r}.npz").exists():
            raise SystemExit(f"No existe modelos/{r}.npz: ejecuta 'uv run python -m ri.red.exportar_modelo {r}'")

    run_dir = ROOT / config.get("output_dir", "runs") / args.run_name
    csv_path = run_dir / "resultados.csv"
    if run_dir.exists() and not args.resume and not args.dry_run:
        raise SystemExit(f"Ya existe {run_dir}: usa otro --run-name o --resume")
    hechos = leer_hechos(csv_path) if args.resume else set()
    plan = []
    for w in mundos:
        eps = list(enumerate(w["episodes"][:args.episodes], 1))
        for c in controladores:
            pend = [(i, e) for i, e in eps if (c, w["name"], i) not in hechos]
            if pend:
                plan.append((w, c, pend))
    total = sum(len(p) for _, _, p in plan)
    print(f"Plan: {total} episodios ({', '.join(controladores)}) en {len(mundos)} mapas"
          + (f"; {len(hechos)} ya hechos" if hechos else ""), flush=True)
    for w, c, p in plan:
        print(f"  {w['name']} [{w.get('split')}] {c}: {len(p)} episodios")
    if args.dry_run or not plan:
        return

    import psutil
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from std_msgs.msg import Empty
    from nav2_episodes import Nav2Runner
    from world_manager import WorldManager

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({**config, "args": vars(args) | {"config": str(args.config)}},
                                                    indent=2, ensure_ascii=False), encoding="utf-8")
    dataset_root = ROOT / config.get("dataset_root", "dataset_maps")
    config_sin_nav2 = dict(config, world_launch_command=config["world_launch_command"].replace(
        "nav2:=true", "nav2:=false"))
    gestores = {True: WorldManager(config, dataset_root, run_dir),
                False: WorldManager(config_sin_nav2, dataset_root, run_dir)}
    timeout = float(config.get("episode_timeout_seconds", 120))
    wall_timeout = float(config.get("episode_wall_timeout_seconds", 1800))
    rclpy.init()
    nuevo = not csv_path.exists()
    fp = csv_path.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fp, fieldnames=CAMPOS)
    if nuevo:
        writer.writeheader()
    inicio = time.monotonic()
    hechos_ahora = 0

    # Agrupa por (mapa, con Nav2 o no) para lanzar cada mundo una sola vez por modo.
    bloques = []
    for w in mundos:
        for con_nav2 in (True, False):
            tareas = [(c, p) for ww, c, p in plan if ww is w and (c == "nav2") == con_nav2]
            if tareas:
                bloques.append((w, con_nav2, tareas))

    try:
        for w, con_nav2, tareas in bloques:
            manager = gestores[con_nav2]
            nav = None
            nodo_proc = None
            primer = tareas[0][1][0][1]
            try:
                # El arranque de Nav2 se cuelga a veces (bond de map_server): se reintenta.
                for intento in range(1, int(config.get("world_start_retries", 2)) + 2):
                    try:
                        if nav is not None:
                            nav.close()
                        manager.stop()
                        manager.start(w, primer["start"])
                        nav = Nav2Runner(action_name=config.get("nav2_action", "/navigate_to_pose"))
                        nav.set_initial_pose(primer["start"],
                                             timeout=float(config.get("initial_pose_timeout", 120)))
                        if con_nav2:
                            nav.wait_ready(timeout=float(config.get("nav2_wait_seconds", 240)))
                        break
                    except (TimeoutError, RuntimeError) as exc:
                        print(f"Arranque {intento} de {w['name']} fallido: {exc}", flush=True)
                        if intento > int(config.get("world_start_retries", 2)):
                            raise
                obs = Observador(nav.node)
                pub_goal = nav.node.create_publisher(PoseStamped, "/goal_pose", 10)
                pub_cancel = nav.node.create_publisher(Empty, "/red/cancelar", 10)
                print(f"{w['name']}: mundo listo ({'con' if con_nav2 else 'sin'} Nav2)", flush=True)

                for controlador, episodios in tareas:
                    if controlador == "nav2":
                        procs = procesos_nav2()
                        print(f"  Procesos de Nav2 medidos: "
                              f"{sorted({os.path.basename(p.cmdline()[0]) for p in procs})}", flush=True)
                    else:
                        log = (run_dir / "logs" / f"{w['name']}_{controlador}.log")
                        log.parent.mkdir(parents=True, exist_ok=True)
                        nodo_proc = subprocess.Popen(
                            [sys.executable, str(HERE / "nodo_red.py"),
                             "--modelo", str(ROOT / "modelos" / f"{controlador}.npz")],
                            stdout=log.open("a"), stderr=subprocess.STDOUT, start_new_session=True)
                        limite = time.monotonic() + 60
                        while pub_goal.get_subscription_count() == 0 and time.monotonic() < limite:
                            nav.spin_for(0.5)
                        if pub_goal.get_subscription_count() == 0:
                            raise RuntimeError(f"El nodo de la red {controlador} no arranca; mira {log}")
                        procs = [psutil.Process(nodo_proc.pid)]
                    medidor = Medidor(procs)

                    for i, ep in episodios:
                        fila = {"controlador": controlador, "mapa": w["name"], "episodio": i,
                                "estado": "error"}
                        try:
                            preparar(manager, nav, ep, config, con_nav2)
                            if controlador == "nav2":
                                res = episodio_nav2(nav, obs, medidor, ep, timeout, wall_timeout)
                            else:
                                res = episodio_red(nav, obs, medidor, ep, pub_goal, pub_cancel,
                                                   timeout, wall_timeout)
                            datos, cpu, wall, rss, sim_s = res
                            fila.update(datos)
                            fila.update({
                                "sim_s": round(sim_s, 3), "wall_s": round(wall, 3),
                                "cpu_s": round(cpu, 3),
                                "cpu_ms_por_s": round(1000 * cpu / sim_s, 2) if sim_s > 0 else "",
                                "cpu_pct": round(100 * cpu / wall, 2) if wall > 0 else "",
                                "rss_mb": round(rss, 1)})
                            fila["exito"] = int(fila["estado"] == "llegada" and not fila["choque"])
                            guardar_trayectoria(run_dir / "trayectorias" / controlador /
                                                f"{w['name']}_ep_{i:02d}.npz", obs, ep["start"], ep["goal"])
                        except Exception as exc:  # noqa: BLE001 - se anota y se sigue
                            obs.activo = False
                            fila["error"] = " ".join(f"{type(exc).__name__}: {exc}".split())
                        writer.writerow(fila)
                        fp.flush()
                        hechos_ahora += 1
                        print(f"  [{hechos_ahora}/{total}] {controlador} {w['name']} ep {i}: "
                              f"{fila['estado']} sim={fila.get('sim_s', '')} s "
                              f"cpu={fila.get('cpu_ms_por_s', '')} ms/s {fila.get('error', '')}", flush=True)
                        if fila["estado"] == "error" and not manager.is_alive():
                            raise RuntimeError("La simulación se ha caído")
                    if nodo_proc is not None:
                        os.killpg(nodo_proc.pid, signal.SIGINT)
                        nodo_proc.wait(timeout=15)
                        nodo_proc = None
            except Exception as exc:  # noqa: BLE001 - se pasa al siguiente bloque
                print(f"Error en {w['name']} ({'nav2' if con_nav2 else 'redes'}): "
                      f"{type(exc).__name__}: {exc}. Usa --resume para repetir lo que falte", flush=True)
            finally:
                if nodo_proc is not None and nodo_proc.poll() is None:
                    os.killpg(nodo_proc.pid, signal.SIGKILL)
                if nav is not None:
                    nav.close()
                manager.stop()
    finally:
        fp.close()
        if rclpy.ok():
            rclpy.shutdown()
    print(f"Terminado: {hechos_ahora} episodios en {(time.monotonic() - inicio) / 60:.1f} min. "
          f"Resultados en {csv_path}", flush=True)


if __name__ == "__main__":
    main()
