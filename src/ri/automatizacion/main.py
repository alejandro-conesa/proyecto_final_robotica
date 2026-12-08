#!/usr/bin/env python3
"""Coordina los episodios de Nav2 por mapa, con selección aleatoria sin repetición.

Prueba sin ROS:     python3 src/ri/automatizacion/main.py --dry-run
Prueba corta:       python3 src/ri/automatizacion/main.py --worlds 1 --episodes 2
Mapas concretos:    python3 src/ri/automatizacion/main.py --maps map_007,map_008 --max-minutes 100 --run-name pc1
Continuar:          python3 src/ri/automatizacion/main.py --resume --run-name pc1
Ejecución completa: python3 src/ri/automatizacion/main.py

Cada ejecución escribe en <output_dir>/<marca de tiempo>/:
    episodes.csv         una fila por intento
    bags/<mapa>_ep_NN/   rosbag2 + episode.json (inicio, destino, resultado)
    logs/                logs del launch y de ros2 bag
    gz_world/            copia temporal del .sdf que usa Gazebo
"""
import argparse
import csv
import json
import random
import shutil
import time
from datetime import datetime
from pathlib import Path

from nav2_episodes import load_worlds, goal_yaw

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "automation_config.json"
CSV_FIELDS = ["attempt", "world", "episode_in_world", "status", "seconds", "sim_seconds",
              "final_distance", "rosbag", "error"]


def make_plan(config, root=ROOT):
    """Devuelve [(mundo, [(nº de episodio desde 1, episodio), ...]), ...]."""
    manifest_path = (root / config.get("manifest", "dataset_maps/manifest.json")).resolve()
    per_world = int(config.get("episodes_per_world", 20))
    if per_world < 1:
        raise ValueError("episodes_per_world debe ser positivo")

    def numbered(world):
        return world, list(enumerate(world["episodes"][:per_world], 1))

    if config.get("maps"):
        # Mapas elegidos a mano (cualquier split), en el orden indicado.
        by_name = {w["name"]: w for w in load_worlds(manifest_path)}
        unknown = [m for m in config["maps"] if m not in by_name]
        if unknown:
            raise ValueError(f"Mapas que no están en el manifiesto: {', '.join(unknown)}")
        return [numbered(by_name[m]) for m in config["maps"]]

    worlds = load_worlds(manifest_path, split=config.get("split", "train"))
    eligible = [w for w in worlds if len(w.get("episodes", [])) >= per_world]
    if str(config.get("max_worlds", 2)).lower() == "all":
        # Todos los mapas del split, en el orden del manifiesto (map_000, map_001...).
        return [numbered(world) for world in eligible]
    count = int(config.get("max_worlds", 2))
    if count < 1:
        raise ValueError("max_worlds debe ser positivo o 'all'")
    if count > len(eligible):
        raise ValueError(f"Se piden {count} mapas, pero solo hay {len(eligible)} con {per_world} episodios")
    seed = config.get("seed", 2026)
    selected = random.Random(seed).sample(eligible, count)
    return [numbered(world) for world in selected]


# Estados definitivos: con --resume no se repiten. "error", "send_timeout" y
# "world_error" son fallos de la automatización, no de Nav2, y sí se repiten.
FINAL_STATUSES = {"succeeded", "failed", "timeout", "rejected"}


def read_done(csv_path):
    """Episodios ya terminados de una ejecución anterior y último nº de intento."""
    done, last_attempt = set(), 0
    if not csv_path.exists():
        return done, last_attempt
    with csv_path.open(newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            if row.get("attempt", "").isdigit():
                last_attempt = max(last_attempt, int(row["attempt"]))
            if row.get("status") in FINAL_STATUSES and row.get("episode_in_world", "").isdigit():
                done.add((row["world"], int(row["episode_in_world"])))
    return done, last_attempt


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dry-run", action="store_true", help="Muestra el plan sin arrancar ROS/Gazebo")
    parser.add_argument("--split", choices=["train", "val", "test"], help="Sobrescribe split")
    parser.add_argument("--worlds", help="Sobrescribe max_worlds: un número o 'all' (todos los del split)")
    parser.add_argument("--episodes", type=int, help="Sobrescribe episodes_per_world (pruebas)")
    parser.add_argument("--maps", help="Mapas concretos separados por comas (p. ej. map_007,map_008). "
                                       "Ignora --split y --worlds")
    parser.add_argument("--max-minutes", type=float,
                        help="No empieza episodios nuevos pasados estos minutos (para con limpieza)")
    parser.add_argument("--resume", action="store_true",
                        help="Continúa la ejecución --run-name: usa su config.json y salta los "
                             "episodios ya terminados")
    parser.add_argument("--no-gui", action="store_true",
                        help="Gazebo sin ventana (más estable y rápido en Windows/WSL)")
    parser.add_argument("--run-name", help="Nombre de la carpeta de salida (por defecto, fecha y hora)")
    return parser.parse_args()


def run_world(world, episodes, config, manager, recorder, writer, fp, attempt, deadline=None):
    """Arranca un mundo, ejecuta sus episodios y lo cierra.

    episodes: [(nº de episodio, episodio), ...]. Devuelve (último nº de intento, parado
    por tiempo)."""
    from nav2_episodes import Nav2Runner

    timeout = float(config.get("episode_timeout_seconds", 120))  # tiempo simulado
    keep_failed = bool(config.get("keep_failed_bags", False))
    nav = None
    out_of_time = False
    restarts_left = int(config.get("world_restarts_max", 5))

    def bring_up(spawn_pose):
        """(Re)arranca el mundo con el robot en spawn_pose y espera a Nav2 activo.

        El arranque de Nav2 a veces se cuelga (el lifecycle_manager se queda esperando
        el bond de map_server). Si no se activa a tiempo, se relanza el mundo."""
        nonlocal nav
        retries = int(config.get("world_start_retries", 2))
        for start_try in range(1, retries + 2):
            try:
                if nav is not None:
                    nav.close()
                    nav = None
                manager.stop()
                manager.start(world, spawn_pose)
                nav = Nav2Runner(action_name=config.get("nav2_action", "/navigate_to_pose"),
                                 frame_id=config.get("goal_frame", "map"))
                # Sin pose inicial AMCL no publica map->odom y Nav2 no termina de activarse.
                nav.set_initial_pose(spawn_pose, timeout=float(config.get("initial_pose_timeout", 120)))
                nav.wait_ready(timeout=float(config.get("nav2_wait_seconds", 240)))
                print(f"Nav2 activo en {world['name']}", flush=True)
                return
            except (TimeoutError, RuntimeError) as exc:
                print(f"Arranque {start_try} de {world['name']} fallido: {exc}", flush=True)
                if start_try > retries:
                    raise

    try:
        # El robot aparece ya en el inicio del primer episodio pendiente: en 11 mundos
        # hay un obstáculo en (0,0), que es el spawn por defecto del launch.
        bring_up(episodes[0][1]["start"])

        for i, episode in episodes:
            if deadline is not None and time.monotonic() > deadline:
                print(f"Límite de tiempo alcanzado: se para antes de {world['name']} ep {i}", flush=True)
                out_of_time = True
                break
            # Si Gazebo (o su ventana, que lo arrastra) se ha caído, se relanza el mundo
            # en vez de fallar todos los episodios restantes.
            if not manager.is_alive() and restarts_left > 0:
                restarts_left -= 1
                print(f"La simulación de {world['name']} se ha caído: se relanza", flush=True)
                bring_up(episode["start"])
            attempt += 1
            row = {"attempt": attempt, "world": world["name"], "episode_in_world": i,
                   "status": "error", "seconds": "", "sim_seconds": "", "final_distance": "",
                   "rosbag": "", "error": ""}
            outcome = {}
            try:
                # Las esperas son en tiempo simulado: la simulación puede ir más lenta que el real.
                settle = float(config.get("settle_seconds", 2))
                for prep_try in (1, 2):
                    try:
                        manager.teleport_robot(episode["start"])
                        nav.spin_sim(settle)
                        nav.set_initial_pose(episode["start"],
                                             timeout=float(config.get("initial_pose_timeout", 60)))
                        break
                    except (RuntimeError, TimeoutError) as exc:
                        # Gazebo o AMCL no responden: se relanza el mundo y se repite.
                        if prep_try == 2 or restarts_left <= 0:
                            raise
                        restarts_left -= 1
                        print(f"Fallo preparando {world['name']} ep {i} ({exc}): se relanza el mundo",
                              flush=True)
                        bring_up(episode["start"])
                nav.spin_sim(settle)
                nav.clear_costmaps()
                nav.spin_sim(settle)
                recorder.start(world["name"], i)
                outcome = nav.navigate(episode["goal"], episode["start"], timeout=timeout,
                                       wall_timeout=float(config.get("episode_wall_timeout_seconds", 1800)))
                row["status"] = outcome["status"]
                row["seconds"] = round(outcome["seconds"], 3)
                row["sim_seconds"] = round(outcome["sim_seconds"], 3)
                if outcome.get("final_distance") is not None:
                    row["final_distance"] = round(outcome["final_distance"], 3)
            except Exception as exc:  # noqa: BLE001 - se anota y se sigue con el siguiente
                row["error"] = " ".join(f"{type(exc).__name__}: {exc}".split())
                print(f"Error intento {attempt}: {row['error']}", flush=True)
            finally:
                metadata = {
                    "world": world["name"], "split": world.get("split"),
                    "world_file": world["world"], "map_file": world["map"],
                    "episode_in_world": i, "attempt": attempt,
                    "start": episode["start"], "goal": episode["goal"],
                    "goal_yaw": goal_yaw(episode["goal"], episode["start"]),
                    "frame_id": config.get("goal_frame", "map"),
                    **{k: v for k, v in outcome.items() if k != "goal_yaw"},
                    "error": row["error"],
                }
                bag = recorder.stop(keep=(row["status"] == "succeeded") or keep_failed, metadata=metadata)
                row["rosbag"] = str(bag) if bag else ""
                writer.writerow(row)
                fp.flush()
                print(row, flush=True)
    except Exception as exc:  # noqa: BLE001 - el mundo falla entero, se pasa al siguiente
        print(f"Error en el mundo {world['name']}: {type(exc).__name__}: {exc}", flush=True)
        writer.writerow({"attempt": "", "world": world["name"], "episode_in_world": "",
                         "status": "world_error", "error": f"{type(exc).__name__}: {exc}"})
        fp.flush()
    finally:
        recorder.stop(keep=False)
        if nav is not None:
            nav.close()
        manager.stop()
    return attempt, out_of_time


def main():
    args = parse_args()
    run_dir = None
    if args.resume:
        if not args.run_name:
            raise SystemExit("--resume necesita --run-name con la ejecución a continuar")
        base = json.loads(args.config.read_text(encoding="utf-8"))
        run_dir = (ROOT / base.get("output_dir", "runs") / args.run_name).resolve()
        if not (run_dir / "config.json").exists():
            raise SystemExit(f"No existe {run_dir / 'config.json'}: nada que continuar")
        # Se continúa con la configuración guardada (split, mapas, episodios...).
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if any(v is not None for v in (args.split, args.worlds, args.episodes, args.maps)):
            print("Aviso: con --resume se ignoran --split/--worlds/--episodes/--maps "
                  "(se usa el config.json de la ejecución)", flush=True)
    else:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        if args.split is not None:
            config["split"] = args.split
        if args.worlds is not None:
            config["max_worlds"] = args.worlds
        if args.episodes is not None:
            config["episodes_per_world"] = args.episodes
        if args.maps:
            config["maps"] = [m.strip() for m in args.maps.split(",") if m.strip()]

    if args.no_gui:
        config["gazebo_gui"] = False  # no es parte del plan: vale también con --resume
    plan = make_plan(config)
    done, last_attempt = read_done(run_dir / "episodes.csv") if run_dir else (set(), 0)
    plan = [(w, [(i, ep) for i, ep in eps if (w["name"], i) not in done]) for w, eps in plan]
    plan = [(w, eps) for w, eps in plan if eps]
    total = sum(len(eps) for _, eps in plan)
    origin = f"mapas {','.join(config['maps'])}" if config.get("maps") else config.get("split", "train")
    print(f"Plan [{origin}]: {total} intentos pendientes en {len(plan)} mapas"
          + (f" ({len(done)} ya terminados)" if done else ""))
    for i, (w, eps) in enumerate(plan, 1):
        print(f"Bloque {i}: {w['name']} [{w.get('split')}] => {len(eps)} intentos")
    if args.max_minutes:
        print(f"Límite: no se empiezan episodios nuevos pasados {args.max_minutes:g} min", flush=True)
    if args.dry_run:
        print("DRY-RUN: planificación comprobada; Gazebo y Nav2 NO se han ejecutado.")
        return

    if not config.get("world_launch_command"):
        raise ValueError("Falta world_launch_command en automation_config.json")
    if not config.get("robot_entity_name"):
        raise ValueError("Falta robot_entity_name: nombre de la entidad TurtleBot en Gazebo")
    dataset_root = (ROOT / config.get("dataset_root", "dataset_maps")).resolve()
    for world, _ in plan:
        path = dataset_root / world["world"]
        if path.suffix != ".sdf":
            raise ValueError(f"{path.name} es de Gazebo Classic. Regenerad los mapas con --sim gz")

    if not plan:
        print("No queda ningún episodio pendiente.")
        return
    if run_dir is None:
        run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = (ROOT / config.get("output_dir", "runs") / run_name).resolve()
        if run_dir.exists():
            raise FileExistsError(f"Ya existe {run_dir}. Usa otro --run-name, o --resume para continuarla")
        run_dir.mkdir(parents=True)
        (run_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    else:
        # Bags a medias de episodios que se van a repetir (p. ej. por un corte).
        for w, eps in plan:
            for i, _ in eps:
                stale = run_dir / "bags" / f"{w['name']}_ep_{i:02d}"
                if stale.exists():
                    shutil.rmtree(stale)
    print(f"Salida: {run_dir}", flush=True)

    try:
        import rclpy
    except ModuleNotFoundError as exc:
        raise SystemExit("No se encuentra rclpy: ejecuta 'source /opt/ros/jazzy/setup.bash' "
                         "y usa el python3 del sistema (no uv)") from exc
    from world_manager import WorldManager
    from dataset_recorder import DatasetRecorder

    manager = WorldManager(config, dataset_root, run_dir)
    recorder = DatasetRecorder(run_dir / "bags", config, log_dir=run_dir / "logs")
    rclpy.init()
    attempt = last_attempt
    started = time.monotonic()
    deadline = started + args.max_minutes * 60 if args.max_minutes else None
    out_of_time = False
    csv_path = run_dir / "episodes.csv"
    new_csv = not csv_path.exists()
    try:
        with csv_path.open("a", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=CSV_FIELDS)
            if new_csv:
                writer.writeheader()
            for world, episodes in plan:
                if deadline is not None and time.monotonic() > deadline:
                    out_of_time = True
                    break
                attempt, out_of_time = run_world(world, episodes, config, manager, recorder,
                                                 writer, fp, attempt, deadline)
                if out_of_time:
                    break
    finally:
        recorder.stop(keep=False)
        manager.stop()
        if rclpy.ok():
            rclpy.shutdown()
    done_now, _ = read_done(csv_path)
    pending = sum(1 for w, eps in make_plan(config) for i, _ in eps if (w["name"], i) not in done_now)
    print(f"{'Parado por tiempo' if out_of_time else 'Terminado'}: {attempt - last_attempt} intentos "
          f"en {(time.monotonic() - started) / 60:.1f} min. Resultados en {run_dir}", flush=True)
    if pending:
        print(f"Quedan {pending} episodios. Para continuar:\n"
              f"  python3 src/ri/automatizacion/main.py --resume --run-name {run_dir.name}", flush=True)


if __name__ == "__main__":
    main()
