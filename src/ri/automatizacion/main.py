#!/usr/bin/env python3
"""Coordina 20 intentos por mapa, con selección aleatoria sin repetición.

Prueba en Windows: python src/ri/automatizacion/main.py --dry-run
Ejecución en entorno ROS 2 Jazzy/Gazebo Harmonic: python3 src/ri/automatizacion/main.py
"""
import argparse
import csv
import json
import random
from pathlib import Path

from nav2_episodes import load_worlds, Nav2Runner
from world_manager import WorldManager
from dataset_recorder import DatasetRecorder

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "automation_config.json"


def make_plan(config, root=ROOT):
    manifest_path = (root / config.get("manifest", "dataset_maps/manifest.json")).resolve()
    worlds = load_worlds(manifest_path, split=config.get("split", "train"))
    count = int(config.get("max_worlds", 2))
    per_world = int(config.get("episodes_per_world", 20))
    if count < 1 or per_world < 1:
        raise ValueError("max_worlds y episodes_per_world deben ser positivos")
    eligible = [w for w in worlds if len(w.get("episodes", [])) >= per_world]
    if count > len(eligible):
        raise ValueError(f"Se piden {count} mapas, pero solo hay {len(eligible)} con {per_world} episodios")
    seed = config.get("seed", 2026)
    selected = random.Random(seed).sample(eligible, count)
    return [(world, world["episodes"][:per_world]) for world in selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dry-run", action="store_true", help="Muestra el plan sin arrancar ROS/Gazebo")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    plan = make_plan(config)
    total = sum(len(eps) for _, eps in plan)
    print(f"Plan: {total} intentos; {len(plan)} mapas; {config.get('episodes_per_world',20)} por mapa")
    for i, (w, eps) in enumerate(plan, 1):
        print(f"Bloque {i}: {w['name']} [{w.get('split')}] => {len(eps)} intentos")
    if args.dry_run:
        print("DRY-RUN: planificación comprobada; Gazebo y Nav2 NO se han ejecutado.")
        return

    if not config.get("world_launch_command"):
        raise ValueError("Falta world_launch_command: configura el launch real del laboratorio")
    if not config.get("robot_entity_name"):
        raise ValueError("Falta robot_entity_name: nombre de la entidad TurtleBot en Gazebo")
    dataset_root = (ROOT / config.get("dataset_root", "dataset_maps")).resolve()
    for world, _ in plan:
        path = dataset_root / world["world"]
        if path.suffix != ".sdf":
            raise ValueError(f"{path.name} es de Gazebo Classic: Irene requiere .sdf de Harmonic. Regenerad los mapas con --sim gz")

    import rclpy
    manager = WorldManager(config, dataset_root)
    recorder = DatasetRecorder((ROOT / config.get("bags_dir", "episode_bags")).resolve(), config)
    out = (ROOT / config.get("results_csv", "results/episodes.csv")).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"Ya existe {out}. Cambia results_csv o respalda los resultados")
    rclpy.init()
    attempt = 0
    try:
        with out.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=["attempt", "world", "episode_in_world", "status", "seconds", "rosbag", "error"])
            writer.writeheader()
            for world, episodes in plan:
                nav = None
                try:
                    manager.start(world)
                    nav = Nav2Runner(action_name=config.get("nav2_action", "/navigate_to_pose"),
                                     frame_id=config.get("goal_frame", "map"))
                    nav.wait_ready(timeout=float(config.get("nav2_wait_seconds", 90)))
                    for i, episode in enumerate(episodes, 1):
                        attempt += 1
                        row = {"attempt": attempt, "world": world["name"], "episode_in_world": i,
                               "status": "error", "seconds": "", "rosbag": "", "error": ""}
                        try:
                            manager.reset_robot(episode["start"])
                            bag_path = recorder.start(world["name"], i)
                            row["rosbag"] = str(bag_path)
                            outcome = nav.navigate(episode["goal"], episode["start"],
                                                   timeout=float(config.get("episode_timeout_seconds", 120)))
                            row["status"] = outcome["status"]
                            row["seconds"] = round(outcome["seconds"], 3)
                        except Exception as exc:
                            row["error"] = str(exc)
                            print(f"Error intento {attempt}: {exc}", flush=True)
                        finally:
                            recorder.stop(keep=(row["status"] == "succeeded") or
                                          bool(config.get("keep_failed_bags", False)))
                            writer.writerow(row)
                            fp.flush()
                            print(row, flush=True)
                finally:
                    if nav is not None:
                        nav.close()
                    manager.stop()
    finally:
        recorder.stop()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
