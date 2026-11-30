"""Gestor de mundos para Gazebo Harmonic.
"""
import math
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path


class WorldManager:
    def __init__(self, config, dataset_root):
        self.config = config
        self.dataset_root = Path(dataset_root).resolve()
        self.launch_process = None

    def start(self, world_entry):
        world_path = (self.dataset_root / world_entry["world"]).resolve()
        map_path = (self.dataset_root / world_entry["map"]).resolve()
        if not world_path.exists() or not map_path.exists():
            raise FileNotFoundError(f"Falta mundo o mapa: {world_path} / {map_path}")
        if world_path.suffix != ".sdf":
            raise ValueError(
                f"{world_path.name} parece de Gazebo Classic. "
                "Regenerad con gen_maps.py --sim gz y el mismo seed."
            )
        template = self.config.get("world_launch_command")
        if not template:
            raise ValueError("Configura world_launch_command con el launch REAL del aula")
        command = shlex.split(template.format(world=str(world_path), map=str(map_path)))
        print("Iniciando:", " ".join(command), flush=True)
        self.launch_process = subprocess.Popen(command, start_new_session=True)
        time.sleep(float(self.config.get("startup_seconds", 12)))
        if self.launch_process.poll() is not None:
            raise RuntimeError("El proceso que lanza el mundo ha terminado")

    def reset_robot(self, start_pose):
        """Reposiciona en Gazebo y reinicializa AMCL. Requiere servicio set_pose disponible."""
        name = self.config.get("robot_entity_name")
        if not name:
            raise ValueError("Falta robot_entity_name en config.json")
        x, y, yaw = map(float, start_pose)
        z = float(self.config.get("robot_spawn_z", 0.1))
        world = self.config.get("gazebo_world_name", "default")
        # Gazebo Sim UserCommands (servicio /world/default/set_pose).
        req = (f'name: "{name}" position: {{x: {x}, y: {y}, z: {z}}} '
               f'orientation: {{z: {math.sin(yaw/2)}, w: {math.cos(yaw/2)}}}')
        cmd = ["gz", "service", "-s", f"/world/{world}/set_pose",
               "--reqtype", "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean",
               "--timeout", "5000", "--req", req]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=12)
        if result.returncode or "data: true" not in result.stdout.lower():
            raise RuntimeError(f"No se pudo mover el robot en Gazebo: {result.stdout} {result.stderr}")

        # Publica pose inicial en AMCL (localización en marco map).
        # Debe haber suscriptor /initialpose; comprobarlo en el aula.
        qz, qw = math.sin(yaw / 2), math.cos(yaw / 2)
        import json
        cov = [0.0] * 36
        cov[0], cov[7], cov[35] = 0.25, 0.25, 0.07
        msg = json.dumps({
            "header": {"frame_id": "map"},
            "pose": {"pose": {
                "position": {"x": x, "y": y, "z": 0.0},
                "orientation": {"z": qz, "w": qw}
            }, "covariance": cov}
        })
        res = subprocess.run(["ros2", "topic", "pub", "--once", "/initialpose",
                              "geometry_msgs/msg/PoseWithCovarianceStamped", msg],
                             capture_output=True, text=True, timeout=15)
        if res.returncode:
            raise RuntimeError(f"Fallo al reinicializar AMCL: {res.stderr}")
        time.sleep(float(self.config.get("settle_seconds", 3)))

    def stop(self):
        if self.launch_process and self.launch_process.poll() is None:
            os.killpg(self.launch_process.pid, signal.SIGINT)
            try:
                self.launch_process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(self.launch_process.pid, signal.SIGTERM)
                self.launch_process.wait(timeout=5)
        self.launch_process = None
