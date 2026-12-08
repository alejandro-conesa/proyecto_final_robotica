"""Gestor de mundos para Gazebo Harmonic + TurtleBot4.

Un solo launch por mundo (turtlebot4_gz.launch.py) arranca a la vez la
simulación, la localización (AMCL con el mapa del mundo) y Nav2.

Detalles comprobados al ejecutarlo de verdad (ROS 2 Jazzy, TurtleBot4):
- El argumento ``world:=`` del launch se usa como fichero (``<world>.sdf``)
  y también como nombre del mundo en los topics del bridge
  (``/world/<world>/model/...``). Por eso se copia el .sdf a una carpeta
  temporal como ``<gazebo_world_name>.sdf`` y se lanza desde ella.
- La URDF de la Create3 ya añade el sistema ``Sensors`` (motor ``ogre``).
  Nuestros .sdf traen otro ``Sensors`` con ``ogre2`` y los dos juntos hacen
  que gz sim se caiga (segfault en Ogre). La copia temporal lo elimina; el
  .sdf original del dataset no se modifica.
- El launch spawnea una base de carga (``standard_dock``) junto al robot. Se
  borra al arrancar porque sería un obstáculo que no está en el mapa.
"""
import math
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import time
from pathlib import Path

SENSORS_PLUGIN_RE = re.compile(
    r"\s*<plugin[^>]*gz-sim-sensors-system[^>]*?(?:/>|>.*?</plugin>)", re.S)


def stage_world(world_path, stage_dir, world_name="default"):
    """Copia el .sdf como <world_name>.sdf sin el plugin Sensors duplicado."""
    text = Path(world_path).read_text(encoding="utf-8")
    if f'<world name="{world_name}"' not in text:
        raise ValueError(f"{world_path} no define <world name=\"{world_name}\">")
    text = SENSORS_PLUGIN_RE.sub("", text)
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    staged = stage_dir / f"{world_name}.sdf"
    staged.write_text(text, encoding="utf-8")
    return staged


def _gz_service(service, reqtype, req, timeout_ms=5000):
    cmd = ["gz", "service", "-s", service, "--reqtype", reqtype,
           "--reptype", "gz.msgs.Boolean", "--timeout", str(timeout_ms), "--req", req]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_ms / 1000 + 10)
    return res.returncode == 0 and "data: true" in res.stdout.lower(), res


class WorldManager:
    def __init__(self, config, dataset_root, run_dir):
        self.config = config
        self.dataset_root = Path(dataset_root).resolve()
        self.run_dir = Path(run_dir).resolve()
        self.world_name = config.get("gazebo_world_name", "default")
        self.launch_process = None
        self.log_fp = None
        # Con --network host, gz-transport descubre por multicast los Gazebo de otros
        # PCs del aula (todos con el mundo "default"). ROS_DOMAIN_ID no lo evita:
        # una partición propia aísla Gazebo, el bridge y los comandos `gz`.
        if not os.environ.get("GZ_PARTITION"):
            os.environ["GZ_PARTITION"] = (
                f"ri_{socket.gethostname()}_{os.environ.get('ROS_DOMAIN_ID', '0')}")
        print(f"GZ_PARTITION={os.environ['GZ_PARTITION']}", flush=True)
        self.launch_env = self._launch_env()

    def _launch_env(self):
        """Entorno del launch, con un overlay de paquetes si hace falta (sin sudo).

        1. Motor de render de los sensores del robot. La URDF de la Create3 fija
           <render_engine>ogre</render_engine>. Con la GPU de WSL (Docker Desktop en
           Windows, Mesa D3D12) el gpu_lidar de ``ogre`` devuelve siempre range_min
           (0,164 m) y Nav2 no mueve el robot; con ``ogre2`` mide bien. En Linux nativo
           (laboratorio) se deja ``ogre``.
        2. Ventana de Gazebo. Con D3D12 la GUI se cae a veces (segfault en MinimalScene)
           y arrastra la simulación. ``gazebo_gui: false`` lanza solo el servidor (-s).

        Los paquetes modificados se copian a ~/.cache/ri_render_overlay/<variante> y ese
        prefijo se antepone a AMENT_PREFIX_PATH solo para el proceso del launch.
        """
        engine = self.config.get("sensors_render_engine", "auto")
        if engine == "auto":
            engine = "ogre2" if os.path.exists("/dev/dxg") else "ogre"
        gui = bool(self.config.get("gazebo_gui", True))
        print(f"Motor de render de los sensores del robot: {engine}; "
              f"ventana de Gazebo: {'sí' if gui else 'no'}", flush=True)
        env = os.environ.copy()
        patches = []  # (paquete, fichero relativo, texto original, texto nuevo)
        if engine != "ogre":
            patches.append(("irobot_create_description", "urdf/create3.urdf.xacro",
                            "<render_engine>ogre</render_engine>",
                            f"<render_engine>{engine}</render_engine>"))
        if not gui:
            patches.append(("turtlebot4_gz_bringup", "launch/sim.launch.py",
                            "' -r',", "' -r -s',"))
        if not patches:
            return env
        from ament_index_python.packages import get_package_share_directory

        prefix = Path.home() / ".cache" / "ri_render_overlay" / f"{engine}_{'gui' if gui else 'nogui'}"
        for pkg, rel, old, new in patches:
            dst = prefix / "share" / pkg
            if dst.exists():
                continue
            tmp = prefix / "share" / f".{pkg}.tmp"
            if tmp.exists():
                shutil.rmtree(tmp)
            shutil.copytree(get_package_share_directory(pkg), tmp)
            target = tmp / rel
            text = target.read_text(encoding="utf-8")
            if old not in text:
                raise RuntimeError(f"No se encontró {old!r} en {target}")
            target.write_text(text.replace(old, new), encoding="utf-8")
            tmp.rename(dst)
            marker = prefix / "share" / "ament_index" / "resource_index" / "packages" / pkg
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("", encoding="utf-8")
        env["AMENT_PREFIX_PATH"] = f"{prefix}:{env.get('AMENT_PREFIX_PATH', '')}"
        return env

    def is_alive(self):
        """True si el launch sigue vivo y Gazebo responde (ofrece set_pose)."""
        if self.launch_process is None or self.launch_process.poll() is not None:
            return False
        try:
            services = subprocess.run(["gz", "service", "-l"], capture_output=True,
                                      text=True, timeout=15).stdout
        except subprocess.TimeoutExpired:
            return False
        return f"/world/{self.world_name}/set_pose" in services

    # ------------------------------------------------------------------ inicio
    def start(self, world_entry, spawn_pose):
        world_path = (self.dataset_root / world_entry["world"]).resolve()
        map_path = (self.dataset_root / world_entry["map"]).resolve()
        if not world_path.exists() or not map_path.exists():
            raise FileNotFoundError(f"Falta mundo o mapa: {world_path} / {map_path}")
        if world_path.suffix != ".sdf":
            raise ValueError(f"{world_path.name} parece de Gazebo Classic. "
                             "Regenerad con gen_maps.py --sim gz y el mismo seed.")
        template = self.config.get("world_launch_command")
        if not template:
            raise ValueError("Configura world_launch_command en automation_config.json")

        self.kill_leftovers()
        stage_dir = self.run_dir / "gz_world" / world_entry["name"]
        stage_world(world_path, stage_dir, self.world_name)
        x, y, yaw = map(float, spawn_pose)
        command = shlex.split(template.format(
            world_name=self.world_name, map=str(map_path), x=x, y=y, yaw=yaw))

        log_path = self.run_dir / "logs" / f"{world_entry['name']}_launch.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_fp = log_path.open("a", encoding="utf-8")  # "a": conserva los reintentos
        print(f"Iniciando {world_entry['name']} (log: {log_path})", flush=True)
        print("  " + " ".join(command), flush=True)
        # cwd=stage_dir: gz sim encuentra <world_name>.sdf en el directorio actual.
        self.launch_process = subprocess.Popen(
            command, cwd=stage_dir, start_new_session=True, env=self.launch_env,
            stdout=self.log_fp, stderr=subprocess.STDOUT)

        self._wait_for_gazebo(float(self.config.get("startup_seconds", 60)))
        for entity in self.config.get("remove_entities", ["standard_dock"]):
            self.remove_entity(entity)

    def _wait_for_gazebo(self, timeout):
        """Espera a que exista el servicio set_pose y el modelo del robot."""
        service = f"/world/{self.world_name}/set_pose"
        robot = self.config.get("robot_entity_name", "turtlebot4")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._check_alive()
            try:
                services = subprocess.run(["gz", "service", "-l"], capture_output=True,
                                          text=True, timeout=10).stdout
                if service in services:
                    models = subprocess.run(["gz", "model", "--list"], capture_output=True,
                                            text=True, timeout=10).stdout
                    if re.search(rf"^\s*-\s*{re.escape(robot)}\s*$", models, re.M):
                        return
            except subprocess.TimeoutExpired:
                pass
            time.sleep(2)
        raise TimeoutError(f"Gazebo no ofrece {service} con el modelo '{robot}' "
                           f"tras {timeout:.0f} s. Revisa el log del launch")

    def _check_alive(self):
        if self.launch_process is None or self.launch_process.poll() is not None:
            raise RuntimeError("El launch del mundo ha terminado. Revisa el log del launch")

    def remove_entity(self, name):
        ok, res = _gz_service(f"/world/{self.world_name}/remove", "gz.msgs.Entity",
                              f'name: "{name}", type: MODEL')
        print(f"  Eliminar '{name}' de Gazebo: {'ok' if ok else 'no encontrado'}", flush=True)
        return ok

    # ----------------------------------------------------------- episodios
    def teleport_robot(self, start_pose):
        """Mueve el robot en Gazebo al inicio del episodio (no toca AMCL)."""
        self._check_alive()
        name = self.config.get("robot_entity_name", "turtlebot4")
        x, y, yaw = map(float, start_pose)
        z = float(self.config.get("robot_spawn_z", 0.0))
        req = (f'name: "{name}", position: {{x: {x}, y: {y}, z: {z}}}, '
               f'orientation: {{x: 0, y: 0, z: {math.sin(yaw / 2)}, w: {math.cos(yaw / 2)}}}')
        ok, res = _gz_service(f"/world/{self.world_name}/set_pose", "gz.msgs.Pose", req)
        if not ok:
            raise RuntimeError(f"No se pudo mover el robot en Gazebo: {res.stdout} {res.stderr}")

    # ----------------------------------------------------------------- cierre
    def stop(self):
        proc = self.launch_process
        self.launch_process = None
        if proc is not None and proc.poll() is None:
            for sig, wait in ((signal.SIGINT, 30), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(timeout=wait)
                    break
                except subprocess.TimeoutExpired:
                    continue
        if self.log_fp is not None:
            self.log_fp.close()
            self.log_fp = None
        self.kill_leftovers()

    def kill_leftovers(self):
        """Mata procesos huérfanos de una ejecución anterior (gz sim, bridges, Nav2...)."""
        patterns = self.config.get("leftover_process_patterns", [])
        killed = False
        for pattern in patterns:
            res = subprocess.run(["pkill", "-9", "-f", pattern], capture_output=True)
            killed = killed or res.returncode == 0
        if killed:
            time.sleep(float(self.config.get("after_kill_seconds", 5)))
