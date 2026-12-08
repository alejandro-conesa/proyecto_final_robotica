"""Graba cada episodio con rosbag2 y guarda sus metadatos en episode.json.

No realiza entrenamiento ni conversión a tensores.
"""
import json
import shutil
import signal
import subprocess
import time
from pathlib import Path

DEFAULT_TOPICS = ["/scan", "/odom", "/cmd_vel", "/tf", "/tf_static", "/clock", "/amcl_pose", "/plan"]


class DatasetRecorder:
    def __init__(self, base_dir, config, log_dir=None):
        self.base_dir = Path(base_dir).resolve()
        self.log_dir = Path(log_dir).resolve() if log_dir else self.base_dir
        self.config = config
        self.proc = None
        self.current_path = None
        self.log_fp = None

    def start(self, world_name, episode_number):
        if self.proc is not None:
            raise RuntimeError("Ya hay un rosbag grabándose")
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        folder = self.base_dir / f"{world_name}_ep_{episode_number:02d}"
        if folder.exists():
            raise FileExistsError(f"Rosbag ya existente: {folder}")
        topics = self.config.get("topics", DEFAULT_TOPICS)
        if not topics:
            raise ValueError("Configura al menos un topic para rosbag")
        cmd = ["ros2", "bag", "record", "-o", str(folder), "--use-sim-time", *topics]
        # El log va a fichero: un PIPE sin leer puede llenarse y bloquear la grabación.
        self.log_fp = (self.log_dir / f"{folder.name}_record.log").open("w", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, stdout=self.log_fp, stderr=subprocess.STDOUT)
        self.current_path = folder
        time.sleep(float(self.config.get("bag_startup_seconds", 2)))
        if self.proc.poll() is not None:
            self.proc = None
            self.current_path = None
            self._close_log()
            raise RuntimeError(f"ros2 bag record terminó antes de tiempo (ver {self.log_dir})")
        return folder

    def stop(self, keep=True, metadata=None):
        """Para la grabación. Si keep, escribe episode.json; si no, borra el bag."""
        if self.proc is None:
            return None
        proc = self.proc
        path = self.current_path
        self.proc = None
        self.current_path = None
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        self._close_log()
        if path is None or not path.exists():
            return None
        if not keep:
            shutil.rmtree(path)
            return None
        if metadata is not None:
            (path / "episode.json").write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def _close_log(self):
        if self.log_fp is not None:
            self.log_fp.close()
            self.log_fp = None
