"""Graba cada episodio con rosbag2. No realiza entrenamiento ni conversión a tensores."""
import shutil
import signal
import subprocess
import time
from pathlib import Path


class DatasetRecorder:
    def __init__(self, base_dir, config):
        self.base_dir = Path(base_dir).resolve()
        self.config = config
        self.proc = None
        self.current_path = None

    def start(self, world_name, episode_number):
        if self.proc is not None:
            raise RuntimeError("Ya hay un rosbag grabándose")
        self.base_dir.mkdir(parents=True, exist_ok=True)
        folder = self.base_dir / f"{world_name}_ep_{episode_number:02d}"
        if folder.exists():
            raise FileExistsError(f"Rosbag ya existente: {folder}")
        topics = self.config.get("topics", ["/scan", "/odom", "/cmd_vel", "/tf", "/tf_static", "/clock"])
        if not topics:
            raise ValueError("Configura al menos un topic para rosbag")
        cmd = ["ros2", "bag", "record", "-o", str(folder), *topics]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        self.current_path = folder
        time.sleep(float(self.config.get("bag_startup_seconds", 2)))
        if self.proc.poll() is not None:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            self.proc = None
            self.current_path = None
            raise RuntimeError(f"ros2 bag record terminó antes de tiempo: {err}")
        return folder

    def stop(self, keep=True):
        if self.proc is None:
            return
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
        if not keep and path and path.exists():
            shutil.rmtree(path)
