"""Lectura del manifiesto y envío de objetivos a Nav2 (ROS 2 Jazzy).
"""
import argparse
import json
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST = ROOT / "dataset_maps" / "manifest.json"


def load_worlds(manifest_path=DEFAULT_MANIFEST, split=None):
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"No existe el manifiesto: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("El manifiesto debe ser una lista de mundos")
    return [w for w in data if split is None or w.get("split") == split]


def get_world(name, manifest_path=DEFAULT_MANIFEST):
    for world in load_worlds(manifest_path):
        if world["name"] == name:
            return world
    raise ValueError(f"Mundo no encontrado: {name}")


def get_episodes(name, manifest_path=DEFAULT_MANIFEST, limit=None):
    episodes = get_world(name, manifest_path)["episodes"]
    if limit is not None and limit < 1:
        raise ValueError("limit debe ser mayor que cero")
    return episodes if limit is None else episodes[:limit]


def goal_yaw(goal_xy, start_xy):
    """Orientación del destino: mirando de inicio a destino."""
    return math.atan2(float(goal_xy[1]) - float(start_xy[1]), float(goal_xy[0]) - float(start_xy[0]))


class Nav2Runner:
    """Cliente de Nav2 (AMCL + /navigate_to_pose). Importa ROS solo dentro del Docker."""

    def __init__(self, action_name="/navigate_to_pose", frame_id="map"):
        import rclpy
        from rclpy.action import ActionClient
        from nav2_msgs.action import NavigateToPose
        from nav2_msgs.srv import ClearEntireCostmap
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from std_srvs.srv import Trigger
        from rclpy.node import Node
        from rclpy.parameter import Parameter
        from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy

        self.rclpy = rclpy
        self.NavigateToPose = NavigateToPose
        self.PoseWithCovarianceStamped = PoseWithCovarianceStamped
        self.ClearEntireCostmap = ClearEntireCostmap
        self.Trigger = Trigger
        self.frame_id = frame_id
        self.node = Node("ri_nav2_episode_runner",
                         parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        self.client = ActionClient(self.node, NavigateToPose, action_name)
        self.initial_pose_pub = self.node.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        # AMCL publica /amcl_pose con durabilidad transient_local.
        amcl_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                              reliability=ReliabilityPolicy.RELIABLE)
        self.amcl_pose = None
        self.amcl_stamp = 0
        self.node.create_subscription(PoseWithCovarianceStamped, "/amcl_pose",
                                      self._on_amcl_pose, amcl_qos)
        self.nav_active_client = self.node.create_client(
            Trigger, "/lifecycle_manager_navigation/is_active")
        self.clear_clients = [
            self.node.create_client(ClearEntireCostmap, name) for name in (
                "/global_costmap/clear_entirely_global_costmap",
                "/local_costmap/clear_entirely_local_costmap")]

    # -------------------------------------------------------------- utilidades
    def _on_amcl_pose(self, msg):
        p = msg.pose.pose
        yaw = 2 * math.atan2(p.orientation.z, p.orientation.w)
        self.amcl_pose = (p.position.x, p.position.y, yaw)
        self.amcl_stamp += 1

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=min(0.1, max(0.0, end - time.monotonic())))

    def sim_now(self):
        return self.node.get_clock().now().nanoseconds / 1e9

    def spin_sim(self, sim_seconds, wall_cap=120.0):
        """Espera sim_seconds de tiempo SIMULADO (la simulación puede ir más lenta
        que el tiempo real), con un tope de tiempo real por seguridad."""
        self.rclpy.spin_once(self.node, timeout_sec=0.1)
        target = self.sim_now() + sim_seconds
        wall_end = time.monotonic() + wall_cap
        while self.sim_now() < target and time.monotonic() < wall_end:
            self.rclpy.spin_once(self.node, timeout_sec=0.1)

    # ------------------------------------------------------------ localización
    def set_initial_pose(self, start_pose, timeout=30.0, tolerance=0.3):
        """Publica /initialpose hasta que AMCL publique una pose cercana.

        Sustituye a ``ros2 topic pub --once``, que podía perderse por discovery.
        """
        x, y, yaw = map(float, start_pose)
        msg = self.PoseWithCovarianceStamped()
        msg.header.frame_id = "map"
        msg.pose.pose.position.x = x
        msg.pose.pose.position.y = y
        msg.pose.pose.orientation.z = math.sin(yaw / 2)
        msg.pose.pose.orientation.w = math.cos(yaw / 2)
        cov = [0.0] * 36
        cov[0], cov[7], cov[35] = 0.05, 0.05, 0.02
        msg.pose.covariance = cov

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            seen = self.amcl_stamp
            msg.header.stamp = self.node.get_clock().now().to_msg()
            self.initial_pose_pub.publish(msg)
            wait_until = time.monotonic() + 2.0
            while time.monotonic() < wait_until and self.amcl_stamp == seen:
                self.rclpy.spin_once(self.node, timeout_sec=0.1)
            if self.amcl_stamp != seen and self.amcl_pose is not None:
                ax, ay, _ = self.amcl_pose
                if math.hypot(ax - x, ay - y) < tolerance:
                    return self.amcl_pose
        raise TimeoutError(f"AMCL no ha aceptado la pose inicial {start_pose} en {timeout:.0f} s")

    # ------------------------------------------------------------------ Nav2
    def wait_ready(self, timeout=90.0):
        """Espera a que Nav2 esté ACTIVE (no solo a que exista el action server)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.nav_active_client.wait_for_service(timeout_sec=1.0):
                future = self.nav_active_client.call_async(self.Trigger.Request())
                self.rclpy.spin_until_future_complete(self.node, future, timeout_sec=5.0)
                if future.done() and future.result() is not None and future.result().success:
                    break
            self.spin_for(1.0)
        else:
            raise TimeoutError("Nav2 no se ha activado; ¿AMCL tiene pose inicial? Revisa el log")
        remaining = max(1.0, deadline - time.monotonic())
        if not self.client.wait_for_server(timeout_sec=remaining):
            raise TimeoutError("Nav2 no ofrece /navigate_to_pose; comprueba el launch")

    def clear_costmaps(self):
        for client in self.clear_clients:
            if client.wait_for_service(timeout_sec=2.0):
                future = client.call_async(self.ClearEntireCostmap.Request())
                self.rclpy.spin_until_future_complete(self.node, future, timeout_sec=5.0)

    def navigate(self, goal_xy, start_xy, timeout=120.0, wall_timeout=None):
        """Retorna estado y duración. start_xy se usa solo para orientar el destino.

        timeout: segundos de tiempo simulado. wall_timeout: tope en tiempo real."""
        from action_msgs.msg import GoalStatus

        x, y = map(float, goal_xy)
        yaw = goal_yaw(goal_xy, start_xy)
        goal = self.NavigateToPose.Goal()
        pose = goal.pose
        pose.header.frame_id = self.frame_id
        pose.header.stamp = self.node.get_clock().now().to_msg()
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.orientation.z = math.sin(yaw / 2)
        pose.pose.orientation.w = math.cos(yaw / 2)

        start = time.monotonic()
        sim_start = self.sim_now()

        def outcome(status, **extra):
            self.spin_sim(0.5, wall_cap=10.0)  # recoge la última /amcl_pose
            final = self.amcl_pose
            data = {"status": status, "seconds": time.monotonic() - start,
                    "sim_seconds": self.sim_now() - sim_start, "goal_yaw": yaw,
                    "final_pose": list(final) if final else None,
                    "final_distance": math.hypot(final[0] - x, final[1] - y) if final else None}
            data.update(extra)
            return data

        future = self.client.send_goal_async(goal)
        self.rclpy.spin_until_future_complete(self.node, future, timeout_sec=20.0)
        if not future.done():
            return outcome("send_timeout")
        handle = future.result()
        if handle is None or not handle.accepted:
            return outcome("rejected")

        # timeout se mide en tiempo SIMULADO; wall_timeout es un tope de tiempo real.
        result_future = handle.get_result_async()
        wall_end = start + (wall_timeout if wall_timeout else timeout * 20)
        while not result_future.done():
            if self.sim_now() - sim_start > timeout or time.monotonic() > wall_end:
                break
            self.rclpy.spin_once(self.node, timeout_sec=0.1)
        if not result_future.done():
            cancel_future = handle.cancel_goal_async()
            self.rclpy.spin_until_future_complete(self.node, cancel_future, timeout_sec=10.0)
            self.spin_sim(1.0, wall_cap=20.0)  # deja que el controlador pare el robot
            return outcome("timeout")

        result = result_future.result()
        success = result is not None and result.status == GoalStatus.STATUS_SUCCEEDED
        error_code = getattr(result.result, "error_code", None) if result else None
        return outcome("succeeded" if success else "failed",
                       goal_status=result.status if result else None,
                       nav2_error_code=error_code)

    def close(self):
        self.client.destroy()
        self.node.destroy_node()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--mundo", default="map_000")
    ap.add_argument("--limite", type=int, default=20)
    ap.add_argument("--listar", action="store_true", help="Prueba sin ROS")
    args = ap.parse_args()
    eps = get_episodes(args.mundo, args.manifest, args.limite)
    print(f"Mundo: {args.mundo}; episodios: {len(eps)}")
    for idx, ep in enumerate(eps, 1):
        print(f"{idx:02d}: start={ep['start']} goal={ep['goal']}")
    if not args.listar:
        print("Para EJECUTAR Nav2, utiliza main.py: coordina reinicio, grabación y navegación.")

if __name__ == "__main__":
    main()
