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


class Nav2Runner:
    """Cliente de /navigate_to_pose. Importa ROS solo en el Docker del aula."""

    def __init__(self, action_name="/navigate_to_pose", frame_id="map"):
        import rclpy
        from rclpy.action import ActionClient
        from nav2_msgs.action import NavigateToPose
        from rclpy.node import Node
        from rclpy.parameter import Parameter

        self.rclpy = rclpy
        self.NavigateToPose = NavigateToPose
        self.frame_id = frame_id
        self.node = Node("p2_nav2_episode_runner")
        self.node.set_parameters([Parameter(
            "use_sim_time", Parameter.Type.BOOL, True
        )])
        self.client = ActionClient(self.node, NavigateToPose, action_name)

    def wait_ready(self, timeout=90.0):
        if not self.client.wait_for_server(timeout_sec=timeout):
            raise TimeoutError("Nav2 no ofrece /navigate_to_pose; comprueba el launch")

    def navigate(self, goal_xy, start_xy, timeout=120.0):
        """Retorna estado y duración. start_xy se usa solo para orientar el destino."""
        from action_msgs.msg import GoalStatus

        x, y = map(float, goal_xy)
        sx, sy = map(float, start_xy[:2])
        yaw = math.atan2(y - sy, x - sx)
        goal = self.NavigateToPose.Goal()
        pose = goal.pose
        pose.header.frame_id = self.frame_id
        pose.header.stamp = self.node.get_clock().now().to_msg()
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.orientation.z = math.sin(yaw / 2)
        pose.pose.orientation.w = math.cos(yaw / 2)

        start = time.monotonic()
        future = self.client.send_goal_async(goal)
        self.rclpy.spin_until_future_complete(self.node, future, timeout_sec=20.0)
        if not future.done():
            return {"status": "send_timeout", "seconds": time.monotonic() - start}
        handle = future.result()
        if handle is None or not handle.accepted:
            return {"status": "rejected", "seconds": time.monotonic() - start}

        result_future = handle.get_result_async()
        remaining = max(0.0, timeout - (time.monotonic() - start))
        self.rclpy.spin_until_future_complete(self.node, result_future, timeout_sec=remaining)
        if not result_future.done():
            cancel_future = handle.cancel_goal_async()
            self.rclpy.spin_until_future_complete(self.node, cancel_future, timeout_sec=5.0)
            return {"status": "timeout", "seconds": time.monotonic() - start}

        result = result_future.result()
        success = result is not None and result.status == GoalStatus.STATUS_SUCCEEDED
        return {"status": "succeeded" if success else "failed",
                "goal_status": result.status if result else None,
                "seconds": time.monotonic() - start}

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
