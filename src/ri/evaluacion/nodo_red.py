#!/usr/bin/env python3
"""Nodo de ROS 2 que conduce el TurtleBot4 con la red neuronal en lugar de Nav2.

    python3 src/ri/evaluacion/nodo_red.py --modelo modelos/sin_vel.npz

Se ejecuta con el python3 del Docker de ROS (no necesita PyTorch: usa NumPy). Necesita
AMCL en marcha (localization:=true) para conocer la pose en el mapa, pero no Nav2.

Entradas:
    /goal_pose (geometry_msgs/PoseStamped, marco map)   destino; empieza a conducir
    /red/cancelar (std_msgs/Empty)                      para el robot
    /scan, /odom, /tf (map->odom de AMCL), /amcl_pose   percepción y localización
Salidas:
    /cmd_vel (geometry_msgs/TwistStamped)               órdenes a la base, a 10 Hz
    /red/estado (std_msgs/String)                       "conduciendo", "llegado", "parado"
    /red/inferencia_ms (std_msgs/Float32)               tiempo de cálculo de cada orden

Las entradas se construyen igual que en el entrenamiento (ri/utils/data_prep.py): los 3
últimos scans muestreados a 10 Hz, el destino en el marco del robot con la pose
map->odom ∘ /odom, y la velocidad medida en /odom. Se considera que ha llegado cuando está
a menos de --tolerancia metros del destino (0,25 m, igual que el goal checker de Nav2).

Ejemplo a mano, con la simulación y la localización lanzadas:
    ros2 topic pub --once /goal_pose geometry_msgs/msg/PoseStamped \
      "{header: {frame_id: map}, pose: {position: {x: 1.0, y: 2.0}, orientation: {w: 1.0}}}"
"""
import argparse
import math
import sys
import time
from collections import deque
from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Empty, Float32, String
from tf2_msgs.msg import TFMessage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from politica_red import PoliticaRed  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]


def yaw_de(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def componer(a, b):
    """a ∘ b para poses 2D (x, y, yaw)."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2])


def inversa(p):
    c, s = math.cos(p[2]), math.sin(p[2])
    return (-(c * p[0] + s * p[1]), -(-s * p[0] + c * p[1]), -p[2])


class NodoRed(Node):
    def __init__(self, modelo, tolerancia=0.25, periodo=0.1):
        super().__init__("ri_nodo_red",
                         parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        self.politica = PoliticaRed(modelo)
        self.tolerancia = tolerancia
        self.scan = None
        self.odom = None            # (x, y, yaw) en el marco odom
        self.vel = (0.0, 0.0)
        self.map_odom = None        # transformada map->odom de AMCL
        self.tf_visto = False       # si AMCL publica map->odom en /tf, se ignora /amcl_pose
        self.goal = None            # (x, y, yaw) en map
        self.scans = deque(maxlen=self.politica.n_stack)

        self.create_subscription(LaserScan, "/scan", self._on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self._on_odom, qos_profile_sensor_data)
        self.create_subscription(TFMessage, "/tf", self._on_tf, 100)
        amcl_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                              reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self._on_amcl, amcl_qos)
        self.create_subscription(PoseStamped, "/goal_pose", self._on_goal, 10)
        self.create_subscription(Empty, "/red/cancelar", self._on_cancel, 10)
        self.pub_cmd = self.create_publisher(TwistStamped, "/cmd_vel", 10)
        self.pub_estado = self.create_publisher(String, "/red/estado", 10)
        self.pub_inf = self.create_publisher(Float32, "/red/inferencia_ms", 10)
        self.tiempos = []
        # El temporizador va con el reloj simulado: 10 Hz como en el entrenamiento.
        self.create_timer(periodo, self._paso)
        self.get_logger().info(
            f"Red cargada: {modelo} (use_vel={self.politica.use_vel}, "
            f"v_max={self.politica.escala[0]:.2f} m/s, w_max={self.politica.escala[1]:.2f} rad/s)")

    # ----------------------------------------------------------- callbacks
    def _on_scan(self, msg):
        self.scan = msg.ranges

    def _on_odom(self, msg):
        p = msg.pose.pose
        self.odom = (p.position.x, p.position.y, yaw_de(p.orientation))
        self.vel = (msg.twist.twist.linear.x, msg.twist.twist.angular.z)

    def _on_tf(self, msg):
        for tf in msg.transforms:
            if tf.header.frame_id == "map" and tf.child_frame_id == "odom":
                t = tf.transform
                self.map_odom = (t.translation.x, t.translation.y, yaw_de(t.rotation))
                self.tf_visto = True

    def _on_amcl(self, msg):
        # Respaldo por si AMCL no publica map->odom en /tf: map->odom = pose_map ∘ odom⁻¹.
        if self.odom is not None and not self.tf_visto:
            p = msg.pose.pose
            self.map_odom = componer((p.position.x, p.position.y, yaw_de(p.orientation)),
                                     inversa(self.odom))

    def _on_goal(self, msg):
        p = msg.pose
        self.goal = (p.position.x, p.position.y, yaw_de(p.orientation))
        self.scans.clear()
        self.tiempos = []
        self._estado("conduciendo")
        self.get_logger().info(f"Destino: ({self.goal[0]:.2f}, {self.goal[1]:.2f})")

    def _on_cancel(self, _msg):
        if self.goal is not None:
            self._terminar("parado")

    # ------------------------------------------------------------- control
    def pose(self):
        if self.odom is None or self.map_odom is None:
            return None
        return componer(self.map_odom, self.odom)

    def _paso(self):
        if self.goal is None:
            return
        pose = self.pose()
        if pose is None or self.scan is None:
            return
        if math.hypot(self.goal[0] - pose[0], self.goal[1] - pose[1]) < self.tolerancia:
            self._terminar("llegado")
            return
        self.scans.appendleft(self.scan)
        # Al principio del episodio se repite el primer scan, como en el entrenamiento.
        pila = list(self.scans) + [self.scans[-1]] * (self.politica.n_stack - len(self.scans))
        t0 = time.perf_counter()
        v, w = self.politica.comando(pila, pose, self.goal[:2], self.goal[2], *self.vel)
        ms = (time.perf_counter() - t0) * 1000
        self.tiempos.append(ms)
        self._publicar(v, w)
        self.pub_inf.publish(Float32(data=ms))

    def _publicar(self, v, w):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.twist.linear.x = v
        msg.twist.angular.z = w
        self.pub_cmd.publish(msg)

    def _terminar(self, estado):
        self.goal = None
        for _ in range(3):
            self._publicar(0.0, 0.0)
        self._estado(estado)
        if self.tiempos:
            self.get_logger().info(f"{estado}: {len(self.tiempos)} órdenes, inferencia media "
                                   f"{sum(self.tiempos) / len(self.tiempos):.2f} ms")

    def _estado(self, texto):
        self.pub_estado.publish(String(data=texto))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default=str(ROOT / "modelos" / "sin_vel.npz"),
                    help="Pesos exportados con ri.red.exportar_modelo (.npz)")
    ap.add_argument("--tolerancia", type=float, default=0.25, help="Distancia de llegada (m)")
    args, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    nodo = NodoRed(args.modelo, args.tolerancia)
    try:
        rclpy.spin(nodo)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            nodo._publicar(0.0, 0.0)
            nodo.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
