# Automatización de episodios con Nav2 (grabación del dataset)

Genera el dataset de imitación: para cada mundo elegido, arranca Gazebo Harmonic +
TurtleBot4 + AMCL + Nav2, y en cada episodio coloca el robot en el inicio, graba un
rosbag2 y manda el destino a `/navigate_to_pose`.

## Ejecución (dentro del Docker del laboratorio)

```bash
docker start robotica_inteligente_grado
docker exec -it --user developer robotica_inteligente_grado bash

# Dentro del contenedor (el .bashrc ya hace source de ROS)
export ROS_DOMAIN_ID=XX            # número de PC del laboratorio
cd ~/ros2_ws/proyecto_final_robotica   # donde esté clonado el repo (con dataset_maps/)

python3 src/ri/automatizacion/main.py --dry-run                 # plan: map_003 y map_018
python3 src/ri/automatizacion/main.py --worlds 1 --episodes 2   # prueba corta
python3 src/ri/automatizacion/main.py                           # completo: 2 mundos x 20
```

- Usa el `python3` del sistema (el que ve `rclpy`), no `uv`.
- No hace falta lanzar nada a mano: el script lanza y cierra la simulación de cada mundo.
  Si queda algo abierto de antes (Gazebo, Nav2...), lo mata al empezar.
- Gazebo abre su ventana (hace falta X11, como en `commands.txt`). RViz no se abre;
  si queréis verlo: `ros2 launch turtlebot4_viz view_navigation.launch.py use_sim_time:=true`.
- `--run-name NOMBRE` fija el nombre de la carpeta de salida.

## Repartir el dataset entre ordenadores

`--split` elige el split y `--worlds all` recorre todos sus mapas en orden:

```bash
python3 src/ri/automatizacion/main.py --split train --worlds all --run-name train   # 28 mapas, 560 episodios
python3 src/ri/automatizacion/main.py --split val   --worlds all --run-name val     # 6 mapas, 120 episodios
python3 src/ri/automatizacion/main.py --split test  --worlds all --run-name test    # 6 mapas, 120 episodios
```

Cada ordenador deja su resultado en `runs/<run-name>/`; al final se juntan las
carpetas. Cada `episode.json` indica su `split` y su mapa.

Otras opciones:

- `--maps map_007,map_008`: mapas concretos (de cualquier split), en ese orden.
- `--max-minutes N`: pasados N minutos no empieza episodios nuevos y cierra todo limpio.
  El episodio en curso se termina, así que dejad margen (hasta ~5 min).
- `--no-gui`: Gazebo sin ventana. Recomendado para tandas largas en Windows: allí la
  ventana se cae a veces (segfault de la GUI con D3D12) y además va ~40 % más rápido.
- Si Gazebo o AMCL dejan de responder a mitad de un mapa, el mundo se relanza solo
  (hasta `world_restarts_max` veces por mapa) y se repite el episodio afectado.
- `--resume --run-name X`: continúa la ejecución X con su propia configuración. Salta los
  episodios ya terminados (`succeeded`, `failed`, `timeout`, `rejected`) y repite los que
  fallaron por la automatización (`error`, `world_error`) o quedaron cortados.

### Plan para el laboratorio (2 h, 4 PCs)

Llevad el repo con `dataset_maps/` en un USB. En cada PC, dentro del contenedor:

```bash
export ROS_DOMAIN_ID=<nº de PC>
python3 src/ri/automatizacion/main.py --maps map_005 --episodes 1 --run-name prueba   # ~5 min: ver que va
```

| PC | Comando |
|---|---|
| 1 | `--maps map_007,map_008,map_012 --max-minutes 90 --run-name val_a` |
| 2 | `--maps map_013,map_016,map_039 --max-minutes 90 --run-name val_b` |
| 3 | `--maps map_005,map_014,map_015 --max-minutes 90 --run-name test_a` |
| 4 | `--maps map_029,map_031,map_033 --max-minutes 90 --run-name test_b` |

(cada fila es `python3 src/ri/automatizacion/main.py ` + las opciones). Al terminar, copiad
`runs/` al USB. Lo que quede pendiente se acaba en casa con
`--resume --run-name val_a` (etc.) copiando antes esa carpeta a `runs/`.

## En Windows con gráfica NVIDIA (Docker Desktop + WSL2)

Para generar datos desde casa con la GPU (≈3× más rápido que sin ella):

```powershell
powershell -ExecutionPolicy Bypass -File .\crear_contenedor_windows.ps1
docker exec -it --user developer robotica_windows_gpu bash
```

Dentro: `export ROS_DOMAIN_ID=42`, `cd ~/proyecto` y los mismos comandos de arriba. La
ventana de Gazebo sale como una ventana normal de Windows (WSLg). Las próximas veces:
`docker start robotica_windows_gpu` y el `docker exec`.

Detalle: con la GPU de WSL (Mesa D3D12) el lidar del motor `ogre` devuelve siempre
0,164 m y el robot no se mueve. El script lo detecta (`/dev/dxg`) y usa `ogre2` para los
sensores del robot mediante una copia de `irobot_create_description` en
`~/.cache/ri_render_overlay` (sin sudo). En Linux nativo se mantiene `ogre`. Se puede
forzar con `sensors_render_engine` en `automation_config.json`.

Probado con una GTX 1660: 25 s simulados en ~73 s reales (~0,35× tiempo real), frente a
~207 s sin GPU.

## Salida: `runs/<fecha_hora>/`

| Ruta | Contenido |
|---|---|
| `episodes.csv` | Una fila por intento: `status` (`succeeded`, `failed`, `timeout`, `rejected`, `error`, `world_error`), segundos reales y simulados, distancia final al destino |
| `bags/<mapa>_ep_NN/` | rosbag2 del episodio + `episode.json` (inicio, destino, orientación del destino, resultado, pose final de AMCL) |
| `logs/` | Log del launch de cada mundo y de cada `ros2 bag record` |
| `config.json` | Configuración usada en esa ejecución |

Por defecto solo se guardan los bags de episodios con éxito (`keep_failed_bags`).

Topics grabados: `/scan`, `/odom`, `/cmd_vel` (lo que llega a la base, tras el
suavizado y el collision monitor), `/cmd_vel_nav` (salida directa del controlador),
`/tf`, `/tf_static`, `/clock`, `/amcl_pose`, `/plan`.

`/odom` no se reinicia al teletransportar el robot: para entrenar usad `/amcl_pose`
o el TF `map→base_link`, y el destino de `episode.json` (está en el marco `map`).

## Cómo funciona por dentro (y por qué)

Verificado ejecutándolo con la imagen `robotica_inteligente_grado`:

1. **Un solo launch por mundo**: `turtlebot4_gz.launch.py` admite
   `localization:=true nav2:=true map:=... x:= y:= yaw:=`. El robot aparece ya en el
   inicio del primer episodio (en 11 mundos hay un obstáculo en el (0,0)).
2. **`world:=` no acepta rutas**: se usa como `<world>.sdf` y como nombre del mundo
   en los topics del bridge. Se copia el `.sdf` a `runs/.../gz_world/<mapa>/default.sdf`
   y se lanza con `world:=default` desde esa carpeta.
3. **Plugin `Sensors` duplicado**: la URDF de la Create3 ya lo trae (motor `ogre`) y
   nuestros `.sdf` añaden otro (`ogre2`); juntos, Gazebo se cae (segfault). La copia
   temporal lo quita. Los `.sdf` del dataset no se modifican.
4. **Base de carga**: el launch crea `standard_dock` junto al robot; se borra con
   `/world/default/remove` porque sería un obstáculo que no está en el mapa.
5. **Pose inicial antes que Nav2**: sin `/initialpose`, AMCL no publica `map→odom` y
   Nav2 se queda en "Activating planner_server" para siempre. Se publica desde el
   propio nodo hasta que `/amcl_pose` la confirma, y luego se espera a que
   `/lifecycle_manager_navigation/is_active` diga que sí.
6. **Entre episodios**: teletransporte (`/world/default/set_pose`), pose inicial en
   AMCL, limpieza de los dos costmaps y espera, todo antes de empezar a grabar.
7. **Tiempo simulado**: las esperas y `episode_timeout_seconds` cuentan tiempo
   simulado. En un PC sin GPU la simulación puede ir a ~0,1× tiempo real; así el
   resultado no depende de la máquina. `episode_wall_timeout_seconds` es el tope real.

## Problemas conocidos

- Si Gazebo no arranca, mirad `runs/.../logs/<mapa>_launch.log`.
- Sin pantalla (por ejemplo, por SSH) la GUI de Gazebo se cae y con ella la simulación.
  Se puede usar una pantalla virtual: `Xvfb :99 &` y `export DISPLAY=:99`.
