# Proyecto final de Robótica Inteligente

Por Irene Alavés, Alejandro Conesa, Claudia Fernández e Irene Robles.

Nuestro trabajo final es un estudio sobre los cambios en velocidad, consumo de recursos y
precisión al sustituir por completo la planificación y guía de Nav2 en un TurtleBot4 por
una red neuronal entrenada por **aprendizaje por imitación**: Nav2 hace de experto, se
graban sus trayectorias y la red aprende a dar las mismas órdenes de velocidad a partir de
lo que el robot percibe en cada instante.

Las trayectorias se graban en entornos pequeños con obstáculos que el robot puede rodear.
La red no tiene memoria, así que no se usan laberintos.

## Índice

1. [Visión general](#visión-general)
2. [Requisitos](#requisitos)
3. [Paso 1 · Generar mapas y mundos](#paso-1--generar-mapas-y-mundos)
4. [Paso 2 · Grabar episodios con Nav2](#paso-2--grabar-episodios-con-nav2)
5. [Paso 3 · Juntar ejecuciones](#paso-3--juntar-ejecuciones)
6. [Paso 4 · Preparar el dataset](#paso-4--preparar-el-dataset)
7. [Paso 5 · Entrenar la red (con y sin velocidad)](#paso-5--entrenar-la-red-con-y-sin-velocidad)
8. [Paso 6 · Gráficas, tablas y modelos definitivos](#paso-6--gráficas-tablas-y-modelos-definitivos)
9. [Paso 7 · Probar la red en Gazebo y compararla con Nav2](#paso-7--probar-la-red-en-gazebo-y-compararla-con-nav2)
10. [Resultados](#resultados)
11. [Estructura del repositorio](#estructura-del-repositorio)

## Visión general

```
gen_maps.py          main.py (ROS 2 + Gazebo + Nav2)     merge_runs.py      data_prep.py        train.py
40 mapas/mundos ──▶  rosbags de 800 episodios       ──▶  juntar carpetas ──▶ data/*.npz    ──▶  weights/*.ckpt
dataset_maps/        runs/<ejecución>/                   runs/<split>/      (10 Hz)             logs/  ──▶ graficas.py ──▶ resources/
                                                                                                         exportar_modelo.py ──▶ modelos/
                                                                                                                                    │
                     nodo_red.py + evaluar.py (Gazebo: Nav2 vs red en los mapas de test) ◀───────────────────────────────────────────┘
                     runs/eval_test/  ──▶ analizar.py ──▶ resources/
```

| Paso | Qué hace | Dónde se ejecuta | Script |
|---|---|---|---|
| 1 | Genera 40 mapas aleatorios con 20 pares inicio/destino cada uno | Cualquier Python con NumPy y SciPy | `src/ri/utils/gen_maps.py` |
| 2 | Lanza Gazebo + TurtleBot4 + AMCL + Nav2 y graba un rosbag por episodio | Docker con ROS 2 Jazzy | `src/ri/automatizacion/main.py` |
| 3 | Junta ejecuciones repartidas entre ordenadores | `uv` | `src/ri/utils/merge_runs.py` |
| 4 | Convierte los rosbags en muestras de entrenamiento | `uv` (no necesita ROS) | `src/ri/utils/data_prep.py` |
| 5 | Entrena la red en CUDA, MPS (Apple) o CPU | `uv` | `src/ri/red/train.py` |
| 6 | Gráficas y tablas LaTeX; exporta los modelos definitivos | `uv` | `src/ri/red/graficas.py`, `exportar_modelo.py` |
| 7 | Conduce el robot con la red en Gazebo y la compara con Nav2 | Docker con ROS 2 Jazzy (sin PyTorch) | `src/ri/evaluacion/nodo_red.py`, `evaluar.py` |
| 7 | Gráficas y tablas LaTeX de la comparación | `uv` | `src/ri/evaluacion/analizar.py` |

## Requisitos

Hay **dos entornos**, porque ROS y la red usan Pythons distintos:

| Para | Entorno | Python |
|---|---|---|
| Paso 2 (simulación) | Docker con ROS 2 Jazzy, Gazebo Harmonic y TurtleBot4 (`Dockerfile`, `commands.txt`) | `python3` del sistema del contenedor, el que ve `rclpy` |
| Pasos 1, 3–6 | [uv](https://docs.astral.sh/uv/) en Windows, Linux o macOS | 3.13 (`pyproject.toml`) |

Instalar el entorno de la red (una vez, desde la raíz del repo):

```bash
uv sync
uv run python -c "import torch; print(torch.cuda.is_available(), torch.backends.mps.is_available())"
```

`pyproject.toml` ya elige el PyTorch adecuado: en Windows el de CUDA (índice de PyTorch,
`cu132`), en Linux el de PyPI (trae CUDA) y en macOS el de PyPI (trae MPS). La primera vez
descarga unos 3 GB en Windows y Linux.

**Datos que no están en git** (se comparten aparte): `dataset_maps/` (mapas), `runs/`
(rosbags, ~10 GB) y `data/` (dataset procesado, ~210 MB). Sí están en git `modelos/`
y `resources/`.

## Paso 1 · Generar mapas y mundos

```bash
uv run python src/ri/utils/gen_maps.py --n-maps 40 --episodes 20 --sim gz --out dataset_maps
```

Regenera exactamente el dataset actual (semilla por defecto, `--seed 0`; comprobado). Crea:

- `dataset_maps/worlds/map_XXX.sdf`: mundo de Gazebo Harmonic. Arena de 10 × 10 m con
  paredes en ±4,9 m y 8–15 obstáculos (cajas y cilindros de 0,5 m de alto).
- `dataset_maps/maps/map_XXX.pgm/.yaml`: mapa de ocupación para Nav2 (0,005 m/píxel,
  origen en (−5, −5), así que mapa y mundo coinciden sin transformaciones).
- `dataset_maps/manifest.json`: lista de los 40 mapas con su `split`, obstáculos y
  episodios `{"start": [x, y, yaw], "goal": [x, y]}`.

Reparto **por mapa** (no por episodio), para evaluar en entornos que la red no ha visto:

| Split | Mapas | Episodios |
|---|---|---|
| train | 28 | 560 |
| val | 6 (`map_007`, `008`, `012`, `013`, `016`, `039`) | 120 |
| test | 6 (`map_005`, `014`, `015`, `029`, `031`, `033`) | 120 |

Garantías del generador: obstáculos separados al menos 0,8 m entre sí y de las paredes;
inicios y destinos a más de 0,45 m de cualquier obstáculo y a 2–8 m entre sí; todos los
destinos alcanzables.

No cambiéis el formato del manifiesto ni los mapas: son la base de todo el dataset.

## Paso 2 · Grabar episodios con Nav2

Dentro del contenedor de ROS (en el laboratorio: `docker exec -it --user developer
robotica_inteligente_grado bash`; en Windows con GPU, ver más abajo):

```bash
export ROS_DOMAIN_ID=<nº de PC>
python3 src/ri/automatizacion/main.py --dry-run                                  # solo planifica
python3 src/ri/automatizacion/main.py --maps map_005 --episodes 1 --run-name prueba
python3 src/ri/automatizacion/main.py --split train --worlds all --run-name train --no-gui
python3 src/ri/automatizacion/main.py --split val   --worlds all --run-name val   --no-gui
python3 src/ri/automatizacion/main.py --split test  --worlds all --run-name test  --no-gui
```

Por cada mapa, el script lanza un único `turtlebot4_gz.launch.py` (Gazebo + robot + AMCL
+ Nav2) con el robot ya en el primer inicio. Por cada episodio:

1. Teletransporta el robot al inicio (`/world/default/set_pose`).
2. Publica la pose inicial en AMCL hasta que `/amcl_pose` la confirma y limpia los costmaps.
3. Empieza a grabar con `ros2 bag record`.
4. Envía el destino a `/navigate_to_pose` (orientado según la dirección inicio→destino)
   y espera el resultado (tope de 120 s simulados).
5. Para la grabación y guarda `episode.json` con inicio, destino, resultado y pose final.

Topics grabados: `/scan`, `/odom`, `/cmd_vel`, `/cmd_vel_nav`, `/tf`, `/tf_static`,
`/clock`, `/amcl_pose`, `/plan`. Toda la configuración está en `automation_config.json`.

Opciones útiles: `--maps a,b` (mapas concretos), `--max-minutes N` (parar a tiempo),
`--resume --run-name X` (continuar una ejecución cortada; repite solo los `error`) y
`--no-gui` (Gazebo sin ventana, más rápido y estable en tandas largas).

Salida en `runs/<run-name>/`: `episodes.csv` (una fila por intento), `bags/<mapa>_ep_NN/`
(rosbag MCAP + `episode.json`, ~12 MB por episodio), `logs/` y `config.json`.

**Windows con GPU NVIDIA** (Docker Desktop + WSL2):

```powershell
powershell -ExecutionPolicy Bypass -File .\crear_contenedor_windows.ps1
docker exec -it --user developer robotica_windows_gpu bash
```

Dentro: `cd ~/proyecto` y los mismos comandos. Con una GTX 1660 y `--no-gui` la
simulación va a ~0,5× tiempo real: 120 episodios tardan unas 2 h 20 min.

Problemas encontrados al automatizarlo y cómo se resuelven (lo hace el script solo):

- `world:=` no admite rutas: el `.sdf` se copia como `default.sdf` y se lanza desde esa carpeta.
- Nuestros `.sdf` y la URDF de la Create3 añaden el plugin `Sensors` dos veces y Gazebo se
  cae: la copia temporal lo quita (los `.sdf` del dataset no se tocan).
- El launch crea una base de carga junto al robot; se borra porque no está en el mapa.
- Sin pose inicial, AMCL no publica `map→odom` y Nav2 no se activa: se publica
  `/initialpose` hasta que `/amcl_pose` la confirma.
- Las esperas y el tope de cada episodio cuentan tiempo simulado: sin GPU la simulación
  puede ir a ~0,1× tiempo real.
- Con `--network host`, Gazebo ve los Gazebo de otros PCs del aula: se fija `GZ_PARTITION`.
- En Windows (WSL, Mesa D3D12) el lidar del motor `ogre` mide siempre 0,164 m: se usa
  `ogre2` mediante una copia de `irobot_create_description` en `~/.cache` (sin sudo).
- La ventana de Gazebo se cae tras horas con D3D12: el script relanza el mundo si deja de
  responder y repite el episodio; con `--no-gui` no hay ventana.

## Paso 3 · Juntar ejecuciones

Si un split se grabó en varios ordenadores o en varias tandas:

```bash
uv run python src/ri/utils/merge_runs.py runs/test_a runs/test_b --out runs/test
```

Copia los bags (los originales no se tocan), deja un `episodes.csv` con una fila por
episodio (el último resultado definitivo) y avisa de bags vacíos o incompletos, por
ejemplo de una copia desde el laboratorio que se cortó.

## Paso 4 · Preparar el dataset

```bash
uv run python -m ri.utils.data_prep --runs runs --out data
```

Lee los `.mcap` directamente (paquete `rosbags`, sin ROS), toma solo los episodios
`succeeded`, agrupa por el `split` de cada `episode.json` y escribe `data/train.npz`,
`data/val.npz`, `data/test.npz` y `data/stats.json`. Los episodios repetidos (por ejemplo,
en `runs/test` y en `runs/test_a`) se cuentan una vez.

Cada episodio se muestrea a **10 Hz** (el ritmo del controlador de Nav2). Cada muestra:

| | Forma | Contenido |
|---|---|---|
| `scan` | (3, 640) | 3 últimos scans del lidar (t, t−0,1 s, t−0,2 s) / `range_max` (12 m); `inf` → 1 |
| `goal` | (3,) | destino en el marco del robot: dx/10, dy/10 y error de orientación final/π |
| `vel` | (2,) | velocidad actual (v, ω) medida en `/odom`, / (v_max, ω_max) |
| **etiqueta** | (2,) | última orden `/cmd_vel` enviada a la base, / (v_max, ω_max), en [−1, 1] |

- La pose del robot en el mapa es `map→odom` (AMCL, en `/tf`) compuesta con `/odom`.
  `/odom` sola no sirve: no se reinicia al teletransportar el robot entre episodios. Si
  AMCL no publicó `map→odom` durante el bag, se reconstruye con `/amcl_pose`.
- `v_max` y `ω_max` se calculan solo con train (0,26 m/s y 1,0 rad/s) y se guardan en
  `stats.json` para desnormalizar la salida de la red en el robot.

## Paso 5 · Entrenar la red (con y sin velocidad)

### La red

`src/ri/red/red_neuronal.py`, 709 000 parámetros:

```
scan (3×640) ─▶ Conv1d 32 ─▶ Conv1d 64 ─▶ Conv1d 64 ─▶ Linear 128 ─┐
goal (3)     ─▶ Linear 32 ──────────────────────────────────────────┼─▶ Linear 128 ─▶ Linear 64 ─▶ Linear 2 ─▶ tanh ─▶ (v, ω)
vel  (2)     ─▶ Linear 16 ─────────── (solo con use_vel) ──────────┘
```

Las convoluciones son circulares, porque el scan da la vuelta completa (360°). La salida
`tanh` queda en [−1, 1]; multiplicando por `v_max` y `ω_max` se obtiene la orden real.

### Entrenar

```bash
uv run python -m ri.red.train --name base                      # con velocidad actual
uv run python -m ri.red.train --name sin_vel --use_vel False   # sin velocidad actual
```

- **Dispositivo automático** (`--accelerator auto`): CUDA si hay GPU NVIDIA (Windows o
  Linux), si no MPS (Mac con Apple Silicon), si no CPU. Lo indica al empezar. Se puede
  forzar con `--accelerator cuda|mps|cpu`.
- Pérdida MSE con Adam (`--lr 1e-3`, `--bs 256`), y el `lr` se reduce a la mitad si la
  validación se estanca. Para cuando `val_loss` lleva 8 épocas sin mejorar
  (`--patience`, máximo `--epochs 50`).
- Guarda el mejor modelo según `val_loss` en `weights/<name>.ckpt` y las métricas por época
  en `logs/<name>/version_N/metrics.csv`. Al terminar evalúa en test.
- Tiempo: ~10 s por época con una GTX 1660 (~3 min en total); en CPU, ~1–2 min por época.

### ¿Con o sin velocidad?

Con la velocidad actual como entrada (`base`), la red aprende sobre todo a **repetirla**:
a 10 Hz la orden de Nav2 apenas cambia entre una muestra y la siguiente, así que copiar la
velocidad ya da poco error (el *copycat problem* del aprendizaje por imitación). Sin ella
(`sin_vel`), la red tiene que decidir con el scan y el destino. Su error offline es mayor,
pero no tiene ese atajo, que suele fallar cuando la red conduce sola (no arrancar desde
parado, no reaccionar a obstáculos). **Cuál conduce mejor solo se sabe en bucle cerrado,
en Gazebo.**

## Paso 6 · Gráficas, tablas y modelos definitivos

```bash
uv run python -m ri.red.graficas                        # lee todos los modelos de logs/
uv run python -m ri.red.exportar_modelo base sin_vel    # weights/ -> modelos/
```

- `resources/`: `fig_perdida`, `fig_error_val` y `fig_test` (`.pdf` para LaTeX y `.png`)
  y las tablas `tabla_test.tex` y `tabla_validacion.tex` (necesitan `\usepackage{booktabs}`).
  Incluyen dos referencias sin red: "copiar la velocidad actual" y "predecir 0".
- `modelos/`: los modelos definitivos, que se suben a git, en dos formatos:
  - `<nombre>.ckpt`: checkpoint de Lightning sin el estado del optimizador (2,8 MB en vez
    de 8,5 MB).
  - `<nombre>.npz`: los mismos pesos en NumPy para el nodo de ROS, que corre sin PyTorch.
    Al exportar se comprueba que da la misma salida que PyTorch.

  Para usar el `.ckpt` en Python:

```python
from ri.red.train import RILightningModule
modelo = RILightningModule.load_from_checkpoint("modelos/sin_vel.ckpt", map_location="cpu").eval()
v_max, w_max = modelo.hparams.stats["v_max"], modelo.hparams.stats["w_max"]
u = modelo(scan, goal, vel)          # (B, 2) en [-1, 1]; v = u[:, 0] * v_max, ω = u[:, 1] * w_max
```

## Paso 7 · Probar la red en Gazebo y compararla con Nav2

La red sustituye a todo Nav2 (planificador, controlador, suavizador de velocidad y monitor
de colisiones). Solo se mantiene la localización (AMCL + mapa), porque la red recibe el
destino en el sistema del robot y eso exige saber dónde está.

### El nodo de la red

`src/ri/evaluacion/nodo_red.py` se ejecuta con el `python3` del Docker y no necesita
PyTorch: usa los pesos `.npz` de `modelos/` con una implementación en NumPy
(`politica_red.py`) que da la misma salida que PyTorch (error < 10⁻⁶).

- Entradas: `/scan`, `/odom`, `/tf` (`map→odom` de AMCL) y `/goal_pose`.
- Construye la entrada igual que `data_prep.py`: 3 scans apilados, el destino en el
  sistema del robot y, en `base`, la velocidad actual.
- Publica `/cmd_vel` (`TwistStamped`) a 10 Hz en tiempo simulado. Al llegar a 0,25 m del
  destino se para.
- Diagnóstico: `/red/estado` (`conduciendo`, `llegado`, `parado`) y `/red/inferencia_ms`.
  Se cancela con `/red/cancelar` (`std_msgs/Empty`).

Para probarlo a mano, con un mundo lanzado sin Nav2:

```bash
ros2 launch turtlebot4_gz_bringup turtlebot4_gz.launch.py use_sim_time:=true \
    localization:=true nav2:=false map:=/ruta/al/mapa.yaml
python3 src/ri/evaluacion/nodo_red.py --modelo modelos/sin_vel.npz    # ya usa tiempo simulado
ros2 topic pub --once /goal_pose geometry_msgs/msg/PoseStamped \
    "{header: {frame_id: map}, pose: {position: {x: 2.0, y: 1.0}, orientation: {w: 1.0}}}"
```

### La comparación

`src/ri/evaluacion/evaluar.py` (Docker, `python3` del sistema) recorre los mismos
episodios de los 6 mapas de test con los tres controladores. Reutiliza `world_manager.py`
y `nav2_episodes.py` de la automatización. Por cada mapa lanza el mundo dos veces: una con
Nav2, para el experto, y otra sin Nav2, para las dos redes.

```bash
python3 src/ri/evaluacion/evaluar.py --dry-run                              # plan, sin ROS
python3 src/ri/evaluacion/evaluar.py --episodes 10 --run-name eval_test --no-gui
python3 src/ri/evaluacion/evaluar.py --episodes 10 --run-name eval_test --no-gui --resume   # repite los "error"
```

Un observador común mide lo mismo para los tres controladores:

| Métrica | Definición |
|---|---|
| Éxito | llega a 0,25 m del destino (pose de AMCL) sin chocar |
| Choque | alguna lectura del lidar por debajo de 0,20 m (Nav2 nunca baja de 0,31 m en el dataset) |
| Atasco | menos de 0,10 m de avance en 15 s simulados |
| Tiempo | segundos simulados hasta llegar |
| Eficiencia | distancia en línea recta / longitud recorrida (solo si llega) |
| Suavidad | media de \|Δω\|/Δt de las órdenes |
| CPU, RAM | segundos de CPU por segundo simulado y memoria residente de los procesos del controlador: los de Nav2 (`controller_server`, `planner_server`, `bt_navigator`, `velocity_smoother`, `collision_monitor`, etc.) o el nodo de la red. Gazebo y AMCL no se cuentan porque son comunes a los tres. |

Salida en `runs/eval_test/`: `resultados.csv` (una fila por controlador y episodio),
`trayectorias/<controlador>/<mapa>_ep_NN.npz` y `logs/`. Después, con `uv`:

```bash
uv run python -m ri.evaluacion.analizar --run runs/eval_test --out resources
```

El análisis genera en `resources/` las figuras `fig_eval_resultados`, `fig_eval_tiempos`,
`fig_eval_recursos` y `fig_eval_trayectorias`, y las tablas `tabla_eval.tex` y
`tabla_eval_mapas.tex`.

## Resultados

### Dataset y aprendizaje

Dataset grabado (Nav2 como experto, 800 episodios):

| Split | Episodios con éxito | Muestras a 10 Hz |
|---|---|---|
| train | 537 / 560 | 110 770 |
| val | 113 / 120 | 24 198 |
| test | 119 / 120 | 27 267 |

Error en test (MAE en unidades reales):

| Modelo | MSE | MAE v (m/s) | MAE ω (rad/s) |
|---|---|---|---|
| `base` (con velocidad) | 0,0015 | 0,0047 | 0,0152 |
| `sin_vel` (sin velocidad) | 0,0133 | 0,0159 | 0,0350 |
| Referencia: copiar la velocidad actual | 0,0027 | 0,0082 | 0,0099 |
| Referencia: predecir 0 | 0,4452 | 0,2241 | 0,1387 |

Ambos modelos mejoran su mejor validación en la época 10 y después sobreajustan.

### En Gazebo: Nav2 frente a la red

6 mapas de test × 10 episodios × 3 controladores = 180 episodios (4,5 h con la GTX 1660 y
sin ventana de Gazebo). Medianas por episodio:

| | Nav2 (MPPI) | Red `base` | Red `sin_vel` |
|---|---|---|---|
| Éxito | **100 %** | 18 % | 32 % |
| Choques | 0 % | 52 % | 8 % |
| Atascos / tiempo agotado | 0 % | 30 % | 60 % |
| Tiempo hasta el destino (s simulados) | 22,6 | 41,7 | 23,9 |
| Tiempo / Nav2 en el mismo episodio | 1 | 2,43 (11 ep.) | **1,13** (19 ep.) |
| Eficiencia del recorrido | 0,93 | 0,60 | 0,85 |
| Velocidad media (m/s) | 0,25 | 0,16 | 0,23 |
| Distancia mínima a obstáculos (m) | 0,46 | 0,20 | 0,34 |
| CPU (s por s simulado) | 4,09 | **0,47** | **0,47** |
| CPU en tiempo real (% de un núcleo) | 162 % | 23 % | 23 % |
| Memoria (MB) | 914 | **96** | **96** |
| Inferencia por orden (ms) | – | 4,0 | 3,9 |

![Resultado por controlador](resources/fig_eval_resultados.png)
![Tiempo y eficiencia](resources/fig_eval_tiempos.png)
![Recursos](resources/fig_eval_recursos.png)
![Recorridos](resources/fig_eval_trayectorias.png)

Conclusiones:

- **Recursos**: la red gasta ~9 veces menos CPU y ~10 veces menos memoria que Nav2. Cada
  orden cuesta ~4 ms en un solo hilo de CPU y sin GPU, muy por debajo de los 100 ms del
  periodo de control.
- **Precisión y fiabilidad**: Nav2 resuelve todos los episodios y las redes no. La red
  aprende a conducir como el experto, pero sin mapa ni planificador no tiene memoria y no
  puede rodear obstáculos que se interponen en la línea recta al destino: `sin_vel` falla
  sobre todo por atascos frente a un obstáculo y `base` por choques (figura de recorridos).
- **Con o sin velocidad**: en bucle cerrado se invierte lo que decía el error offline.
  `base` tiene menor MAE porque copia la velocidad actual, pero al conducir sola acumula
  errores y choca en la mitad de los episodios. `sin_vel` tiene el doble de éxitos, choca
  6 veces menos y, cuando llega, tarda solo un 13 % más que Nav2 con recorridos casi igual
  de directos. Es el *covariate shift* típico del aprendizaje por imitación.
- **Velocidad**: en los episodios que resuelve, `sin_vel` va casi tan rápida como Nav2
  (0,23 frente a 0,25 m/s) y sus órdenes son más suaves (menor |Δω|).

Detalles a tener en cuenta al interpretar los resultados:

- El éxito se mide con la pose de AMCL.
- El choque es una aproximación por el lidar (< 0,20 m), no un contacto físico.
- Al llegar, la red solo comprueba la posición, no la orientación final.
- La CPU de Nav2 cuenta sus procesos de navegación con `use_composition: False`; la de la
  red, su proceso Python.

## Estructura del repositorio

```
README.md                       este documento
automation_config.json          configuración de la automatización
crear_contenedor_windows.ps1    contenedor de ROS con GPU en Windows
pyproject.toml, uv.lock         entorno de la red (uv)
dataset_maps/                   (no en git) manifest.json, maps/, worlds/
runs/                           (no en git) rosbags por ejecución
data/                           (no en git) dataset procesado *.npz + stats.json
weights/, logs/                 (no en git) checkpoints completos y métricas
modelos/                        modelos definitivos (en git)
resources/                      figuras y tablas LaTeX (en git)
src/ri/utils/
    gen_maps.py                 paso 1: mapas, mundos y manifiesto
    convert_worlds.py           convierte mundos de Gazebo Classic a Harmonic
    merge_runs.py               paso 3: juntar ejecuciones
    data_prep.py                paso 4: rosbags -> npz; RIDataset y RIDataModule
src/ri/automatizacion/          paso 2: main.py, world_manager.py, nav2_episodes.py, dataset_recorder.py
src/ri/red/
    red_neuronal.py             la red
    train.py                    paso 5: entrenamiento (Lightning)
    graficas.py                 paso 6: figuras y tablas
    exportar_modelo.py          paso 6: weights/ -> modelos/ (.ckpt y .npz)
src/ri/evaluacion/
    politica_red.py             la red en NumPy y la construcción de sus entradas
    nodo_red.py                 paso 7: nodo de ROS que conduce con la red
    evaluar.py                  paso 7: Nav2 vs redes en Gazebo, con las mismas métricas
    analizar.py                 paso 7: figuras y tablas de la comparación
```
