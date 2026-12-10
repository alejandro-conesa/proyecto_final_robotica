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
9. [Resultados actuales](#resultados-actuales)
10. [Estructura del repositorio](#estructura-del-repositorio)

## Visión general

```
gen_maps.py          main.py (ROS 2 + Gazebo + Nav2)     merge_runs.py      data_prep.py        train.py
40 mapas/mundos ──▶  rosbags de 800 episodios       ──▶  juntar carpetas ──▶ data/*.npz    ──▶  weights/*.ckpt
dataset_maps/        runs/<ejecución>/                   runs/<split>/      (10 Hz)             logs/  ──▶ graficas.py ──▶ resources/
                                                                                                         exportar_modelo.py ──▶ modelos/
```

| Paso | Qué hace | Dónde se ejecuta | Script |
|---|---|---|---|
| 1 | Genera 40 mapas aleatorios con 20 pares inicio/destino cada uno | Cualquier Python con NumPy y SciPy | `src/ri/utils/gen_maps.py` |
| 2 | Lanza Gazebo + TurtleBot4 + AMCL + Nav2 y graba un rosbag por episodio | Docker con ROS 2 Jazzy | `src/ri/automatizacion/main.py` |
| 3 | Junta ejecuciones repartidas entre ordenadores | `uv` | `src/ri/utils/merge_runs.py` |
| 4 | Convierte los rosbags en muestras de entrenamiento | `uv` (no necesita ROS) | `src/ri/utils/data_prep.py` |
| 5 | Entrena la red en CUDA, MPS (Apple) o CPU | `uv` | `src/ri/red/train.py` |
| 6 | Gráficas y tablas LaTeX; exporta los modelos definitivos | `uv` | `src/ri/red/graficas.py`, `exportar_modelo.py` |

Guías detalladas: [README-dataset.md](README-dataset.md) (pasos 2 y 3) y
[src/ri/red/README.md](src/ri/red/README.md) (pasos 3 a 6).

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

Todos los problemas encontrados (plugin de sensores duplicado, `world:=` sin rutas, pose
inicial, tiempo simulado, lidar de `ogre` en WSL, GUI que se cae...) y cómo se resuelven
están en [README-dataset.md](README-dataset.md).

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
- `modelos/`: los modelos definitivos sin el estado del optimizador (2,8 MB en vez de
  8,5 MB). Son los que se suben a git. Para usarlos:

```python
from ri.red.train import RILightningModule
modelo = RILightningModule.load_from_checkpoint("modelos/sin_vel.ckpt", map_location="cpu").eval()
v_max, w_max = modelo.hparams.stats["v_max"], modelo.hparams.stats["w_max"]
u = modelo(scan, goal, vel)          # (B, 2) en [-1, 1]; v = u[:, 0] * v_max, ω = u[:, 1] * w_max
```

## Resultados actuales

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

**Pendiente**: un nodo de ROS que cargue un modelo de `modelos/`, publique `/cmd_vel` en
Gazebo y recorra los episodios de test, para medir tasa de éxito, tiempo y consumo de
recursos frente a Nav2.

## Estructura del repositorio

```
README.md                       este documento
README-dataset.md               detalle del paso 2 (automatización con Nav2)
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
    exportar_modelo.py          paso 6: weights/ -> modelos/
    README.md                   detalle de los pasos 3 a 6
```
