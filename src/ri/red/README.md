# Red neuronal: preparación de datos y entrenamiento

Funciona en Windows y Linux (GPU NVIDIA con CUDA), en Mac (Apple Silicon con MPS) y en
CPU. Se usa con [uv](https://docs.astral.sh/uv/) desde la raíz del repo; no necesita ROS.

## 1. Instalar

```bash
uv sync
```

`pyproject.toml` ya elige el PyTorch correcto para cada sistema:

| Sistema | PyTorch | Acelerador |
|---|---|---|
| Windows | `torch 2.15.0+cu132` (índice de PyTorch) | CUDA (driver NVIDIA reciente) |
| Linux | `torch 2.15.0` de PyPI (trae CUDA) | CUDA |
| macOS | `torch 2.15.0` de PyPI | MPS (Apple Silicon) |

Comprobación rápida:

```bash
uv run python -c "import torch; print(torch.cuda.is_available(), torch.backends.mps.is_available())"
```

## 2. Juntar ejecuciones repartidas (si hace falta)

```bash
uv run python src/ri/utils/merge_runs.py runs/test_a runs/test_b --out runs/test
```

Copia los bags (los originales no se tocan), deja un `episodes.csv` con una fila por
episodio y avisa de bags vacíos o incompletos.

## 3. Extraer el dataset (una vez)

```bash
uv run python -m ri.utils.data_prep --runs runs --out data
```

Lee todos los `runs/*/bags/*` con éxito (los duplicados de carpetas juntadas se cuentan
una vez), agrupa por el `split` de cada `episode.json` y escribe `data/train.npz`,
`data/val.npz`, `data/test.npz` y `data/stats.json`.

Cada muestra (10 Hz):

| Entrada | Forma | Contenido |
|---|---|---|
| `scan` | (3, 640) | 3 últimos scans (t, t−0,1 s, t−0,2 s) / `range_max`; `inf` → 1 |
| `goal` | (3,) | destino en el marco del robot: dx/10, dy/10, error de orientación/π |
| `vel` | (2,) | velocidad actual (v, ω) de `/odom` / (v_max, ω_max) |
| **etiqueta** | (2,) | último `/cmd_vel` a la base / (v_max, ω_max), en [−1, 1] |

La pose del robot es `map→odom` (AMCL) ∘ `/odom`, porque `/odom` no se reinicia al
teletransportar el robot entre episodios.

## 4. Entrenar

```bash
uv run python -m ri.red.train --name base
uv run python -m ri.red.train --name base --epochs 100 --bs 512 --lr 3e-4
uv run python -m ri.red.train --accelerator cpu      # forzar dispositivo
```

- `--accelerator auto` (por defecto) usa CUDA, si no MPS, si no CPU, y lo dice al empezar.
- Pérdida MSE; también registra `mae_v` (m/s) y `mae_w` (rad/s) en unidades reales.
- El mejor modelo por `val_loss` se guarda en `weights/<name>.ckpt` y las métricas en
  `logs/<name>/`. El checkpoint incluye `stats` para desnormalizar: v = salida·v_max.
- Si no existe `data/val.npz`, se validan con los 3 últimos mapas de train (por mapa,
  no por muestra) y lo avisa. Ajustable con `--val_worlds`.
- `--use_vel False` quita la velocidad actual de la entrada. Con ella la red tiende a
  repetir la velocidad (la orden de Nav2 apenas cambia entre muestras a 10 Hz); sin ella
  tiene que decidir con el scan y el destino. Error offline mayor, pero comparad ambas en Gazebo.
- En Windows deja `--num_workers 0` (por defecto): los datos ya están en memoria.

## 5. Gráficas y tablas para la memoria

```bash
uv run python -m ri.red.graficas                         # todos los modelos de logs/
uv run python -m ri.red.graficas --modelos base,sin_vel  # solo esos
```

Escribe en `resources/`:
- `fig_perdida`, `fig_error_val`, `fig_test`: cada una en `.pdf` (para LaTeX) y en `.png`.
- `tabla_test.tex` y `tabla_validacion.tex`: necesitan `\usepackage{booktabs}`.

Las referencias "copiar la velocidad actual" y "predecir 0" se calculan sobre `data/test.npz`.

## 6. Modelos definitivos (se suben a git)

`weights/` (ignorado) guarda el checkpoint completo de cada entrenamiento. Los modelos que
se citan en la memoria se copian a `modelos/` sin el estado del optimizador (2,8 MB en vez
de 8,5 MB) y esos sí se suben:

```bash
uv run python -m ri.red.exportar_modelo base sin_vel
```

Para usarlos (por ejemplo, en el nodo de ROS):

```python
from ri.red.train import RILightningModule
modelo = RILightningModule.load_from_checkpoint("modelos/base.ckpt", map_location="cpu").eval()
v_max, w_max = modelo.hparams.stats["v_max"], modelo.hparams.stats["w_max"]
```

Para seguir entrenando un modelo usad el `.ckpt` de `weights/`, no el de `modelos/`.
Exportad solo los modelos definitivos: git guarda para siempre cada versión de un binario.
