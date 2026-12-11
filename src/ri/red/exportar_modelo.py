"""Exporta un modelo entrenado a modelos/ en dos formatos.

    uv run python -m ri.red.exportar_modelo base sin_vel

Por cada nombre escribe:
- ``modelos/<nombre>.ckpt``: checkpoint de Lightning sin el estado del optimizador
  (~3x más ligero). Conserva pesos e hiperparámetros (incluido ``stats`` con v_max,
  w_max, range_max...), así que se carga con

      from ri.red.train import RILightningModule
      modelo = RILightningModule.load_from_checkpoint("modelos/base.ckpt", map_location="cpu")

- ``modelos/<nombre>.npz``: solo los pesos en NumPy + metadatos. Lo usa el nodo de ROS
  (``src/ri/evaluacion/nodo_red.py``), que corre con el Python del Docker sin PyTorch.
  Antes de guardarlo se comprueba que la versión NumPy da la misma salida que PyTorch.

Lee ``weights/<nombre>.ckpt`` (checkpoint completo del entrenamiento) y, si no existe,
``modelos/<nombre>.ckpt``. Para seguir entrenando usad el de weights/.
"""
import json
from pathlib import Path

import numpy as np
import torch
from fire import Fire

from ri.evaluacion.politica_red import PoliticaRed

CLAVES = ("state_dict", "hyper_parameters", "hparams_name", "pytorch-lightning_version",
          "epoch", "global_step")


def _a_numpy(ckpt, dst):
    hp = ckpt["hyper_parameters"]
    pesos = {k.removeprefix("modelo."): v.cpu().numpy() for k, v in ckpt["state_dict"].items()
             if k.startswith("modelo.")}
    meta = {"use_vel": bool(hp.get("use_vel", True)), "stats": hp["stats"],
            "epoch": ckpt.get("epoch")}
    np.savez(dst, meta=np.array(json.dumps(meta)), **pesos)


def _comprobar(ckpt_path, npz_path, data_dir="data", n=256):
    """Compara la salida de PyTorch y de NumPy con muestras reales (o aleatorias)."""
    from ri.red.train import RILightningModule

    modelo = RILightningModule.load_from_checkpoint(ckpt_path, map_location="cpu").eval()
    politica = PoliticaRed(npz_path)
    test = Path(data_dir) / "test.npz"
    if test.exists():
        from ri.utils.data_prep import RIDataset
        ds = RIDataset("test", data_dir)
        idx = np.linspace(0, len(ds) - 1, n).astype(int)
        scan, goal, vel, _ = (torch.stack(x) for x in zip(*(ds[int(i)] for i in idx)))
    else:
        g = torch.Generator().manual_seed(0)
        scan = torch.rand(n, politica.n_stack, politica.n_beams, generator=g)
        goal, vel = torch.randn(n, 3, generator=g) * 0.3, torch.rand(n, 2, generator=g) * 2 - 1
    with torch.no_grad():
        ref = modelo(scan, goal, vel).numpy()
    out = np.stack([politica.forward(s, g_, v) for s, g_, v in zip(scan.numpy(), goal.numpy(), vel.numpy())])
    err = float(np.abs(ref - out).max())
    if err > 1e-4:
        raise SystemExit(f"La versión NumPy de {npz_path} no coincide con PyTorch (error {err:.2e})")
    return err


def exportar(*nombres, origen="weights", destino="modelos", data_dir="data"):
    if not nombres:
        raise SystemExit("Indica qué modelos exportar, p. ej.: base sin_vel")
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    for nombre in nombres:
        src = Path(origen) / f"{nombre}.ckpt"
        if not src.exists():
            src = destino / f"{nombre}.ckpt"
        ckpt = torch.load(src, map_location="cpu", weights_only=False)
        dst = destino / f"{nombre}.ckpt"
        if src.resolve() != dst.resolve():
            torch.save({k: ckpt[k] for k in CLAVES if k in ckpt}, dst)
        npz = destino / f"{nombre}.npz"
        _a_numpy(ckpt, npz)
        err = _comprobar(dst, npz, data_dir)
        print(f"{src} -> {dst} ({dst.stat().st_size / 1e6:.1f} MB) y {npz} "
              f"({npz.stat().st_size / 1e6:.1f} MB); época {ckpt.get('epoch')}; "
              f"NumPy = PyTorch (error máx. {err:.1e})")


if __name__ == "__main__":
    Fire(exportar)
