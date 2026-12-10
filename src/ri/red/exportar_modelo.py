"""Copia un checkpoint de weights/ a modelos/ sin el estado del optimizador (~3x más ligero).

    uv run python -m ri.red.exportar_modelo base sin_vel

El fichero sigue siendo un checkpoint de Lightning válido: conserva los pesos y los
hiperparámetros (incluido ``stats`` con v_max, w_max, range_max...), así que se carga con

    from ri.red.train import RILightningModule
    modelo = RILightningModule.load_from_checkpoint("modelos/base.ckpt", map_location="cpu")

Lo que se quita (optimizador, scheduler, callbacks) solo sirve para continuar entrenando:
para eso usad el .ckpt original de weights/. Los de modelos/ son los que se suben a git.
"""
from pathlib import Path

import torch
from fire import Fire

CLAVES = ("state_dict", "hyper_parameters", "hparams_name", "pytorch-lightning_version",
          "epoch", "global_step")


def exportar(*nombres, origen="weights", destino="modelos"):
    if not nombres:
        raise SystemExit("Indica qué modelos exportar, p. ej.: base sin_vel")
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    for nombre in nombres:
        src = Path(origen) / f"{nombre}.ckpt"
        ckpt = torch.load(src, map_location="cpu", weights_only=False)
        ligero = {k: ckpt[k] for k in CLAVES if k in ckpt}
        dst = destino / f"{nombre}.ckpt"
        torch.save(ligero, dst)
        print(f"{src} ({src.stat().st_size / 1e6:.1f} MB) -> {dst} ({dst.stat().st_size / 1e6:.1f} MB), "
              f"época {ckpt.get('epoch')}")


if __name__ == "__main__":
    Fire(exportar)
