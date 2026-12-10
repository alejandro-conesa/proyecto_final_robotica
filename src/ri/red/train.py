"""Entrenamiento por imitación de la red que sustituye a Nav2.

    uv run python -m ri.utils.data_prep            # una vez: runs/ -> data/*.npz
    uv run python -m ri.red.train --name base      # entrena (CUDA, MPS o CPU, automático)

Opciones (Fire): --epochs 50 --bs 256 --lr 1e-3 --seed 42 --accelerator auto|cuda|mps|cpu
--data_dir data --num_workers 0 --patience 8 --val_worlds 3 --use_vel True|False

Pesos en weights/<name>.ckpt (el mejor por val_loss) y métricas en logs/<name>/.
El checkpoint guarda stats.json (v_max, w_max, range_max...) para desnormalizar en el robot.
"""
import json
from pathlib import Path

import lightning as L
import torch
from fire import Fire
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, ModelSummary
from lightning.pytorch.loggers import CSVLogger

from ri.red.red_neuronal import NeuralNetwork
from ri.utils.data_prep import RIDataModule


def elegir_acelerador(accelerator="auto"):
    """CUDA (NVIDIA, Windows/Linux) > MPS (Apple Silicon) > CPU."""
    if accelerator == "auto":
        if torch.cuda.is_available():
            accelerator = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            accelerator = "mps"
        else:
            accelerator = "cpu"
    if accelerator == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("Se pidió CUDA pero torch no la ve (¿torch sin CUDA o driver antiguo?)")
        print(f"Dispositivo: CUDA ({torch.cuda.get_device_name(0)})")
        torch.set_float32_matmul_precision("high")
    elif accelerator == "mps":
        if not torch.backends.mps.is_available():
            raise SystemExit("Se pidió MPS pero no está disponible (necesita Apple Silicon y macOS 12.3+)")
        print("Dispositivo: MPS (GPU de Apple)")
    else:
        print("Dispositivo: CPU")
    return accelerator


class RILightningModule(L.LightningModule):
    def __init__(self, lr=1e-3, n_beams=640, n_stack=3, stats=None, use_vel=True):
        super().__init__()
        # stats (v_max, w_max, range_max...) queda en el checkpoint para usar la red en el robot.
        self.save_hyperparameters()
        self.modelo = NeuralNetwork(n_beams=n_beams, n_stack=n_stack, use_vel=use_vel)
        self.lr = lr
        self.loss = torch.nn.MSELoss()
        stats = stats or {}
        self.register_buffer("vel_scale", torch.tensor(
            [stats.get("v_max", 1.0), stats.get("w_max", 1.0)], dtype=torch.float32))

    def forward(self, scan, goal, vel):
        return self.modelo(scan, goal, vel)

    def _step(self, batch, stage):
        scan, goal, vel, target = batch
        output = self.modelo(scan, goal, vel)
        loss = self.loss(output, target)
        # Error medio en unidades reales (m/s y rad/s): más fácil de interpretar que el MSE.
        mae = ((output - target).abs() * self.vel_scale).mean(dim=0)
        self.log(f"{stage}_loss", loss, prog_bar=True, on_epoch=True, on_step=False)
        self.log(f"{stage}_mae_v", mae[0], on_epoch=True, on_step=False)
        self.log(f"{stage}_mae_w", mae[1], on_epoch=True, on_step=False)
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._step(batch, "test")

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
        return {"optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"}}


def main(name="base", seed=42, accelerator="auto", epochs=50, bs=256, lr=1e-3, devices=1,
         data_dir="data", num_workers=0, patience=8, val_worlds=3, test=True, use_vel=True):
    L.seed_everything(seed)
    accelerator = elegir_acelerador(accelerator)

    stats = json.loads((Path(data_dir) / "stats.json").read_text(encoding="utf-8"))
    dm = RIDataModule(data_dir, bs, num_workers=num_workers, val_worlds=val_worlds)
    modelo = RILightningModule(lr, n_beams=stats["n_beams"], n_stack=stats.get("n_stack", 3), stats=stats,
                               use_vel=use_vel)

    early_stopping = EarlyStopping(monitor="val_loss", mode="min", patience=patience, verbose=True)
    ckpt = ModelCheckpoint(dirpath="weights", filename=name, monitor="val_loss", mode="min",
                           save_top_k=1, enable_version_counter=False, verbose=True)
    trainer = L.Trainer(accelerator=accelerator, devices=devices, max_epochs=epochs,
                        callbacks=[ModelSummary(max_depth=3), early_stopping, ckpt],
                        logger=CSVLogger("logs", name=name), log_every_n_steps=50)
    trainer.fit(modelo, datamodule=dm)
    print(f"Mejor modelo: {ckpt.best_model_path} (val_loss={ckpt.best_model_score})")
    if test and (Path(data_dir) / "test.npz").exists():
        trainer.test(modelo, datamodule=dm, ckpt_path="best")


if __name__ == "__main__":
    Fire(main)
