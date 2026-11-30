from ri.red.red_neuronal import NeuralNetwork
from ri.utils.data_prep import RIDataset, RIDataModule
import torch
import numpy
import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, ModelSummary
from lightning_fabric import seed_everything
from fire import Fire 

class RILightningModule(L.LightningModule):
    def __init__(self, modelo, lr):
        self.modelo = modelo
        self.lr = lr
        self.loss = torch.nn.MSELoss()
        self.save_hyperparameters()

    def forward(self, x):
        return self.modelo(x)

    def training_step(self, batch, batch_idx):
        inputs, target = batch
        output = self.modelo(inputs)
        loss = self.loss(output, target)
        # falta train_acc
        return loss

    def validation_step(self, batch, batch_idx):
        inputs, target = batch
        output = self.modelo(inputs)
        loss = self.loss(output, target)
        # falta val_acc
        return loss

    def test_step(self, batch, batch_idx):
        inputs, target = batch
        output = self.modelo(inputs)
        loss = self.loss(output, target)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        return {
            "optimizer": optimizer,
            # "lr_scheduler": {"scheduler": scheduler, "monitor": "train_loss"}
        }

def main(name, seed, accelerator, epochs, bs, lr, devices=1):
    seed_everything(seed)

    dataset = RIDataset()
    dm = RIDataModule(dataset, bs)
    modelo = RILightningModule(NeuralNetwork(), lr)

    early_stopping = EarlyStopping(monitor="val_acc", mode="max", verbose=True, patience=5, min_delta=0.02)
    ckpt = ModelCheckpoint(
        dirpath="weights",
        filename=f"{epochs}ep-{name}",
        verbose=True,
        monitor="val_acc", 
        mode="max"
    )
    summary = ModelSummary(max_depth=3)


    trainer = L.Trainer(accelerator=accelerator, devices=devices, max_epochs=epochs, callbacks=[summary, early_stopping, ckpt], logger=wandb, check_val_every_n_epoch=5)
    trainer.fit(modelo, datamodule=dm)
    trainer.test(modelo, datamodule=dm)

if __name__ == "__main__":
    Fire(main)