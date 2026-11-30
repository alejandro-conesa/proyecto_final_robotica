import lightning as L
import torch

class RIDataset(torch.utils.data.Dataset):
    def __init__(self):
        self.scans = []
        self.goals = []
        self.vels = []
        self.labels = []

    def __getitem__(self, index):
        scan = self.scans[index]
        goal = self.goals[index]
        vel = self.vels[index]
        label = self.labels[index]
        return scan, goal, vel, label

    def load(self):
        pass


class RIDataModule(L.LightningDataModule):
    def __init__(self, dataset, batch_size):
        super().__init__()
        self.batch_size = batch_size
        self.stage = None

    def setup(self, stage):
        self.stage = stage
        if self.stage == "fit":
            self.train_dataset = None
            self.val_dataset = None
        elif self.stage == "test":
            self.test_dataset = None

    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            dataset=self.train_dataset, batch_size=self.batch_size, shuffle=True
        )

    def test_dataloader(self):
        return torch.utils.data.DataLoader(
            dataset=self.test_dataset, batch_size=self.batch_size, shuffle=False
        )

    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            dataset=self.val_dataset, batch_size=self.batch_size, shuffle=False
        )
