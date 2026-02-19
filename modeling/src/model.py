import torch
import torch.nn as nn
import pytorch_lightning as pl
from torchvision import models
from torchmetrics.classification import MultilabelF1Score


class PlanetModel(pl.LightningModule):
    def __init__(self, num_classes: int, learning_rate: float = 1e-3):
        super().__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate

        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

        self.criterion = nn.BCEWithLogitsLoss()
        self.f1_metric = MultilabelF1Score(num_labels=num_classes, average="macro")

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.backbone(image)

    def training_step(self, batch, batch_idx):
        images, labels = batch
        logits = self(images)
        loss = self.criterion(logits, labels)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        images, labels = batch
        logits = self(images)
        loss = self.criterion(logits, labels)
        self.f1_metric(logits, labels)

        self.log("val_loss", loss, on_epoch=True, prog_bar=True)
        self.log("val_f1", self.f1_metric, on_epoch=True, prog_bar=True)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)
