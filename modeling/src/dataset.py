import os
from typing import Optional, Dict, Tuple

import cv2
import pandas as pd
import torch
import albumentations as albu
from torch.utils.data import Dataset, DataLoader
from pytorch_lightning import LightningDataModule
from sklearn.model_selection import train_test_split
from omegaconf import DictConfig

ROTATION_LIMIT = 30


class PlanetDataset(Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: str,
        tag2idx: Dict[str, int],
        transform: Optional[albu.Compose] = None,
    ):
        self.dataframe = dataframe
        self.image_dir = image_dir
        self.tag2idx = tag2idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.dataframe.iloc[idx]
        img_name = f"{row['image_name']}.jpg"
        img_path = os.path.join(self.image_dir, img_name)

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        tags = row["tags"].split()
        label = torch.zeros(len(self.tag2idx), dtype=torch.float32)

        for tag in tags:
            tag_idx = self.tag2idx.get(tag)
            if tag_idx is not None:
                label[tag_idx] = 1.0

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]

        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(image).permute(2, 0, 1).float()

        return image, label


class PlanetDataModule(LightningDataModule):
    def __init__(self, cfg: DictConfig):
        super().__init__()
        self._cfg = cfg
        self.train_dataset: Optional[PlanetDataset] = None
        self.val_dataset: Optional[PlanetDataset] = None
        self.tag2idx: Dict[str, int] = {}

    def setup(self, stage: Optional[str] = None):
        dataframe = pd.read_csv(self._cfg.datamodule.csv_path)

        all_tags = set()
        for tags in dataframe["tags"].str.split():
            all_tags.update(tags)
        self.tag2idx = {tag: idx for idx, tag in enumerate(sorted(all_tags))}

        train_df, val_df = train_test_split(
            dataframe,
            test_size=self._cfg.datamodule.test_size,
            random_state=self._cfg.datamodule.seed,
        )

        img_size = self._cfg.datamodule.img_size

        train_transforms = albu.Compose(
            [
                albu.Resize(img_size, img_size),
                albu.HorizontalFlip(p=0.5),
                albu.VerticalFlip(p=0.5),
                albu.Rotate(limit=ROTATION_LIMIT, p=0.5),
                albu.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

        val_transforms = albu.Compose(
            [
                albu.Resize(img_size, img_size),
                albu.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

        self.train_dataset = PlanetDataset(
            train_df,
            self._cfg.datamodule.data_dir,
            self.tag2idx,
            transform=train_transforms,
        )
        self.val_dataset = PlanetDataset(
            val_df,
            self._cfg.datamodule.data_dir,
            self.tag2idx,
            transform=val_transforms,
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self._cfg.datamodule.batch_size,
            num_workers=self._cfg.datamodule.num_workers,
            shuffle=True,
            pin_memory=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self._cfg.datamodule.batch_size,
            num_workers=self._cfg.datamodule.num_workers,
            shuffle=False,
            pin_memory=True,
        )
