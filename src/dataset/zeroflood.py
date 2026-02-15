import glob
from pathlib import Path
from typing import Any
import xarray as xr
import zarr

import numpy as np
import pandas as pd

import albumentations as A

from torchgeo.datasets import NonGeoDataset
from torchgeo.datamodules import NonGeoDataModule
from terratorch.datasets.utils import default_transform, validate_bands, clip_image
from terratorch.datamodules.utils import wrap_in_compose_is_list

STATISTICS = {
    "mean": {
        "S2L1C": [2357.090, 2137.398, 2018.799, 2082.998, 2295.663, 2854.548, 3122.860, 3040.571, 3306.491, 1473.849,
                506.072, 2472.840, 1838.943],
        "S2L2A": [1390.461, 1503.332, 1718.211, 1853.926, 2199.116, 2779.989, 2987.025, 3083.248, 3132.235, 3162.989,
                2424.902, 1857.665],
        "S2RGB": [110.349, 99.507, 75.843],
        "S1RTC": [-10.93, -17.329],
        "PRITHVI_V2": [1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0],
        "S2L2A_6": [1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0]
    },
    "std": {
        "S2L1C": [1673.639, 1722.641, 1602.205, 1873.138, 1866.055, 1779.839, 1776.496, 1724.114, 1771.041, 1079.786,
                512.404, 1340.879, 1172.435],
        "S2L2A": [2131.157, 2163.666, 2059.311, 2152.477, 2105.179, 1912.773, 1842.326, 1893.568, 1775.656, 1814.907,
                1436.282, 1336.155],
        "S2RGB": [69.905, 53.708, 53.378],
        "S1RTC": [4.391, 4.459],
        "PRITHVI_V2": [2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0],
        "S2L2A_6": [2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0]
    }
}

class ZeroFloodDataset(NonGeoDataset):

    all_modality_names = (
        "S1RTC",
        "S2L1C", "S2L2A", "S2RGB", "S2L2A_6"
    )
    rgb_bands = ("RED", "GREEN", "BLUE")
    MODALITY_SETS = {"all": all_modality_names, "rgb": rgb_bands}
    plot_legend = ["-","Risk"]
    num_classes = 2
    data_dir = "./"
    target_dir = "./"
    splits = ["train", "val", "test"]

    def __init__(
            self,
            data_root: str = './ZeroFlood',
            split: str = "train",
            modality: str = "S1RTC",
            transform: A.Compose | None = None,
            constant_scale: float = 1,
            no_data_replace: float | None = 0,
            no_target_replace: int | None = -1,
            for_prithvi: int = 0,
    ) -> None:
        
        super().__init__()

        # Sanity check
        validate_bands([modality], self.all_modality_names)
        if split not in self.splits:
            assert False, f"Incorrect split '{split}', please choose one of {self.splits}."
        if for_prithvi and (modality != 'S2L2A'):
                assert False, f"Only S2L2A (not {modality}) is used for Prithvi model."

        # Initialize
        self.split = split
        self.modality = modality
        self.modality_index = self.all_modality_names.index(modality)
        self.constant_scale = constant_scale
        self.data_root = Path(data_root)
        self.for_prithvi = for_prithvi
        self.no_data_replace = no_data_replace
        self.no_target_replace = no_target_replace
        self.transform = transform if transform else default_transform

        tmp_split_folder = 'train'
        if self.split in ['train', 'val']:
            valid_files = pd.read_csv(
                self.data_root / 'metadata' / f"info_train.csv", header=0, delimiter='\t'
                ).iloc[:,0].to_list()
            val_len = len(valid_files)//5       # Train:Val = 8:2
            train_len = len(valid_files) - val_len
            if self.split == 'train':
                self.valid_files = valid_files[:train_len]
            else:
                self.valid_files = valid_files[-val_len:]
        else:
            tmp_split_folder = 'val'
            self.valid_files = pd.read_csv(
                self.data_root / 'metadata' / f"info_val.csv", header=0, delimiter='\t'
                ).iloc[:,0].to_list()
        
        img_modality = self.modality
        if self.modality == 'S2L2A_6':
            img_modality = 'S2L2A'
            
        self.image_files = [str(self.data_root / tmp_split_folder / img_modality / f"{f}.zarr.zip") for f in self.valid_files]
        self.target_files = [str(self.data_root / tmp_split_folder / 'MASK' / f"{f}.zarr.zip") for f in self.valid_files]

    def __len__(self) -> int:
        output = len(self.image_files)
        return output
    
    def __getitem__(self, index: int) -> dict[str, Any]:

        image = self._load_file(self.image_files[index], nan_replace=self.no_data_replace)
        image = np.transpose(image, (1, 2, 0))  # HWC

        mask = self._load_file(self.target_files[index], nan_replace=self.no_target_replace)[0] # HW

        if self.for_prithvi or self.modality == 'S2L2A_6':
            image = image[..., [1,2,3,8,10,11]]

        output = {
            "image": image.astype(np.float32) * self.constant_scale,
            "mask": mask.astype(np.int64),      
            "filename": self.image_files[index]
            }

        if self.transform:
            output = self.transform(**output)

        # Ensure mask dtype is always int64 (torch.long) after transforms
        mask = output.get("mask")
        if mask is not None and hasattr(mask, "long"):
            output["mask"] = mask.long()

        return output
    
    def _load_file(self, path:Path, nan_replace: int | float | None = None):

        store = zarr.storage.ZipStore(path, mode="r")
        ds = xr.open_zarr(store, consolidated=True)
        data = ds['bands'].values

        return data

    def plot(self):
        pass

class ZeroFloodDataModule(NonGeoDataModule):

    def __init__(
        self,

        data_root: str,
        batch_size: int = 4,
        num_workers: int = 4,

        modality: str = ZeroFloodDataset.all_modality_names[0],

        train_transform: A.Compose | None | list[A.BasicTransform] = None,
        val_transform: A.Compose | None | list[A.BasicTransform] = None,
        test_transform: A.Compose | None | list[A.BasicTransform] = None,
        predict_transform: A.Compose | None | list[A.BasicTransform] = None,

        drop_last: bool = True,
        constant_scale: float = 0.0001,

        no_data_replace: float | None = 0,
        no_target_replace: int | None = -1,

        for_prithvi: int=0,

        **kwargs: Any,
    ) -> None:

        super().__init__(ZeroFloodDataset, batch_size, num_workers, **kwargs)

        self.data_root = data_root
        self.for_prithvi = for_prithvi
        self.modality = modality

        self.train_transform = wrap_in_compose_is_list(train_transform)
        self.val_transform = wrap_in_compose_is_list(val_transform)
        self.test_transform = wrap_in_compose_is_list(test_transform)
        self.predict_transform = wrap_in_compose_is_list(predict_transform)

        self.drop_last = drop_last
        self.constant_scale = constant_scale

        self.no_data_replace = no_data_replace
        self.no_target_replace = no_target_replace

    def setup(self, stage: str) -> None:
        
        if stage in ["fit"]:
            self.train_dataset = self.dataset_class(
                split="train",
                data_root=self.data_root,
                transform=self.train_transform,
                modality=self.modality,
                for_prithvi = self.for_prithvi,
                constant_scale = self.constant_scale
            )
        if stage in ["fit", "validate"]:
            self.val_dataset = self.dataset_class(
                split="val",
                data_root=self.data_root,
                transform=self.val_transform,
                modality=self.modality,
                for_prithvi = self.for_prithvi,
                constant_scale = self.constant_scale
            )
        if stage in ["test"]:
            self.test_dataset = self.dataset_class(
                split="test",
                data_root=self.data_root,
                transform=self.test_transform,
                modality=self.modality,
                for_prithvi = self.for_prithvi,
                constant_scale = self.constant_scale
            )
        if stage in ["predict"]:
            self.predict_dataset = self.dataset_class(
                split="test",
                data_root=self.data_root,
                transform=self.predict_transform,
                modality=self.modality,
                for_prithvi = self.for_prithvi,
                constant_scale = self.constant_scale
            )
