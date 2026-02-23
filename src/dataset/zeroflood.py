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

from src.dataset.terramesh import statistics

# STATISTICS = statistics
# STATISTICS['mean']['PRITHVI_V2] = ...
# STATISTICS['std']['PRITHVI_V2] = ...

STATISTICS = {
    "mean": {
        "S2L2A": [ 
            716.30275126,    793.14589595,      959.25810479,   934.06415044,
            1256.9637747,    1936.80935408,     2167.31130707,  2286.2040378,
            2332.05653987,   2344.22551787,     1788.68863337,  1285.14083175
            ],
        "S1RTC": [-11.75303324, -17.50780573],
    },
    "std": {
        "S2L2A": [ 
            757.69274298,   779.65635364,   777.1309713,    836.50367516,
            877.741364,     1170.39447055,  1317.19570184,  1396.86405571,
            1400.85616949,  1371.07279012,  1123.8796339,   921.63018983
            ],
        "S1RTC": [5.03739141, 4.57518098]
    }
}
STATISTICS['mean']['S2L2A_6'] = [STATISTICS['mean']['S2L2A'][x] for x in [1,2,3,8,10,11]]
STATISTICS['std']['S2L2A_6'] = [STATISTICS['std']['S2L2A'][x] for x in [1,2,3,8,10,11]]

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
