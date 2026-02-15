import os
import albumentations as A
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint, RichProgressBar

from src.dataset.zeroflood import ZeroFloodDataModule, STATISTICS
from src.model.model import TerraMindModel, PrithviModel
from src.task.task import ZeroFloodSegTask

import torch
import datetime
import argparse
import logging
import sys


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],  # stdout or stderr
)
log = logging.getLogger(__name__)

parser = argparse.ArgumentParser(description="Run segmentation training")
parser.add_argument("--output_root", type=str, default="./", help="Path to the output root")
parser.add_argument("--data_root", type=str, default="./", help="Path to dataset root")
parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
parser.add_argument("--modality", type=str, default="S1RTC", help="Modality to use (e.g., S1RTC, S2L2A)")
parser.add_argument("--tim", nargs="*", default=[], help="Other modalities to be generated (e.g., S1RTC S2L2A DEM LULC)")
parser.add_argument("--is_prithvi", type=int, default=0, help="Exception! (1:Yes, 0:No)")
parser.add_argument("--is_large_model", type=int, default=0, help="TerraMind Large / Prithvi v2 600! (1:Yes, 0:No)")

def print_run_config(args):
    info="\n" + "=" * 60
    info+="\n"+"Evaluation Configuration"
    info+="\n"+"=" * 60

    info+="\n"+f"Checkpoint root       : {args.output_root}"
    info+="\n"+f"Data root         : {args.data_root}"

    info+="\n"+"\nEvaluation"
    info+="\n"+f"  Batch size      : {args.batch_size}"

    info+="\n"+"\nModalities"
    info+="\n"+f"  Primary         : {args.modality}"
    info+="\n"+f"  TIM             : {', '.join(args.tim) if args.tim else 'None'}"

    info+="\n"+"\nModel options"
    info+="\n"+f"  Prithvi model   : {'YES' if args.is_prithvi else 'NO'}"
    info+="\n"+f"  Large model     : {'YES' if args.is_large_model else 'NO'}"

    info+="\n"+"=" * 60 + "\n"
    return info

def print_result(results: dict):
    info="\n" + "=" * 60
    for key, result in results.items():
        info+="\n"+key
        for key, value in result.items():
            info+="\n"+f"{key}       : {value:.2f}"
        info+="\n" + "=" * 60
    return info

def gen_output_dir(args):

    output_dir = f"{args.output_root}/output/"
    output_dir += f"{'prthv' if args.is_prithvi else 'terra'}"
    output_dir += f"_{'l' if args.is_large_model else 'b'}"
    output_dir += f"_{args.modality}"
    output_dir += f"_tim_{'-'.join(args.tim) if args.tim else 'None'}"

    return output_dir

def find_last_epoch_checkpoint(args, last_epoch=79):
    """Return the full path of the .ckpt file containing 'epoch' in its name."""
    folder_path = gen_output_dir(args)
    for root, dirs, files in os.walk(folder_path):
        files.sort()  # controls file order in each folder
        for f in files:
            if f.endswith(".ckpt") and f"checkpoint_epoch={last_epoch}" in f:
                return os.path.join(root, f)
    raise FileNotFoundError(f"The last epoch checkpoint is not exist at {folder_path}")

def find_best_epoch_checkpoint(args):
    """Return the full path of the .ckpt file containing 'epoch' in its name."""
    folder_path = gen_output_dir(args)
    for root, dirs, files in os.walk(folder_path):
        files.sort()  # controls file order in each folder
        for f in files:
            if f.endswith(".ckpt") and f"checkpoint_best" in f:
                return os.path.join(root, f)
    raise FileNotFoundError(f"The last epoch checkpoint is not exist at {folder_path}")


def main(args):

    data_root = args.data_root
    batch_size = args.batch_size
    modality, tim = args.modality, args.tim, 
    is_prithvi, is_large_model = args.is_prithvi, args.is_large_model

    # Initialize dataset
    # NOTE: To prevent numerical explosion (inf) from ViT
    constant_scale = 0.1 if modality == 'S2L2A' and not is_prithvi else 1
    log.info(f"Input image scale (constant_scale): {constant_scale}")
    datamodule = ZeroFloodDataModule(
        data_root = data_root,
        batch_size = batch_size,
        num_workers = 4,
        modality = modality,
        train_transform = A.Compose([
            A.RandomCrop(height=256, width=256), A.SquareSymmetry(),
            A.Normalize(mean=STATISTICS['mean'][modality], 
                        std=STATISTICS['std'][modality], 
                        normalization="image_per_channel"),
            A.ToTensorV2(),
        ]),
        val_transform = A.Compose([
            A.Normalize(mean=STATISTICS['mean'][modality], 
                        std=STATISTICS['std'][modality], 
                        normalization="image_per_channel"),
            A.ToTensorV2(),
        ]),
        test_transform = A.Compose([
            A.Normalize(mean=STATISTICS['mean'][modality], 
                        std=STATISTICS['std'][modality], 
                        normalization="image_per_channel"),
            A.ToTensorV2(),
        ]),
        for_prithvi = is_prithvi,
        constant_scale=constant_scale
    )
    datamodule.setup("test")
    log.info(f"Datamodule: {datamodule.__class__.__name__} initialized!")

    # Initialize model
    if is_prithvi:
        model = PrithviModel(
            size='300' if not is_large_model else '600',
        )
    else:
        model = TerraMindModel(
            size='base' if not is_large_model else 'large',
            modality=[modality], tim=tim,
            )
    log.info(f"Model: {model.__class__.__name__} initialized!")

    # Initialize task
    task = ZeroFloodSegTask(
        model_factory="EncoderDecoderFactory",
        model_args=model.get_args(),  
        ignore_index=-1,
        plot_on_val=False,
        class_names=['null', 'flood_rp10'],  # optionally define class names
    )
    log.info(f"Task: {task.__class__.__name__} initialized!")

    # NOTE:
    # def load_from_checkpoint() in  class TerraTorchTask() gave an error
    # TypeError: SemanticSegmentationTask.__init__() got an unexpected keyword argument 'task'

    ckpt_path = {
        "LAST (epoch 80)": find_last_epoch_checkpoint(args),
        "BEST (Top-1 mIoU)": find_best_epoch_checkpoint(args)
    }
    results = {}
    for key, ckpt_path in ckpt_path.items():
        if torch.cuda.is_available():
            state = torch.load(ckpt_path)
        else:
            state = torch.load(ckpt_path, map_location=torch.device('cpu'))   
        task.load_state_dict(state['state_dict'])
        task.eval()
        task.freeze()
        log.info(f"Checkpoint: {ckpt_path.split('/')[-1]} loaded!")

        # Setup pl.LightningModule
        trainer = pl.Trainer(
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            precision='32'if (not is_prithvi) and (is_large_model) else '16-mixed',  # '16-mixed' for Speed up training.
            num_nodes=1,
            logger=False,
        )
        # Start Testing
        test_results = trainer.test(task, datamodule=datamodule)
        log.info(f"Prediction completed!")

        # Evaluation metrics
        if isinstance(test_results, list):
            test_results = test_results[0]  # Lightning returns a list of dicts

        results[key] = {
            'HR (Recall)' : test_results['test/Recall_flood_rp10'] * 100,
            'TAR (Precision)' : test_results['test/Precision_flood_rp10'] * 100,
            'F1' : test_results['test/F1_Score_flood_rp10'] * 100
            }

    log.info(print_result(results))

if __name__ == '__main__': 

    args = parser.parse_args()
    log.info(print_run_config(args))
    pl.seed_everything(0)

    main(args)