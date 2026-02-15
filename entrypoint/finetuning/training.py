import albumentations as A
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint, RichProgressBar, EarlyStopping

from src.dataset.zeroflood import ZeroFloodDataModule, STATISTICS
from src.model.model import TerraMindModel, PrithviModel
from src.task.task import ZeroFloodSegTask, SmoothedEarlyStopping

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
parser.add_argument("--output_root", type=str, default="./", help="Path to output root")
parser.add_argument("--data_root", type=str, default="./", help="Path to dataset root")
parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
parser.add_argument("--max_epochs", type=int, default=100, help="Maximum number of epochs")
parser.add_argument("--modality", type=str, default="S1RTC", help="Modality to use (e.g., S1RTC, S2L2A)")
parser.add_argument("--tim", nargs="*", default=[], help="Other modalities to be generated (e.g., S1RTC S2L2A DEM LULC)")
parser.add_argument("--is_prithvi", type=int, default=0, help="Exception! (1:Yes, 0:No)")
parser.add_argument("--is_large_model", type=int, default=0, help="TerraMind Large / Prithvi v2 600! (1:Yes, 0:No)")
parser.add_argument("--early_stopping", type=int, default=1, help="Early Stopping ON:1(Default) / OFF:0)")
parser.add_argument("--seed", type=int, default=0, help="Set the seed value")

def print_run_config(args):
    info="\n" + "=" * 60
    info+="\n"+f"Experiment Configuration (Seed: {args.seed})"
    info+="\n"+"=" * 60

    info+="\n"+f"Output root       : {args.output_root}"
    info+="\n"+f"Data root         : {args.data_root}"

    info+="\n"+"\nTraining"
    info+="\n"+f"  Batch size      : {args.batch_size}"
    info+="\n"+f"  Max epochs      : {args.max_epochs}"
    info+="\n"+f"  Early stopping  : {'ON' if args.early_stopping else 'OFF'}"

    info+="\n"+"\nModalities"
    info+="\n"+f"  Primary         : {args.modality}"
    info+="\n"+f"  TIM             : {', '.join(args.tim) if args.tim else 'None'}"

    info+="\n"+"\nModel options"
    info+="\n"+f"  Prithvi model   : {'YES' if args.is_prithvi else 'NO'}"
    info+="\n"+f"  Large model     : {'YES' if args.is_large_model else 'NO'}"

    info+="\n"+"=" * 60 + "\n"
    return info

def gen_output_dir(args):

    output_dir = f"{args.output_root}/output/"
    output_dir += f"{'prthv' if args.is_prithvi else 'terra'}"
    output_dir += f"_{'l' if args.is_large_model else 'b'}"
    output_dir += f"_{args.modality}"
    output_dir += f"_tim_{'-'.join(args.tim) if args.tim else 'None'}"
    output_dir += f"_seed_{args.seed}"

    return output_dir

def main(args):

    data_root = args.data_root
    batch_size, epochs = args.batch_size, args.max_epochs, 
    modality, tim = args.modality, args.tim, 
    is_prithvi, is_large_model, early_stopping = args.is_prithvi, args.is_large_model, args.early_stopping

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
    datamodule.setup("fit")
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
        loss="focal",          
        optimizer="AdamW",
        lr=1e-4,            
        ignore_index=-1,
        freeze_backbone=True, # Speeds up fine-tuning
        freeze_decoder=False,
        plot_on_val=False,
        class_names=['null', 'flood_rp10'],  # optionally define class names
    )
    log.info(f"Task: {task.__class__.__name__} initialized!")

    # Setup Trainer
    periodic_checkpoint_callback = ModelCheckpoint(
        every_n_epochs=max(1, epochs // 5),
        filename="checkpoint_{epoch:02d}",
        save_top_k=-1,
        save_last=True,
    )
    best_checkpoint_callback = ModelCheckpoint(
        monitor="val/IoU_flood_rp10",
        mode="max",
        filename="checkpoint_best_{epoch:02d}",
        save_top_k=1,
    )
    # early_stop_callback = EarlyStopping(
    #     monitor="val/IoU_flood_rp10",     # Metric to monitor
    #     mode="max",             # Lower is better
    #     patience=10,            # Stop if no improvement for 10 epochs
    #     min_delta=1e-4,          # Minimum change to qualify as improvement
    #     verbose=True
    # )
    early_stop_callback = SmoothedEarlyStopping(
        monitor="val/IoU_flood_rp10",     # Metric to monitor
        mode="max",             # Lower is better
        patience=10,            # Stop if no improvement for 10 epochs
        min_delta=1e-4,          # Minimum change to qualify as improvement
        window=3,
    )
    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        strategy="auto",
        devices=1, # Deactivate multi-gpu because it often fails in notebooks
        precision='32'if (not is_prithvi) and (is_large_model) else '16-mixed',  # '16-mixed' for Speed up training.
        logger=True,
        max_epochs=epochs,
        callbacks=[
            periodic_checkpoint_callback, RichProgressBar(),
        ] + ([early_stop_callback] if early_stopping else [best_checkpoint_callback]),
        default_root_dir=gen_output_dir(args),
    )
    log.info(f"Setup trainer")

    # Start training
    trainer.fit(task, datamodule=datamodule)
    log.info("Training completed!")

if __name__ == '__main__': 

    args = parser.parse_args()
    log.info(print_run_config(args))
    pl.seed_everything(args.seed)

    main(args)
