from terratorch.tasks import SemanticSegmentationTask
from torch import nn
from torchmetrics import ClasswiseWrapper, MetricCollection
from torchmetrics.classification import MulticlassAccuracy, MulticlassPrecision, MulticlassRecall, MulticlassF1Score, MulticlassJaccardIndex
from terratorch.tasks import SemanticSegmentationTask

import numpy as np
from collections import deque
import pytorch_lightning as pl

class SmoothedEarlyStopping(pl.Callback):
    def __init__(self, monitor="val_iou",
                 patience=12,
                 min_delta=0.001,
                 window=3,
                 mode="max"):
        super().__init__()
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.window = window
        self.mode = mode

        self.best_score = None
        self.counter = 0
        self.history = deque(maxlen=window)

    def on_validation_epoch_end(self, trainer, pl_module):
        current = trainer.callback_metrics.get(self.monitor)

        if current is None:
            return

        current = current.item()
        self.history.append(current)
        smoothed = np.mean(self.history)

        if self.best_score is None:
            self.best_score = smoothed
            return

        if self.mode == "max":
            improvement = smoothed > self.best_score + self.min_delta
        else:
            improvement = smoothed < self.best_score - self.min_delta

        if improvement:
            self.best_score = smoothed
            self.counter = 0
        else:
            self.counter += 1

        if self.counter >= self.patience:
            trainer.should_stop = True

class ZeroFloodSegTask(SemanticSegmentationTask):
    """Customize only metrics configuration."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def configure_metrics(self) -> None:
        """Initialize the performance metrics."""
        num_classes: int = self.hparams["model_args"]["num_classes"]
        ignore_index: int = self.hparams["ignore_index"]
        class_names = self.hparams["class_names"]
        metrics = MetricCollection(
            {
                # Average metrics
                "mIoU": MulticlassJaccardIndex(
                    num_classes=num_classes,
                    ignore_index=ignore_index,
                    average="macro",
                ),
                "mIoU_Micro": MulticlassJaccardIndex(
                    num_classes=num_classes,
                    ignore_index=ignore_index,
                    average="micro",
                ),
                "mF1_Score": MulticlassF1Score(
                    num_classes=num_classes,
                    ignore_index=ignore_index,
                    average="macro",
                ),
                "mAccuracy": MulticlassAccuracy(
                    num_classes=num_classes,
                    ignore_index=ignore_index,
                    average="macro",
                ),
                "mPixel_Accuracy": MulticlassAccuracy(
                    num_classes=num_classes,
                    ignore_index=ignore_index,
                    average="micro",
                ),
                # Class-wise metrics
                "F1_Score": ClasswiseWrapper(
                    MulticlassF1Score(num_classes=num_classes, ignore_index=ignore_index, average=None),
                    labels=class_names,
                    prefix="F1_Score_"
                ),
                "Precision": ClasswiseWrapper(      # Added instead of FAR (False Alarm Rate)
                    MulticlassPrecision(num_classes=num_classes, ignore_index=ignore_index, average=None),
                    labels=class_names,
                    prefix="Precision_",
                ),
                "Recall": ClasswiseWrapper(          # Added instead of HR (Hit Rate)
                    MulticlassRecall(num_classes=num_classes, ignore_index=ignore_index, average=None),
                    labels=class_names,
                    prefix="Recall_",
                ),
                "IoU": ClasswiseWrapper(
                    MulticlassJaccardIndex(num_classes=num_classes, ignore_index=ignore_index, average=None),
                    labels=class_names,
                    prefix="IoU_",
                ),
                "Class_Accuracy": ClasswiseWrapper(
                    MulticlassAccuracy(
                        num_classes=num_classes,
                        ignore_index=ignore_index,
                        average=None,
                    ),
                    labels=class_names,
                    prefix="Class_Accuracy_",
                ),
            }
        )
        self.train_metrics = metrics.clone(prefix="train/")
        self.val_metrics = metrics.clone(prefix="val/")
        if self.hparams["test_dataloaders_names"] is not None:
            self.test_metrics = nn.ModuleList(
                [metrics.clone(prefix=f"test/{dl_name}/") for dl_name in self.hparams["test_dataloaders_names"]]
            )
        else:
            self.test_metrics = nn.ModuleList([metrics.clone(prefix="test/")])
