import os
import copy
import time
import logging
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class EarlyStopping:
    """
    Early stops the training if validation loss doesn't improve after a given patience.
    Restores model weights to the best epoch state.
    """
    def __init__(
        self,
        patience: int = 7,
        min_delta: float = 1e-4,
        verbose: bool = True,
        monitor: str = "loss"
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.monitor = monitor
        self.counter = 0
        self.best_loss = float("inf")
        self.best_score = float("-inf")
        self.best_val_accuracy = 0.0
        self.best_val_macro_f1 = 0.0
        self.early_stop = False
        self.best_state_dict = None
        self.best_epoch = 0

    def step(
        self,
        val_loss: float,
        model: nn.Module,
        epoch: int,
        val_accuracy: float = None,
        val_macro_f1: float = None
    ) -> bool:
        val_accuracy = val_accuracy if val_accuracy is not None else 0.0
        val_macro_f1 = val_macro_f1 if val_macro_f1 is not None else 0.0
        score = val_accuracy if self.monitor == "accuracy" else val_loss
        improved = (
            score > self.best_score + self.min_delta
            if self.monitor == "accuracy"
            else score < self.best_loss - self.min_delta
        )
        if improved:
            self.best_loss = val_loss
            self.best_score = score
            self.best_val_accuracy = val_accuracy
            self.best_val_macro_f1 = val_macro_f1
            self.best_state_dict = copy.deepcopy(model.state_dict())
            self.best_epoch = epoch
            self.counter = 0
            if self.verbose:
                metric_name = "accuracy" if self.monitor == "accuracy" else "loss"
                logger.info(
                    f"Validation {metric_name} improved to {score:.4f} "
                    f"at epoch {epoch+1}. Checkpointed."
                )
        else:
            self.counter += 1
            if self.verbose:
                logger.info(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
                logger.info(
                    f"Early stopping triggered! Restoring best weights from epoch "
                    f"{self.best_epoch+1} (val_acc: {self.best_val_accuracy:.4f}, "
                    f"val_macro_f1: {self.best_val_macro_f1:.4f})"
                )
                model.load_state_dict(self.best_state_dict)
                return True
        return False


class ModelTrainer:
    """
    Standardized Trainer for all four vision model architectures.
    Enforces identical hyperparameters, early stopping, AdamW, and scheduler.
    """
    def __init__(
        self,
        model: nn.Module,
        model_name: str,
        num_classes: int = 3,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        class_weights: torch.Tensor = None,
        max_epochs: int = 50,
        patience: int = 7,
        lr_scheduler_type: str = "cosine",
        monitor: str = "loss",
        label_smoothing: float = 0.05,
        gradient_clip_norm: float = 1.0,
        device: str = None
    ):
        self.model_name = model_name
        self.num_classes = num_classes
        self.max_epochs = max_epochs
        self.patience = patience
        self.gradient_clip_norm = gradient_clip_norm

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = model.to(self.device)

        if class_weights is not None:
            weights = class_weights.to(self.device)
            self.criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)
        else:
            self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        if lr_scheduler_type == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=max_epochs,
                eta_min=1e-6
            )
        else:
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=0.5,
                patience=3
            )

        if monitor not in {"loss", "accuracy"}:
            raise ValueError("monitor must be either 'loss' or 'accuracy'")
        self.early_stopping = EarlyStopping(
            patience=patience,
            verbose=True,
            monitor=monitor
        )
        self.use_amp = self.device.type == "cuda"
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "val_macro_f1": [],
            "epoch_times": []
        }

    def train_epoch(self, train_loader: DataLoader) -> tuple[float, float]:
        self.model.train()
        running_loss = 0.0
        all_preds = []
        all_targets = []

        for images, targets in train_loader:
            images = images.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad()
            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                outputs = self.model(images)
                loss = self.criterion(outputs, targets)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            if self.gradient_clip_norm:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1).detach().cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.cpu().numpy())

        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = accuracy_score(all_targets, all_preds)
        return epoch_loss, epoch_acc

    def validate(self, val_loader: DataLoader) -> tuple[float, float, float]:
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(self.device)
                targets = targets.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, targets)

                running_loss += loss.item() * images.size(0)
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_targets.extend(targets.cpu().numpy())

        val_loss = running_loss / len(val_loader.dataset)
        val_acc = accuracy_score(all_targets, all_preds)
        val_macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
        return val_loss, val_acc, val_macro_f1

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, checkpoint_dir: str = "checkpoints") -> dict:
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(checkpoint_dir, f"{self.model_name}_best.pt")

        logger.info(f"Starting training for {self.model_name} on {self.device} (Max Epochs: {self.max_epochs}, Patience: {self.patience})")
        start_total_time = time.time()

        for epoch in range(self.max_epochs):
            epoch_start = time.time()

            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc, val_f1 = self.validate(val_loader)

            if isinstance(self.scheduler, torch.optim.lr_scheduler.CosineAnnealingLR):
                self.scheduler.step()
            else:
                self.scheduler.step(val_loss)

            epoch_duration = time.time() - epoch_start
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_acc"].append(val_acc)
            self.history["val_macro_f1"].append(val_f1)
            self.history["epoch_times"].append(epoch_duration)

            logger.info(
                f"Epoch [{epoch+1:02d}/{self.max_epochs:02d}] "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | "
                f"Val Macro-F1: {val_f1:.4f} | Time: {epoch_duration:.1f}s"
            )

            # Check Early Stopping
            stopped_early = self.early_stopping.step(
                val_loss,
                self.model,
                epoch,
                val_accuracy=val_acc,
                val_macro_f1=val_f1
            )
            if stopped_early:
                break

        total_training_time = time.time() - start_total_time
        self.history["total_time_seconds"] = total_training_time
        self.history["stopped_epoch"] = len(self.history["train_loss"])
        self.history["best_val_loss"] = self.early_stopping.best_loss
        self.history["best_val_accuracy"] = self.early_stopping.best_val_accuracy
        self.history["best_val_macro_f1"] = self.early_stopping.best_val_macro_f1
        self.history["selection_metric"] = self.early_stopping.monitor

        # Save checkpoint
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "model_name": self.model_name,
            "best_epoch": self.early_stopping.best_epoch,
            "best_val_loss": self.early_stopping.best_loss,
            "history": self.history
        }, checkpoint_path)
        logger.info(f"Model saved to {checkpoint_path} (Trained in {total_training_time:.2f}s across {self.history['stopped_epoch']} epochs).")

        return self.history
