"""
Convolutional Neural Network (CNN) for Geometric Road Sign Symbol Classification.

Description:
    Implements an object-oriented 2D Convolutional Neural Network (CNN) in PyTorch
    trained via mini-batch Gradient Descent (Adam) with Cross-Entropy loss. Classifies
    synthetic 16x16 grayscale symbol images into three road sign shapes.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt


@dataclass
class CNNConfig:
    """Hyperparameters and image settings for the CNN classifier."""
    num_samples: int = 900
    image_size: int = 16
    num_classes: int = 3
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    batch_size: int = 32
    learning_rate: float = 0.002
    weight_decay: float = 1e-4
    num_epochs: int = 30
    random_seed: int = 77
    output_dir: str = "outputs"


class SymbolImageDatasetGenerator:
    """
    Generates a synthetic 16x16 grayscale image dataset of three geometric symbols.

    Feature Variables (X, shape: [num_samples, 1, 16, 16]):
        - Single-channel 16x16 pixel intensity matrices normalised in [0.0, 1.0],
          with random positional offsets, thickness variations, and Gaussian sensor noise:
            * Class 0 (Horizontal Bar): A horizontal line representing a 'No Entry' bar.
            * Class 1 (Plus Cross): Intersecting vertical and horizontal bars ('Crossroads').
            * Class 2 (Hollow Ring): A circular outline representing a 'Roundabout' sign.

    Target Variable (y, shape: [num_samples]):
        - symbol_class: Integer class index {0: Horizontal Bar, 1: Plus Cross, 2: Hollow Ring}.
    """

    CLASS_NAMES: List[str] = ["Horizontal Bar", "Plus Cross", "Hollow Ring"]

    def __init__(self, num_samples: int, image_size: int = 16, seed: int = 77) -> None:
        self.num_samples = num_samples
        self.image_size = image_size
        self.seed = seed

    def _draw_horizontal_bar(self, rng: np.random.Generator) -> np.ndarray:
        """Creates a 16x16 image containing a shifted horizontal bar."""
        img = np.zeros((self.image_size, self.image_size), dtype=np.float32)
        row_centre = int(rng.integers(5, 11))
        col_start = int(rng.integers(2, 5))
        col_end = int(rng.integers(11, 15))
        img[row_centre - 1 : row_centre + 2, col_start:col_end] = 0.90
        return img

    def _draw_plus_cross(self, rng: np.random.Generator) -> np.ndarray:
        """Creates a 16x16 image containing a shifted '+' cross symbol."""
        img = np.zeros((self.image_size, self.image_size), dtype=np.float32)
        row_centre = int(rng.integers(6, 10))
        col_centre = int(rng.integers(6, 10))
        arm_len = int(rng.integers(4, 6))

        r_min, r_max = max(1, row_centre - arm_len), min(self.image_size - 1, row_centre + arm_len + 1)
        c_min, c_max = max(1, col_centre - arm_len), min(self.image_size - 1, col_centre + arm_len + 1)

        img[row_centre - 1 : row_centre + 1, c_min:c_max] = 0.90
        img[r_min:r_max, col_centre - 1 : col_centre + 1] = 0.90
        return img

    def _draw_hollow_ring(self, rng: np.random.Generator) -> np.ndarray:
        """Creates a 16x16 image containing a shifted hollow ring."""
        coords = np.arange(self.image_size, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(coords, coords)
        cx = float(rng.uniform(6.0, 9.5))
        cy = float(rng.uniform(6.0, 9.5))
        radius = float(rng.uniform(3.8, 5.0))

        dist = np.sqrt((grid_x - cx) ** 2 + (grid_y - cy) ** 2)
        img = np.where(np.abs(dist - radius) <= 1.1, 0.90, 0.0).astype(np.float32)
        return img

    def generate(self) -> Tuple[np.ndarray, np.ndarray]:
        """Generates synthetic image tensor X (N, 1, 16, 16) and class labels y (N,)."""
        rng = np.random.default_rng(self.seed)
        images = np.zeros((self.num_samples, 1, self.image_size, self.image_size), dtype=np.float32)
        labels = np.zeros(self.num_samples, dtype=np.int64)

        for idx in range(self.num_samples):
            cls = idx % 3
            labels[idx] = cls
            if cls == 0:
                img = self._draw_horizontal_bar(rng)
            elif cls == 1:
                img = self._draw_plus_cross(rng)
            else:
                img = self._draw_hollow_ring(rng)

            noise = rng.normal(loc=0.05, scale=0.10, size=img.shape)
            images[idx, 0] = np.clip(img + noise, 0.0, 1.0)

        return images, labels


class SymbolCNN(nn.Module):
    """
    2D Convolutional Neural Network for spatial symbol classification.

    Architecture:
        - Conv Block 1: Conv2d(1 -> 8, kernel=3, padding=1) + ReLU + MaxPool2d(2) -> 8x8
        - Conv Block 2: Conv2d(8 -> 16, kernel=3, padding=1) + ReLU + MaxPool2d(2) -> 4x4
        - Classifier Head: Flatten -> Linear(16 * 4 * 4 -> 32) + ReLU -> Linear(32 -> 3)
    """

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 16x16 -> 8x8
            nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 8x8 -> 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Computes forward convolutional feature maps and class logits."""
        return self.classifier(self.features(x))


class CNNTrainer:
    """Manages CNN training, validation tracking, testing, and diagnostic plots."""

    def __init__(self, model: SymbolCNN, config: CNNConfig) -> None:
        self.model = model
        self.config = config
        self.criterion = nn.CrossEntropyLoss()
        self.optimiser = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
        }

    def train(
        self,
        train_loader: DataLoader,
        x_val: torch.Tensor,
        y_val: torch.Tensor,
    ) -> None:
        """Trains the CNN via mini-batch Gradient Descent across epochs."""
        for _ in range(self.config.num_epochs):
            self.model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            for batch_x, batch_y in train_loader:
                self.optimiser.zero_grad()
                logits = self.model(batch_x)
                loss = self.criterion(logits, batch_y)
                loss.backward()
                self.optimiser.step()

                running_loss += float(loss.item()) * batch_x.size(0)
                preds = torch.argmax(logits, dim=1)
                correct += int((preds == batch_y).sum().item())
                total += batch_x.size(0)

            epoch_train_loss = running_loss / total
            epoch_train_acc = correct / total

            self.model.eval()
            with torch.no_grad():
                val_logits = self.model(x_val)
                val_loss = float(self.criterion(val_logits, y_val).item())
                val_preds = torch.argmax(val_logits, dim=1)
                val_acc = float((val_preds == y_val).float().mean().item())

            self.history["train_loss"].append(epoch_train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_acc"].append(epoch_train_acc)
            self.history["val_acc"].append(val_acc)

    def evaluate(self, x_test: torch.Tensor, y_test: torch.Tensor) -> Tuple[Dict[str, float], np.ndarray]:
        """Computes test Cross-Entropy loss, accuracy, macro-F1, and confusion matrix."""
        self.model.eval()
        with torch.no_grad():
            logits = self.model(x_test)
            test_loss = float(self.criterion(logits, y_test).item())
            preds = torch.argmax(logits, dim=1).numpy()
            targets = y_test.numpy()

        num_classes = self.config.num_classes
        conf_matrix = np.zeros((num_classes, num_classes), dtype=int)
        for t, p in zip(targets, preds):
            conf_matrix[t, p] += 1

        accuracy = float(np.mean(preds == targets))
        f1_scores = []
        for cls in range(num_classes):
            tp = conf_matrix[cls, cls]
            fp = np.sum(conf_matrix[:, cls]) - tp
            fn = np.sum(conf_matrix[cls, :]) - tp
            prec = tp / (tp + fp + 1e-8)
            rec = tp / (tp + fn + 1e-8)
            f1_scores.append(2 * prec * rec / (prec + rec + 1e-8))

        metrics = {
            "ce_loss": test_loss,
            "accuracy": accuracy,
            "macro_f1": float(np.mean(f1_scores)),
        }
        return metrics, conf_matrix

    def plot_diagnostics(
        self,
        conf_matrix: np.ndarray,
        class_names: List[str],
        sample_images: np.ndarray,
    ) -> str:
        """Plots loss convergence curve, confusion matrix, and sample symbol montage."""
        os.makedirs(self.config.output_dir, exist_ok=True)
        save_path = os.path.join(self.config.output_dir, "cnn_classifier_results.png")

        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))

        epochs = range(1, self.config.num_epochs + 1)
        axes[0].plot(epochs, self.history["train_loss"], label="Training CE Loss", linewidth=2)
        axes[0].plot(epochs, self.history["val_loss"], label="Validation CE Loss", linestyle="--", linewidth=2)
        axes[0].set_title("CNN: Training & Validation Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Cross-Entropy Loss")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        im = axes[1].imshow(conf_matrix, cmap="Greens")
        axes[1].set_title("Test Set Confusion Matrix")
        ticks = np.arange(len(class_names))
        axes[1].set_xticks(ticks)
        axes[1].set_yticks(ticks)
        axes[1].set_xticklabels(class_names, rotation=15, ha="right")
        axes[1].set_yticklabels(class_names)
        axes[1].set_xlabel("Predicted Symbol")
        axes[1].set_ylabel("Actual Symbol")

        for row in range(len(class_names)):
            for col in range(len(class_names)):
                axes[1].text(
                    col,
                    row,
                    str(conf_matrix[row, col]),
                    ha="center",
                    va="center",
                    color="white" if conf_matrix[row, col] > conf_matrix.max() / 2 else "black",
                    fontsize=12,
                    fontweight="bold",
                )
        fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        montage = np.hstack([sample_images[i, 0] for i in range(3)])
        axes[2].imshow(montage, cmap="viridis")
        axes[2].set_title("Synthetic Examples: Bar | Cross | Ring")
        axes[2].axis("off")

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close(fig)
        return save_path


def split_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Randomly partitions image tensors into train, validation, and test subsets."""
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(images))
    n_train = int(len(images) * train_ratio)
    n_val = int(len(images) * val_ratio)

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    return (
        images[train_idx],
        labels[train_idx],
        images[val_idx],
        labels[val_idx],
        images[test_idx],
        labels[test_idx],
    )


def main() -> None:
    """Runs the complete Convolutional Neural Network classification pipeline."""
    config = CNNConfig()
    torch.manual_seed(config.random_seed)

    # 1. Generate synthetic 16x16 geometric symbol dataset
    generator = SymbolImageDatasetGenerator(
        num_samples=config.num_samples,
        image_size=config.image_size,
        seed=config.random_seed,
    )
    x_raw, y_raw = generator.generate()

    # 2. Partition into train, validation, and test splits
    x_train_np, y_train_np, x_val_np, y_val_np, x_test_np, y_test_np = split_dataset(
        x_raw, y_raw, config.train_ratio, config.val_ratio, config.random_seed
    )

    x_train = torch.tensor(x_train_np, dtype=torch.float32)
    y_train = torch.tensor(y_train_np, dtype=torch.long)
    x_val = torch.tensor(x_val_np, dtype=torch.float32)
    y_val = torch.tensor(y_val_np, dtype=torch.long)
    x_test = torch.tensor(x_test_np, dtype=torch.float32)
    y_test = torch.tensor(y_test_np, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=config.batch_size, shuffle=True)

    # 3. Initialise CNN model, Cross-Entropy cost function, and trainer
    model = SymbolCNN(num_classes=config.num_classes)
    trainer = CNNTrainer(model=model, config=config)
    trainer.train(train_loader, x_val, y_val)

    # 4. Evaluate on unseen test images and export plots
    metrics, conf_matrix = trainer.evaluate(x_test, y_test)
    plot_file = trainer.plot_diagnostics(conf_matrix, generator.CLASS_NAMES, x_raw[:3])

    print("=== Convolutional Neural Network: Geometric Symbol Classification ===")
    print(f"Final Training CE Loss  : {trainer.history['train_loss'][-1]:.4f}")
    print(f"Final Validation CE Loss: {trainer.history['val_loss'][-1]:.4f}")
    print(f"Test CE Loss            : {metrics['ce_loss']:.4f}")
    print(f"Test Accuracy           : {metrics['accuracy'] * 100:.2f}%")
    print(f"Test Macro F1 Score     : {metrics['macro_f1']:.4f}")
    print("Confusion Matrix:")
    print(conf_matrix)
    print(f"Diagnostic plot saved to: {plot_file}")


if __name__ == "__main__":
    main()