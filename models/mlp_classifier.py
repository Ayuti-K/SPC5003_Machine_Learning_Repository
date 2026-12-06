"""
Multi-Layer Perceptron (MLP) Classifier for Smartwatch Fitness Activity Recognition.

Description:
    Implements an object-oriented Multi-Layer Perceptron (MLP) with ReLU hidden
    layers in PyTorch, trained via mini-batch Gradient Descent (Adam) with
    Cross-Entropy loss to classify three everyday physical activities.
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
class MLPConfig:
    """Hyperparameters and dataset settings for the MLP classifier."""
    num_samples: int = 900
    num_classes: int = 3
    hidden_dims: Tuple[int, int] = (32, 16)
    dropout_rate: float = 0.10
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    batch_size: int = 32
    learning_rate: float = 0.008
    weight_decay: float = 1e-4
    num_epochs: int = 100
    random_seed: int = 2026
    output_dir: str = "outputs"


class FitnessActivityDatasetGenerator:
    """
    Generates a non-linear 3-class synthetic dataset of smartwatch sensor readings.

    Feature Variables (X, shape: [num_samples, 4]):
        - Feature 0 (heart_rate_bpm): Average heart rate in beats per minute [55, 185].
          Increases with cardiovascular exertion.
        - Feature 1 (step_cadence_spm): Step frequency in steps per minute [0, 180].
          Zero when seated; ~115 spm when walking; ~160 spm when running.
        - Feature 2 (wrist_accel_std): Standard deviation of wrist accelerometer [0.02, 1.80 g].
          Captures arm swing intensity.
        - Feature 3 (breathing_rate_bpm): Estimated respiratory rate per minute [12, 42].
          Rises sharply during anaerobic exercise.

    Target Variable (y, shape: [num_samples]):
        - activity_class: Integer class label:
            0 -> Desk Work / Resting
            1 -> Brisk Walking
            2 -> Interval Running
    """

    CLASS_NAMES: List[str] = ["Desk Work", "Brisk Walking", "Interval Running"]

    def __init__(self, num_samples: int, seed: int = 2026) -> None:
        self.num_samples = num_samples
        self.seed = seed

    def generate(self) -> Tuple[np.ndarray, np.ndarray]:
        """Creates non-linearly separable multi-class sensor features X and labels y."""
        rng = np.random.default_rng(self.seed)
        samples_per_class = self.num_samples // 3

        # Class 0: Desk Work / Resting (low cadence, low wrist movement)
        c0_hr = rng.normal(68.0, 7.0, size=samples_per_class)
        c0_cadence = np.abs(rng.normal(4.0, 4.0, size=samples_per_class))
        c0_accel = np.abs(rng.normal(0.08, 0.04, size=samples_per_class))
        c0_breath = rng.normal(14.5, 1.8, size=samples_per_class)
        x0 = np.column_stack([c0_hr, c0_cadence, c0_accel, c0_breath])
        y0 = np.zeros(samples_per_class, dtype=np.int64)

        # Class 1: Brisk Walking (curved pace-heart-rate relationship across terrain inclines)
        incline_phase = rng.uniform(-np.pi, np.pi, size=samples_per_class)
        c1_hr = 108.0 + 14.0 * np.sin(incline_phase) + rng.normal(0.0, 4.5, size=samples_per_class)
        c1_cadence = 115.0 + 18.0 * np.cos(incline_phase) + rng.normal(0.0, 5.0, size=samples_per_class)
        c1_accel = np.clip(rng.normal(0.55, 0.12, size=samples_per_class), 0.20, 0.95)
        c1_breath = rng.normal(22.0, 2.5, size=samples_per_class)
        x1 = np.column_stack([c1_hr, c1_cadence, c1_accel, c1_breath])
        y1 = np.ones(samples_per_class, dtype=np.int64)

        # Class 2: Interval Running (high heart rate, high cadence, high acceleration)
        rem = self.num_samples - 2 * samples_per_class
        c2_hr = rng.normal(158.0, 11.0, size=rem)
        c2_cadence = rng.normal(162.0, 10.0, size=rem)
        c2_accel = np.clip(rng.normal(1.28, 0.22, size=rem), 0.75, 1.85)
        c2_breath = rng.normal(34.0, 3.5, size=rem)
        x2 = np.column_stack([c2_hr, c2_cadence, c2_accel, c2_breath])
        y2 = np.full(rem, 2, dtype=np.int64)

        features = np.vstack([x0, x1, x2]).astype(np.float32)
        labels = np.concatenate([y0, y1, y2])
        return features, labels


class StandardScaler:
    """Feature-wise Z-score normaliser fitted strictly on training samples."""

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, x_train: np.ndarray) -> None:
        self.mean = np.mean(x_train, axis=0, keepdims=True)
        self.std = np.std(x_train, axis=0, keepdims=True) + 1e-8

    def transform(self, x_data: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("StandardScaler must be fitted before transform.")
        return (x_data - self.mean) / self.std


class ActivityMLPClassifier(nn.Module):
    """Feed-forward Multi-Layer Perceptron with ReLU hidden layers."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Tuple[int, int],
        num_classes: int,
        dropout_rate: float = 0.10,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Computes unnormalised class logits."""
        return self.network(x)


class MLPTrainer:
    """Manages mini-batch Gradient Descent training, validation, testing, and plots."""

    def __init__(self, model: ActivityMLPClassifier, config: MLPConfig) -> None:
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
        """Trains the MLP using mini-batch gradient descent with validation tracking."""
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
        """Evaluates test Cross-Entropy loss, accuracy, macro-F1, and confusion matrix."""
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
        f1_per_class = []
        for cls in range(num_classes):
            tp = conf_matrix[cls, cls]
            fp = np.sum(conf_matrix[:, cls]) - tp
            fn = np.sum(conf_matrix[cls, :]) - tp
            prec = tp / (tp + fp + 1e-8)
            rec = tp / (tp + fn + 1e-8)
            f1_per_class.append(2 * prec * rec / (prec + rec + 1e-8))

        metrics = {
            "ce_loss": test_loss,
            "accuracy": accuracy,
            "macro_f1": float(np.mean(f1_per_class)),
        }
        return metrics, conf_matrix

    def plot_diagnostics(self, conf_matrix: np.ndarray, class_names: List[str]) -> str:
        """Plots training/validation loss convergence and test confusion matrix."""
        os.makedirs(self.config.output_dir, exist_ok=True)
        save_path = os.path.join(self.config.output_dir, "mlp_classifier_results.png")

        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

        epochs = range(1, self.config.num_epochs + 1)
        axes[0].plot(epochs, self.history["train_loss"], label="Training CE Loss", linewidth=2)
        axes[0].plot(epochs, self.history["val_loss"], label="Validation CE Loss", linestyle="--", linewidth=2)
        axes[0].set_title("MLP Classifier: Training & Validation Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Cross-Entropy Loss")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        im = axes[1].imshow(conf_matrix, cmap="Purples")
        axes[1].set_title("Test Set Confusion Matrix (3 Activities)")
        ticks = np.arange(len(class_names))
        axes[1].set_xticks(ticks)
        axes[1].set_yticks(ticks)
        axes[1].set_xticklabels(class_names, rotation=15, ha="right")
        axes[1].set_yticklabels(class_names)
        axes[1].set_xlabel("Predicted Activity")
        axes[1].set_ylabel("Actual Activity")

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

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close(fig)
        return save_path


def split_dataset(
    features: np.ndarray,
    targets: np.ndarray,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Randomly partitions data into training, validation, and test sets."""
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(features))
    n_train = int(len(features) * train_ratio)
    n_val = int(len(features) * val_ratio)

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    return (
        features[train_idx],
        targets[train_idx],
        features[val_idx],
        targets[val_idx],
        features[test_idx],
        targets[test_idx],
    )


def main() -> None:
    """Runs the complete Multi-Layer Perceptron classification pipeline."""
    config = MLPConfig()
    torch.manual_seed(config.random_seed)

    # 1. Generate synthetic smartwatch fitness dataset
    generator = FitnessActivityDatasetGenerator(num_samples=config.num_samples, seed=config.random_seed)
    x_raw, y_raw = generator.generate()

    # 2. Split and standardise features
    x_train_raw, y_train_np, x_val_raw, y_val_np, x_test_raw, y_test_np = split_dataset(
        x_raw, y_raw, config.train_ratio, config.val_ratio, config.random_seed
    )
    scaler = StandardScaler()
    scaler.fit(x_train_raw)

    x_train = torch.tensor(scaler.transform(x_train_raw), dtype=torch.float32)
    y_train = torch.tensor(y_train_np, dtype=torch.long)
    x_val = torch.tensor(scaler.transform(x_val_raw), dtype=torch.float32)
    y_val = torch.tensor(y_val_np, dtype=torch.long)
    x_test = torch.tensor(scaler.transform(x_test_raw), dtype=torch.float32)
    y_test = torch.tensor(y_test_np, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=config.batch_size, shuffle=True)

    # 3. Initialise MLP architecture, cost function, and trainer
    model = ActivityMLPClassifier(
        input_dim=x_train.shape[1],
        hidden_dims=config.hidden_dims,
        num_classes=config.num_classes,
        dropout_rate=config.dropout_rate,
    )
    trainer = MLPTrainer(model=model, config=config)
    trainer.train(train_loader, x_val, y_val)

    # 4. Evaluate on unseen test samples and export plots
    metrics, conf_matrix = trainer.evaluate(x_test, y_test)
    plot_file = trainer.plot_diagnostics(conf_matrix, generator.CLASS_NAMES)

    print("=== Multi-Layer Perceptron: Smartwatch Activity Recognition ===")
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