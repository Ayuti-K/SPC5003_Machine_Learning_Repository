"""
Logistic Regression Model for Commuter Cycling Decision Classification.

Description:
    Implements an object-oriented binary Logistic Regression classifier in PyTorch
    trained via Gradient Descent with Binary Cross-Entropy (BCE) loss. Predicts
    whether a commuter cycles to work or takes public transport based on weather
    and route conditions.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


@dataclass
class LogisticRegressionConfig:
    """Hyperparameters and dataset settings for Logistic Regression."""
    num_samples: int = 700
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    learning_rate: float = 0.15
    num_epochs: int = 350
    decision_threshold: float = 0.50
    random_seed: int = 101
    output_dir: str = "outputs"


class CommuterCycleDatasetGenerator:
    """
    Generates a synthetic binary classification dataset for commuter travel mode choice.

    Feature Variables (X, shape: [num_samples, 4]):
        - Feature 0 (distance_km): One-way commute distance in kilometres [1.0, 18.0].
          Longer distances reduce the likelihood of cycling.
        - Feature 1 (rainfall_mm): Expected rainfall during commute in millimetres [0.0, 12.0].
          Heavier rain strongly discourages cycling.
        - Feature 2 (wind_speed_kmh): Ambient wind speed in km/h [2.0, 35.0].
          Stronger winds make cycling more strenuous.
        - Feature 3 (has_cycle_lane): Binary indicator {0.0: Shared road, 1.0: Dedicated cycle lane}.
          Protected cycle lanes substantially encourage cycling.

    Target Variable (y, shape: [num_samples, 1]):
        - chose_bicycle: Binary label {0: Public Transport, 1: Cycled to Work}.
    """

    def __init__(self, num_samples: int, seed: int = 101) -> None:
        self.num_samples = num_samples
        self.seed = seed

    def generate(self) -> Tuple[np.ndarray, np.ndarray]:
        """Creates synthetic feature matrix X and binary target vector y."""
        rng = np.random.default_rng(self.seed)

        distance_km = rng.uniform(1.0, 18.0, size=self.num_samples)
        rainfall_mm = rng.uniform(0.0, 12.0, size=self.num_samples)
        wind_speed_kmh = rng.uniform(2.0, 35.0, size=self.num_samples)
        has_cycle_lane = rng.integers(0, 2, size=self.num_samples).astype(np.float32)

        features = np.column_stack([
            distance_km,
            rainfall_mm,
            wind_speed_kmh,
            has_cycle_lane,
        ])

        # Ground-truth log-odds score + stochastic commuter preference noise
        logits = (
            4.20
            - 0.36 * distance_km
            - 0.55 * rainfall_mm
            - 0.09 * wind_speed_kmh
            + 2.35 * has_cycle_lane
            + rng.normal(0.0, 0.55, size=self.num_samples)
        )
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        labels = (probabilities >= 0.5).astype(np.float32).reshape(-1, 1)

        return features.astype(np.float32), labels


class StandardScaler:
    """Z-score normaliser fitted strictly on training features."""

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, x_train: np.ndarray) -> None:
        self.mean = np.mean(x_train, axis=0, keepdims=True)
        self.std = np.std(x_train, axis=0, keepdims=True) + 1e-8

    def transform(self, x_data: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("StandardScaler must be fitted before calling transform.")
        return (x_data - self.mean) / self.std


class LogisticRegressionModel(nn.Module):
    """Binary Logistic Regression classifier outputting raw log-odds."""

    def __init__(self, num_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features=num_features, out_features=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Computes linear log-odds z = XW + b."""
        return self.linear(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Applies sigmoid activation to return cycling probabilities."""
        return torch.sigmoid(self.forward(x))


class LogisticRegressionTrainer:
    """Trains, validates, tests, and visualises Logistic Regression convergence."""

    def __init__(self, model: LogisticRegressionModel, config: LogisticRegressionConfig) -> None:
        self.model = model
        self.config = config
        self.criterion = nn.BCEWithLogitsLoss()  # Binary Cross-Entropy cost function
        self.optimiser = torch.optim.SGD(self.model.parameters(), lr=self.config.learning_rate)
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
        }

    def _compute_accuracy(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """Computes classification accuracy at the decision threshold."""
        probs = self.model.predict_proba(x)
        preds = (probs >= self.config.decision_threshold).float()
        return float((preds == y).float().mean().item())

    def train(
        self,
        x_train: torch.Tensor,
        y_train: torch.Tensor,
        x_val: torch.Tensor,
        y_val: torch.Tensor,
    ) -> None:
        """Optimises weights via full-batch Gradient Descent across epochs."""
        for _ in range(self.config.num_epochs):
            self.model.train()
            self.optimiser.zero_grad()

            logits = self.model(x_train)
            loss = self.criterion(logits, y_train)
            loss.backward()
            self.optimiser.step()

            self.model.eval()
            with torch.no_grad():
                val_logits = self.model(x_val)
                val_loss = self.criterion(val_logits, y_val)
                train_acc = self._compute_accuracy(x_train, y_train)
                val_acc = self._compute_accuracy(x_val, y_val)

            self.history["train_loss"].append(float(loss.item()))
            self.history["val_loss"].append(float(val_loss.item()))
            self.history["train_acc"].append(train_acc)
            self.history["val_acc"].append(val_acc)

    def evaluate(self, x_test: torch.Tensor, y_test: torch.Tensor) -> Tuple[Dict[str, float], np.ndarray]:
        """Computes test BCE loss, accuracy, precision, recall, F1, and confusion matrix."""
        self.model.eval()
        with torch.no_grad():
            logits = self.model(x_test)
            test_loss = float(self.criterion(logits, y_test).item())
            probs = torch.sigmoid(logits).numpy().flatten()
            preds = (probs >= self.config.decision_threshold).astype(int)
            targets = y_test.numpy().flatten().astype(int)

        tp = int(np.sum((preds == 1) & (targets == 1)))
        tn = int(np.sum((preds == 0) & (targets == 0)))
        fp = int(np.sum((preds == 1) & (targets == 0)))
        fn = int(np.sum((preds == 0) & (targets == 1)))

        accuracy = (tp + tn) / len(targets)
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1_score = 2 * precision * recall / (precision + recall + 1e-8)
        conf_matrix = np.array([[tn, fp], [fn, tp]], dtype=int)

        metrics = {
            "bce_loss": test_loss,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1_score,
        }
        return metrics, conf_matrix

    def plot_diagnostics(self, conf_matrix: np.ndarray) -> str:
        """Plots BCE loss curves and test confusion matrix."""
        os.makedirs(self.config.output_dir, exist_ok=True)
        save_path = os.path.join(self.config.output_dir, "logistic_regression_results.png")

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

        epochs = range(1, self.config.num_epochs + 1)
        axes[0].plot(epochs, self.history["train_loss"], label="Training BCE Loss", linewidth=2)
        axes[0].plot(epochs, self.history["val_loss"], label="Validation BCE Loss", linestyle="--", linewidth=2)
        axes[0].set_title("Logistic Regression: Training & Validation BCE Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Binary Cross-Entropy Loss")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        im = axes[1].imshow(conf_matrix, cmap="Blues")
        axes[1].set_title("Test Set Confusion Matrix")
        axes[1].set_xticks([0, 1])
        axes[1].set_yticks([0, 1])
        axes[1].set_xticklabels(["Public Transport (0)", "Cycled (1)"])
        axes[1].set_yticklabels(["Public Transport (0)", "Cycled (1)"])
        axes[1].set_xlabel("Predicted Choice")
        axes[1].set_ylabel("Actual Choice")

        for row in range(2):
            for col in range(2):
                axes[1].text(
                    col,
                    row,
                    str(conf_matrix[row, col]),
                    ha="center",
                    va="center",
                    color="white" if conf_matrix[row, col] > conf_matrix.max() / 2 else "black",
                    fontsize=13,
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
    """Randomly splits features and labels into train, validation, and test subsets."""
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
    """Runs the complete Logistic Regression classification workflow."""
    config = LogisticRegressionConfig()
    torch.manual_seed(config.random_seed)

    # 1. Generate synthetic commuter cycling dataset
    generator = CommuterCycleDatasetGenerator(num_samples=config.num_samples, seed=config.random_seed)
    x_raw, y_raw = generator.generate()

    # 2. Split and standardise features
    x_train_raw, y_train_np, x_val_raw, y_val_np, x_test_raw, y_test_np = split_dataset(
        x_raw, y_raw, config.train_ratio, config.val_ratio, config.random_seed
    )
    scaler = StandardScaler()
    scaler.fit(x_train_raw)

    x_train = torch.tensor(scaler.transform(x_train_raw), dtype=torch.float32)
    y_train = torch.tensor(y_train_np, dtype=torch.float32)
    x_val = torch.tensor(scaler.transform(x_val_raw), dtype=torch.float32)
    y_val = torch.tensor(y_val_np, dtype=torch.float32)
    x_test = torch.tensor(scaler.transform(x_test_raw), dtype=torch.float32)
    y_test = torch.tensor(y_test_np, dtype=torch.float32)

    # 3. Initialise model, BCE cost function, and Gradient Descent trainer
    model = LogisticRegressionModel(num_features=x_train.shape[1])
    trainer = LogisticRegressionTrainer(model=model, config=config)
    trainer.train(x_train, y_train, x_val, y_val)

    # 4. Evaluate on test set and export plots
    metrics, conf_matrix = trainer.evaluate(x_test, y_test)
    plot_file = trainer.plot_diagnostics(conf_matrix)

    print("=== Logistic Regression: Commuter Cycling Decision Classification ===")
    print(f"Final Training BCE Loss  : {trainer.history['train_loss'][-1]:.4f}")
    print(f"Final Validation BCE Loss: {trainer.history['val_loss'][-1]:.4f}")
    print(f"Test BCE Loss            : {metrics['bce_loss']:.4f}")
    print(f"Test Accuracy            : {metrics['accuracy'] * 100:.2f}%")
    print(f"Test Precision           : {metrics['precision']:.4f}")
    print(f"Test Recall              : {metrics['recall']:.4f}")
    print(f"Test F1 Score            : {metrics['f1']:.4f}")
    print("Confusion Matrix:")
    print(conf_matrix)
    print(f"Diagnostic plot saved to : {plot_file}")


if __name__ == "__main__":
    main()