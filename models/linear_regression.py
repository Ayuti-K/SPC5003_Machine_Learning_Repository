"""
Linear Regression Model for Coffee Shop Daily Revenue Prediction.

Description:
    Implements an object-oriented Linear Regression model in PyTorch trained via
    Gradient Descent with Mean Squared Error (MSE) loss. Predicts continuous daily
    revenue (£) for an independent coffee shop from four synthetic operational features.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


@dataclass
class LinearRegressionConfig:
    """Hyperparameters and dataset settings for Linear Regression."""
    num_samples: int = 600
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    learning_rate: float = 0.05
    num_epochs: int = 300
    random_seed: int = 42
    output_dir: str = "outputs"


class CoffeeShopDatasetGenerator:
    """
    Generates a synthetic dataset modelling daily coffee shop revenue (£).

    Feature Variables (X, shape: [num_samples, 4]):
        - Feature 0 (footfall_count): Number of passers-by entering the street [80, 450].
          Higher footfall increases drink and pastry sales linearly.
        - Feature 1 (temperature_c): Afternoon outdoor temperature in Celsius [2.0, 28.0].
          Warmer weather slightly boosts iced beverage sales.
        - Feature 2 (promo_discount_pct): Promotional voucher discount percentage [0.0, 25.0].
          Discounts attract extra volume but slightly reduce net margin per order.
        - Feature 3 (is_weekend): Binary indicator {0.0: Weekday, 1.0: Weekend}.
          Weekends bring higher average group spend.

    Target Variable (y, shape: [num_samples, 1]):
        - daily_revenue_gbp: Total daily till takings in GBP (£, continuous).
    """

    def __init__(self, num_samples: int, seed: int = 42) -> None:
        self.num_samples = num_samples
        self.seed = seed

    def generate(self) -> Tuple[np.ndarray, np.ndarray]:
        """Creates synthetic feature matrix X and continuous revenue target y."""
        rng = np.random.default_rng(self.seed)

        footfall_count = rng.uniform(80.0, 450.0, size=self.num_samples)
        temperature_c = rng.uniform(2.0, 28.0, size=self.num_samples)
        promo_discount_pct = rng.uniform(0.0, 25.0, size=self.num_samples)
        is_weekend = rng.integers(0, 2, size=self.num_samples).astype(np.float32)

        features = np.column_stack([
            footfall_count,
            temperature_c,
            promo_discount_pct,
            is_weekend,
        ])

        # Ground-truth linear equation (£) + random daily till noise
        base_revenue = 180.0
        w_footfall = 3.20       # £3.20 expected revenue per passer-by
        w_temp = 4.50           # £4.50 per degree Celsius warmer
        w_discount = -2.10      # -£2.10 per percentage point of discount given
        w_weekend = 145.00      # +£145.00 uplift on Saturdays/Sundays
        noise = rng.normal(loc=0.0, scale=22.0, size=self.num_samples)

        daily_revenue_gbp = (
            base_revenue
            + w_footfall * footfall_count
            + w_temp * temperature_c
            + w_discount * promo_discount_pct
            + w_weekend * is_weekend
            + noise
        ).reshape(-1, 1)

        return features.astype(np.float32), daily_revenue_gbp.astype(np.float32)


class StandardScaler:
    """Z-score normaliser fitted strictly on training data to prevent data leakage."""

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, x_train: np.ndarray) -> None:
        """Calculates column-wise mean and standard deviation on training samples."""
        self.mean = np.mean(x_train, axis=0, keepdims=True)
        self.std = np.std(x_train, axis=0, keepdims=True) + 1e-8

    def transform(self, x_data: np.ndarray) -> np.ndarray:
        """Applies stored training statistics to standardise any split."""
        if self.mean is None or self.std is None:
            raise RuntimeError("StandardScaler must be fitted before calling transform.")
        return (x_data - self.mean) / self.std


class LinearRegressionModel(nn.Module):
    """Linear Regression hypothesis: y_hat = XW + b."""

    def __init__(self, num_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features=num_features, out_features=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Computes linear prediction."""
        return self.linear(x)


class LinearRegressionTrainer:
    """Handles Gradient Descent training, validation tracking, evaluation, and plots."""

    def __init__(self, model: LinearRegressionModel, config: LinearRegressionConfig) -> None:
        self.model = model
        self.config = config
        self.criterion = nn.MSELoss()  # Mean Squared Error cost function
        self.optimiser = torch.optim.SGD(self.model.parameters(), lr=self.config.learning_rate)
        self.history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}

    def train(
        self,
        x_train: torch.Tensor,
        y_train: torch.Tensor,
        x_val: torch.Tensor,
        y_val: torch.Tensor,
    ) -> None:
        """Optimises model weights using full-batch Gradient Descent."""
        for _ in range(self.config.num_epochs):
            self.model.train()
            self.optimiser.zero_grad()

            predictions = self.model(x_train)
            loss = self.criterion(predictions, y_train)
            loss.backward()
            self.optimiser.step()

            self.model.eval()
            with torch.no_grad():
                val_predictions = self.model(x_val)
                val_loss = self.criterion(val_predictions, y_val)

            self.history["train_loss"].append(float(loss.item()))
            self.history["val_loss"].append(float(val_loss.item()))

    def evaluate(self, x_test: torch.Tensor, y_test: torch.Tensor) -> Dict[str, float]:
        """Computes MSE, RMSE, MAE, and R-squared on unseen test samples."""
        self.model.eval()
        with torch.no_grad():
            preds = self.model(x_test)
            mse = float(self.criterion(preds, y_test).item())
            rmse = float(np.sqrt(mse))
            mae = float(torch.mean(torch.abs(preds - y_test)).item())
            ss_res = float(torch.sum((y_test - preds) ** 2).item())
            ss_tot = float(torch.sum((y_test - torch.mean(y_test)) ** 2).item())
            r2_score = 1.0 - (ss_res / ss_tot)

        return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2_score}

    def plot_diagnostics(self, x_test: torch.Tensor, y_test: torch.Tensor) -> str:
        """Saves training/validation loss curves and test predicted vs actual scatter plot."""
        os.makedirs(self.config.output_dir, exist_ok=True)
        save_path = os.path.join(self.config.output_dir, "linear_regression_results.png")

        self.model.eval()
        with torch.no_grad():
            preds = self.model(x_test).numpy().flatten()
        actuals = y_test.numpy().flatten()

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

        # Subplot 1: Loss Convergence Curve
        epochs = range(1, self.config.num_epochs + 1)
        axes[0].plot(epochs, self.history["train_loss"], label="Training MSE Loss", linewidth=2)
        axes[0].plot(epochs, self.history["val_loss"], label="Validation MSE Loss", linestyle="--", linewidth=2)
        axes[0].set_title("Linear Regression: Training & Validation Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Mean Squared Error (£²)")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Subplot 2: Predicted vs Actual Revenue
        axes[1].scatter(actuals, preds, alpha=0.65, edgecolors="k", linewidths=0.4, label="Test Days")
        min_val, max_val = min(actuals.min(), preds.min()), max(actuals.max(), preds.max())
        axes[1].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.8, label="Ideal Fit (y = x)")
        axes[1].set_title("Test Set: Predicted vs Actual Daily Revenue")
        axes[1].set_xlabel("Actual Revenue (£)")
        axes[1].set_ylabel("Predicted Revenue (£)")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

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
    """Randomly partitions data into train, validation, and test splits."""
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
    """Runs the complete Linear Regression workflow."""
    config = LinearRegressionConfig()
    torch.manual_seed(config.random_seed)

    # 1. Generate synthetic coffee shop dataset
    generator = CoffeeShopDatasetGenerator(num_samples=config.num_samples, seed=config.random_seed)
    x_raw, y_raw = generator.generate()

    # 2. Split into train, validation, and test sets and standardise features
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

    # 3. Initialise model, MSE cost function, and trainer
    model = LinearRegressionModel(num_features=x_train.shape[1])
    trainer = LinearRegressionTrainer(model=model, config=config)
    trainer.train(x_train, y_train, x_val, y_val)

    # 4. Evaluate on test set and export diagnostic plots
    metrics = trainer.evaluate(x_test, y_test)
    plot_file = trainer.plot_diagnostics(x_test, y_test)

    print("=== Linear Regression: Coffee Shop Daily Revenue Prediction ===")
    print(f"Final Training MSE  : {trainer.history['train_loss'][-1]:.4f}")
    print(f"Final Validation MSE: {trainer.history['val_loss'][-1]:.4f}")
    print(f"Test MSE            : {metrics['mse']:.4f}")
    print(f"Test RMSE           : £{metrics['rmse']:.2f}")
    print(f"Test MAE            : £{metrics['mae']:.2f}")
    print(f"Test R² Score       : {metrics['r2']:.4f}")
    print(f"Diagnostic plot saved to: {plot_file}")


if __name__ == "__main__":
    main()
