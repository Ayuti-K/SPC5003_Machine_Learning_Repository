# SPC5003 Machine Learning — Coding Repository Sem A

This repository contains four self-contained, object-oriented Python implementations of core machine learning models. Each script generates a simple, reproducible synthetic dataset, trains a PyTorch model using gradient descent, verifies generalisation on held-out validation and test splits, and saves diagnostic plots to `outputs/`.

---

## Repository Structure

```text
.
├── linear_regression.py       # Continuous regression: Coffee shop daily revenue (£)
├── logistic_regression.py     # Binary classification: Commuter cycling travel choice
├── mlp_classifier.py          # Multi-class classification: Smartwatch fitness activity
├── cnn_classifier.py          # 2D image classification: Geometric road sign symbols
├── README.md                  # Environment setup, architecture, and execution guide
├── summary.md                 # Model results, convergence analysis, and limitations
└── outputs/                   # Auto-generated loss curves, confusion matrices, and plots
