# Model Evaluation and Summary

This summary documents the synthetic datasets, experimental results, convergence behaviour, model suitability, and key limitations for all four models in the repository.

---

## Summary of Empirical Results

Every model was trained using a fixed random seed and evaluated on unseen **validation (15%)** and **test (15%)** sets:

| Model | Script | Synthetic Dataset & Task | Cost Function | Final Train Loss | Final Val Loss | Key Test Metric(s) |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **Linear Regression** | `linear_regression.py` | Coffee Shop Daily Revenue (600 samples, 4 features; regression) | Mean Squared Error (MSE) | `509.0101` | `453.0992` | **RMSE:** `£22.73`, **MAE:** `£17.94`, **$R^2$:** `0.9954` |
| **Logistic Regression** | `logistic_regression.py` | Commuter Cycling Decision (700 samples, 4 features; binary classification) | Binary Cross-Entropy (BCE) | `0.1763` | `0.1411` | **Accuracy:** `97.17%`, **F1:** `0.9189` |
| **Multi-Layer Perceptron (MLP)** | `mlp_classifier.py` | Smartwatch Fitness Activity (900 samples, 4 features; 3-class non-linear) | Categorical Cross-Entropy | `0.0001` | `0.0001` | **Accuracy:** `100.00%`, **Macro F1:** `1.0000` |
| **Convolutional Neural Network (CNN)** | `cnn_classifier.py` | Geometric Road Sign Symbols (900 $16 \times 16$ images; 3-class visual) | Categorical Cross-Entropy | `0.0001` | `0.0002` | **Accuracy:** `100.00%`, **Macro F1:** `1.0000` |

---

## Individual Model Discussion

### 1. Linear Regression (`linear_regression.py`)
* **Dataset and Task**: Predicts daily coffee shop revenue (£) from street footfall, afternoon temperature (°C), promotional discount percentage, and a binary weekend flag, with Gaussian till noise ($\sigma = £22$).
* **Convergence and Performance**: Trained with full-batch Gradient Descent ($\eta = 0.05$) for 300 epochs, training and validation MSE drop rapidly during the first 35 epochs and settle cleanly around `509.01` and `453.10`. On the unseen test set, the model achieves an RMSE of `£22.73` and $R^2 = 0.9954$, aligning closely with the underlying noise floor ($\sigma^2 = 484\text{ £}^2$) without overfitting.
* **Suitability & Limitations**: Ideal for continuous numeric prediction when feature contributions are additive and directly interpretable. However, it cannot capture diminishing returns (such as shop seating capacity bottlenecks at very high footfall) unless non-linear features are added manually.

### 2. Logistic Regression (`logistic_regression.py`)
* **Dataset & Task**: Classifies commuter travel choices into *Public Transport* (`0`) or *Cycled to Work* (`1`) based on commute distance (km), expected rainfall (mm), wind speed (km/h), and dedicated cycle-lane availability.
* **Convergence & Performance**: Trained via full-batch Gradient Descent ($\eta = 0.15$) using `BCEWithLogitsLoss`, both training and validation BCE curves descend monotonically to `0.1763` and `0.1411` across 350 epochs. On the test set (106 commutes), the classifier reaches **97.17% accuracy** (`Precision = 0.9444`, `Recall = 0.8947`, `F1 = 0.9189`), with only 1 false positive and 2 false negatives.
* **Suitability & Limitations**: Well suited for binary decision modelling where calibrated probabilities and clear, signed feature weights are required. Its main limitation is that it learns a single linear decision boundary in log-odds space, which underfits datasets with curved or non-linear feature interactions.

### 3. Multi-Layer Perceptron (`mlp_classifier.py`)
* **Dataset & Task**: Classifies smartwatch readings (heart rate, step cadence, wrist acceleration, and breathing rate) into *Desk Work*, *Brisk Walking*, and *Interval Running*, where brisk walking follows a curved trigonometric relationship between pace and heart rate.
* **Convergence & Performance**: Using a `4 -> 32 -> 16 -> 3` architecture with ReLU activations, Dropout ($p = 0.10$), and mini-batch Adam optimisation ($\eta = 0.008$), Cross-Entropy loss converges within 10 epochs to `0.0001` on both training and validation splits, achieving **100.00% test accuracy** (`Macro F1 = 1.0000`) across all 135 test samples.
* **Suitability & Limitations**: Effective for tabular classification involving curved, non-linear boundaries between classes. Compared to linear models, MLPs offer less transparent feature attribution, require careful regularisation on small datasets, and ignore 2D spatial structure if applied directly to raw pixels.

### 4. Convolutional Neural Network (`cnn_classifier.py`)
* **Dataset & Task**: Classifies synthetic $16 \times 16$ single-channel images of three geometric symbols (*Horizontal Bar*, *Plus Cross*, and *Hollow Ring*) rendered at randomised positions and sizes with background pixel noise.
* **Convergence & Performance**: Built with two `Conv2d -> ReLU -> MaxPool2d` blocks followed by a compact linear classification head, mini-batch Adam training ($\eta = 0.002$) reduces training and validation Cross-Entropy loss to `0.0001` and `0.0002` within 6 epochs, attaining **100.00% test accuracy** (`Macro F1 = 1.0000`) across all 135 test images.
* **Suitability & Limitations**: Local $3 \times 3$ filters and spatial pooling make CNNs naturally suited to image data, detecting edges, intersections, and curves regardless of small shifts in position. Limitations include higher computational cost than tabular models and the fact that clean $16 \times 16$ synthetic shapes lack the lighting variation, occlusion, and background clutter present in real-world camera photographs.