
"""
Train and evaluate Perceptron and MLP models
for the Smart Campus AI Decision Support System.
"""

import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

from perceptron import Perceptron
from mlp import MLP


# ==========================================
# 1. LOAD DATASET
# ==========================================

# Files are looked up next to this script, so it works from any folder.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset.csv")
LOSS_CURVE_PATH = os.path.join(BASE_DIR, "mlp_loss_curve.png")

data = pd.read_csv(DATASET_PATH)

print("--- Dataset Information ---")
print("Total samples:", len(data))
print("Dataset shape:", data.shape)
print("Missing values:", data.isnull().sum().sum())


# ==========================================
# 2. ANALYZE DATASET
# ==========================================

print("\n--- Average Features Per Priority Class ---")

print(
    data.groupby("priority")
    .mean(numeric_only=True)
    .round(2)
    .to_string()
)


# ==========================================
# 2b. DATASET SANITY CHECKS (limitations to mention in the report)
# ==========================================

print("\n--- Dataset Sanity Checks ---")

# Check 1: a feature that never changes carries no information.
print("Distinct Eligibility values in the dataset:", sorted(data["eligibility"].unique().tolist()))
print("  -> Eligibility is constant, so the ANN cannot learn from it and a")
print("     request with Eligibility = 0 was never seen during training.")

# Check 2: how well does one feature (severity) predict the label on its own?
most_common_label = data.groupby("severity")["priority"].agg(
    lambda labels: labels.value_counts().idxmax()
)
severity_only_predictions = data["severity"].map(most_common_label)
severity_only_correct = int((severity_only_predictions == data["priority"]).sum())

print(f"Severity alone predicts {severity_only_correct} of {len(data)} priority labels.")
print("  -> The dataset is almost a lookup table on severity, so high accuracy")
print("     here says little about how the ANN behaves on realistic requests.")


# ==========================================
# 3. PREPARE TRAINING AND TESTING DATA
# ==========================================

X = data.drop("priority", axis=1).values
y = data["priority"].values

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("\n--- Dataset Split ---")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Training labels:", np.bincount(y_train))
print("Testing labels:", np.bincount(y_test))


# ==========================================
# 4. PERCEPTRON EVALUATION
# ==========================================

print("\n--- Perceptron Evaluation ---")

# Convert four priority classes into binary classes.
# 1 = Urgent       (priority class 0 in the dataset)
# 0 = Not Urgent   (priority classes 1, 2 and 3)

y_train_binary = (y_train == 0).astype(int)
y_test_binary = (y_test == 0).astype(int)

perceptron_model = Perceptron(
    learning_rate=0.01,
    epochs=1000
)

# Train Perceptron
perceptron_model.fit(X_train, y_train_binary)

# Training predictions
train_predictions = perceptron_model.predict(X_train)

train_accuracy = perceptron_model.accuracy(
    y_train_binary,
    train_predictions
)

print("Training Predictions:", train_predictions)
print("Actual Training Labels:", y_train_binary)
print("Training Accuracy:", train_accuracy, "%")

print("Perceptron Weights:", perceptron_model.weights)
print("Perceptron Bias:", perceptron_model.bias)

# Testing predictions
test_predictions = perceptron_model.predict(X_test)

test_accuracy = perceptron_model.accuracy(
    y_test_binary,
    test_predictions
)

print("\nTesting Predictions:", test_predictions)
print("Actual Testing Labels:", y_test_binary)
print("Testing Accuracy:", test_accuracy, "%")


# A binary task is easier than a four-class task, so compare with a baseline.
majority_baseline = max(np.mean(y_test_binary == 1), np.mean(y_test_binary == 0)) * 100
print("\nMajority-class baseline on this test set:", majority_baseline, "%")
print("Note: the Perceptron solves a binary task (Urgent or not), so its accuracy")
print("is NOT comparable with the four-class MLP accuracy below.")


# ==========================================
# 5. MLP FIVE-SEED EVALUATION
# ==========================================

print("\n--- MLP Five-Seed Evaluation ---")

seeds = [21, 42, 7, 100, 123]

# Convert training labels into one-hot encoding.
y_train_onehot = np.eye(4)[y_train]

results = []

# Loss history of every seed (used for the loss-curve plot in section 7).
loss_curves = {}

for seed in seeds:

    # Set random seed for reproducible initialization.
    np.random.seed(seed)

    # Initialize MLP
    mlp_model = MLP(
        learning_rate=0.1,
        epochs=3000
    )

    # Train MLP
    mlp_model.fit(X_train, y_train_onehot)

    # Generate predictions
    train_predictions = mlp_model.predict(X_train)
    test_predictions = mlp_model.predict(X_test)

    # Calculate accuracy
    train_accuracy = mlp_model.accuracy(
        y_train,
        train_predictions
    )

    test_accuracy = mlp_model.accuracy(
        y_test,
        test_predictions
    )

    results.append(test_accuracy)
    loss_curves[seed] = list(mlp_model.loss_history)

    print("\nSeed:", seed)
    print("Training Accuracy:", train_accuracy, "%")
    print("Testing Accuracy:", test_accuracy, "%")
    print("Final Loss:", mlp_model.loss_history[-1])

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1, 2, 3]
    )

    print("Confusion Matrix:")
    print(cm)


# ==========================================
# 6. OVERALL MLP PERFORMANCE
# ==========================================

print("\n--- Overall MLP Performance ---")

print("Test Accuracies:", results)

print(
    "Average Test Accuracy:",
    np.mean(results),
    "%"
)

print(
    "Best Test Accuracy:",
    np.max(results),
    "%"
)

print(
    "Lowest Test Accuracy:",
    np.min(results),
    "%"
)


print("\nNote: the MLP used by the system (mlp.train_mlp_model) is trained on all")
print("40 rows with seed 42, so no held-out score exists for that exact model.")
print("The spread above (different seeds, same data) shows how unstable the")
print("held-out estimate is with only 10 test samples.")


# ==========================================
# 7. SAVE MLP LOSS CURVE
# ==========================================

plt.figure(figsize=(8, 5))

for seed, losses in loss_curves.items():
    plt.plot(losses, label=f"seed {seed}")

plt.title("MLP Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.legend()
plt.savefig(LOSS_CURVE_PATH, dpi=120, bbox_inches="tight")
plt.close()

print("\nLoss curve saved as mlp_loss_curve.png")
