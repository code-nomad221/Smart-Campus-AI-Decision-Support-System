
# Multi-Layer Perceptron (MLP) for campus request priority classification.
# Architecture: 7 inputs -> 4 neurons -> 3 neurons -> 4 outputs (softmax).
# Output class order (same as the project diagram):
#   0 = Urgent, 1 = High, 2 = Normal, 3 = Low
#
# IMPORTANT PROJECT RULE: this model only PREDICTS PRIORITY.
# It never approves or rejects a request (that is the Logic / KB module's job).


import os

import numpy as np
import pandas as pd

# Class index -> priority name (fixed order, matches the diagram's output layer)
PRIORITY_LABELS = ["Urgent", "High", "Normal", "Low"]

# dataset.csv is looked up next to this file, so the program works no matter
# which folder it is started from.
DEFAULT_DATASET_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "dataset.csv"
)


class MLP:

    def __init__(self, learning_rate=0.1, epochs=3000, random_seed=None):
        """
        Initialize the MLP architecture and training parameters.
        random_seed makes the random starting weights repeatable, so the
        same code gives the same results (important for report screenshots).
        If random_seed is None, np.random.seed(...) set by the caller is used.
        """

        self.learning_rate = learning_rate
        self.epochs = epochs

        # Network architecture
        self.input_size = 7
        self.hidden1_size = 4
        self.hidden2_size = 3
        self.output_size = 4

        # Standardize input features because they have different numerical scales.
        # Larger-valued features, such as distance, may otherwise dominate training.
        # This helps improve gradient-based learning and training stability.
        self.mean = None
        self.std = None

        # Loss value after every epoch (used to draw the loss curve)
        self.loss_history = []

        # Initialize weights and biases.
        # Weights start small and random; the scale depends on the number of
        # inputs of each layer so that signals neither vanish nor explode.
        # A local random generator is used so the seed does not affect other code.
        # random_seed=None uses numpy's global generator, so a caller can still
        # fix the starting weights with np.random.seed(...) before creating the model.
        if random_seed is None:
            random_generator = np.random
        else:
            random_generator = np.random.RandomState(random_seed)

        self.weights1 = random_generator.randn(
            self.input_size, self.hidden1_size
        ) * np.sqrt(2.0 / self.input_size)

        self.weights2 = random_generator.randn(
            self.hidden1_size, self.hidden2_size
        ) * np.sqrt(2.0 / self.hidden1_size)

        self.weights3 = random_generator.randn(
            self.hidden2_size, self.output_size
        ) * np.sqrt(2.0 / self.hidden2_size)

        self.bias1 = np.zeros((1, self.hidden1_size))
        self.bias2 = np.zeros((1, self.hidden2_size))
        self.bias3 = np.zeros((1, self.output_size))

    def activation(self, x):
        """
        Hidden-layer activation function: tanh (output between -1 and 1).
        tanh was chosen instead of ReLU because this network has very few
        neurons (4 and 3); with ReLU one "dead" neuron (always outputting 0)
        can stop the network from learning, while tanh never dies.
        """

        return np.tanh(x)

    def activation_derivative(self, activated_value):
        """
        Derivative of tanh, written in terms of the tanh OUTPUT:
        d/dx tanh(x) = 1 - tanh(x)^2. Used during backpropagation.
        """

        return 1 - activated_value ** 2

    def softmax(self, x):
        """
        Convert output scores into class probabilities that sum to 1.
        The maximum is subtracted first for numerical stability.
        """

        exp_values = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_values / np.sum(exp_values, axis=1, keepdims=True)

    def forward(self, X):
        """
        Forward propagation: pass the (already standardized) input features
        through both hidden layers and the softmax output layer.
        Intermediate values are stored because backpropagation needs them.
        """

        self.z1 = np.dot(X, self.weights1) + self.bias1
        self.a1 = self.activation(self.z1)

        self.z2 = np.dot(self.a1, self.weights2) + self.bias2
        self.a2 = self.activation(self.z2)

        self.z3 = np.dot(self.a2, self.weights3) + self.bias3
        self.output = self.softmax(self.z3)

        return self.output

    @staticmethod
    def one_hot(labels, number_of_classes=4):
        """
        Convert class numbers (0-3) into one-hot rows.
        Example: 2 -> [0, 0, 1, 0]. Raises ValueError for labels outside 0-3.
        """

        labels = np.array(labels, dtype=int)

        if labels.size == 0 or labels.min() < 0 or labels.max() >= number_of_classes:
            raise ValueError(
                f"Class labels must be whole numbers from 0 to {number_of_classes - 1}."
            )

        encoded = np.zeros((len(labels), number_of_classes))
        encoded[np.arange(len(labels)), labels] = 1
        return encoded

    def check_training_data(self, X, y):
        """
        Validate the shapes of the training data and return clean float arrays.
        y may be one-hot (n x 4) or plain class numbers (n,).
        Raises ValueError with a clear message if anything is wrong.
        """

        X = np.array(X, dtype=float)
        y = np.array(y)

        if X.ndim != 2 or X.shape[1] != self.input_size:
            raise ValueError(f"X must have shape (samples, {self.input_size}).")

        if not np.all(np.isfinite(X)):
            raise ValueError("Training features must be finite numbers (no nan or inf).")

        if y.ndim == 1:
            y = self.one_hot(y, self.output_size)
        y = y.astype(float)

        if y.shape != (X.shape[0], self.output_size):
            raise ValueError(
                f"y must contain one label per sample (one-hot width {self.output_size})."
            )

        return X, y

    # This implements the core training process using backpropagation and gradient descent.
    def fit(self, X, y):
        """
        Train the MLP using backpropagation and gradient descent.
        Records the cross-entropy loss of every epoch in self.loss_history
        (used for the loss curve) and also returns it.
        """

        X, y = self.check_training_data(X, y)

        # Calculate mean and standard deviation of each feature
        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0)

        # Avoid division by zero
        self.std[self.std == 0] = 1

        # Standardize input features
        X = (X - self.mean) / self.std

        self.loss_history = []
        samples = X.shape[0]

        for epoch in range(self.epochs):

            # Forward propagation
            predictions = self.forward(X)

            # Cross-entropy loss (small number added so log(0) never happens)
            loss = -np.sum(y * np.log(predictions + 1e-12)) / samples
            self.loss_history.append(loss)

            # Calculate output layer error
            dz3 = (predictions - y) / samples

            # Gradients for output layer
            dw3 = np.dot(self.a2.T, dz3)
            db3 = np.sum(dz3, axis=0, keepdims=True)

            # Backpropagation to hidden layer 2
            dz2 = np.dot(dz3, self.weights3.T)
            dz2 *= self.activation_derivative(self.a2)

            dw2 = np.dot(self.a1.T, dz2)
            db2 = np.sum(dz2, axis=0, keepdims=True)

            # Backpropagation to hidden layer 1
            dz1 = np.dot(dz2, self.weights2.T)
            dz1 *= self.activation_derivative(self.a1)

            dw1 = np.dot(X.T, dz1)
            db1 = np.sum(dz1, axis=0, keepdims=True)

            # Update weights and biases
            self.weights3 -= self.learning_rate * dw3
            self.bias3 -= self.learning_rate * db3

            self.weights2 -= self.learning_rate * dw2
            self.bias2 -= self.learning_rate * db2

            self.weights1 -= self.learning_rate * dw1
            self.bias1 -= self.learning_rate * db1

        return self.loss_history

    def predict_proba(self, X):
        """
        Return the probability of each priority class for every input row.
        Raises ValueError if the model is untrained or the input shape is wrong.
        """

        if self.mean is None:
            raise ValueError("The MLP has not been trained yet. Call fit() first.")

        X = np.array(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        if X.ndim != 2 or X.shape[1] != self.input_size:
            raise ValueError(f"Input must have {self.input_size} features per request.")

        if not np.all(np.isfinite(X)):
            raise ValueError("Input features must be finite numbers (no nan or inf).")

        # Apply the same standardization used during training
        X = (X - self.mean) / self.std

        return self.forward(X)

    def predict(self, X):
        """
        Predict the priority class number (0-3) for each input request.
        """

        probabilities = self.predict_proba(X)

        return np.argmax(probabilities, axis=1)

    def predict_priority(self, features):
        """
        Predict the priority of ONE request (a list of 7 ANN features).
        Returns {"priority": "Urgent/High/Normal/Low", "confidence": 0-1,
        "probabilities": {...}}. This is the function the pipeline calls.
        The result is advisory only; it never approves or rejects a request.
        """

        probabilities = self.predict_proba(features)[0]
        best_class = int(np.argmax(probabilities))

        return {
            "priority": PRIORITY_LABELS[best_class],
            "confidence": float(probabilities[best_class]),
            "probabilities": {
                label: float(value) for label, value in zip(PRIORITY_LABELS, probabilities)
            },
        }

    def predict_with_confidence(self, X):
        """
        Predict priority class numbers and the highest probability of each
        prediction. Returns {"predictions": array, "confidence": array}.
        (Used by router.execute_ann.)
        """

        probabilities = self.predict_proba(X)

        return {
            "predictions": np.argmax(probabilities, axis=1),
            "confidence": np.max(probabilities, axis=1),
        }

    def accuracy(self, actual, predicted):
        """
        Calculate the percentage of correct predictions.
        'actual' may be one-hot rows or plain class numbers.
        """

        actual = np.array(actual)
        predicted = np.array(predicted)

        actual = np.argmax(actual, axis=1) if actual.ndim > 1 else actual

        correct = np.sum(actual == predicted)

        return (correct / len(actual)) * 100

    def confusion_matrix(self, actual, predicted):
        """
        Build a 4x4 confusion matrix. Rows = actual class, columns = predicted
        class (order: Urgent, High, Normal, Low).
        """

        actual = np.array(actual)
        predicted = np.array(predicted)

        actual = np.argmax(actual, axis=1) if actual.ndim > 1 else actual

        matrix = np.zeros((self.output_size, self.output_size), dtype=int)

        for true_class, predicted_class in zip(actual, predicted):
            matrix[int(true_class), int(predicted_class)] += 1

        return matrix


def train_mlp_model(csv_path=None):
    """
    Load the project dataset (7 feature columns + a 'priority' column holding
    0-3) and train an MLP model. Returns the trained model.
    With csv_path=None the dataset.csv that sits next to this file is used.
    Raises OSError if the file is missing and ValueError if it is malformed.
    """

    if csv_path is None:
        csv_path = DEFAULT_DATASET_PATH

    dataset = pd.read_csv(csv_path)

    if "priority" not in dataset.columns:
        raise ValueError("Dataset needs a 'priority' column!")

    X = dataset.drop("priority", axis=1).values
    labels = dataset["priority"].values

    if X.shape[1] != 7:
        raise ValueError("Dataset must contain exactly 7 input features!")

    if len(X) == 0:
        raise ValueError("Dataset is empty!")

    model = MLP(learning_rate=0.1, epochs=3000, random_seed=42)

    model.fit(X, labels.astype(int))

    print("MLP model trained successfully!")
    print("Training samples:", len(X))
    print("Input features:", X.shape[1])
    print("Initial Loss:", model.loss_history[0])
    print("Final Loss:", model.loss_history[-1])

    return model


if __name__ == "__main__":

    # Feature order: Role, RequestType, Severity, TimeSensitivity,
    #                CrowdLevel, Distance, Eligibility
    # Demo labels follow one consistent rule: severity + time sensitivity
    #   5-6 = Urgent, 3-4 = High, 1-2 = Normal, 0 = Low
    X = np.array([
        [0, 3, 3, 3, 2, 3.7, 1],   # Urgent
        [1, 4, 3, 3, 1, 5.0, 1],   # Urgent
        [0, 3, 2, 3, 2, 4.0, 1],   # Urgent
        [2, 4, 3, 2, 2, 6.0, 1],   # Urgent
        [0, 2, 2, 2, 1, 3.0, 1],   # High
        [1, 2, 1, 3, 1, 2.5, 1],   # High
        [0, 3, 2, 1, 0, 1.5, 1],   # High
        [2, 1, 1, 2, 2, 4.5, 1],   # High
        [0, 1, 1, 1, 1, 2.0, 1],   # Normal
        [1, 1, 0, 2, 0, 1.0, 1],   # Normal
        [0, 0, 1, 0, 0, 0.5, 1],   # Normal
        [2, 2, 0, 1, 1, 2.2, 1],   # Normal
        [0, 0, 0, 0, 0, 1.0, 1],   # Low
        [1, 0, 0, 0, 1, 0.8, 0],   # Low
        [0, 1, 0, 0, 0, 0.4, 1],   # Low
        [2, 0, 0, 0, 0, 1.2, 1],   # Low
    ])

    # One-hot encoded priority labels (Urgent, High, Normal, Low)
    y = np.array([
        [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0],
        [0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0],
        [0, 0, 1, 0], [0, 0, 1, 0], [0, 0, 1, 0], [0, 0, 1, 0],
        [0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1],
    ])

    model = MLP(learning_rate=0.1, epochs=3000, random_seed=42)

    model.fit(X, y)

    predictions = model.predict(X)

    accuracy = model.accuracy(y, predictions)

    print("Predicted Classes:", predictions)
    print("Actual Classes:   ", np.argmax(y, axis=1))
    print("Training Accuracy:", accuracy, "%")
    print("Loss at epoch 1:   %.4f" % model.loss_history[0])
    print("Loss at last epoch: %.4f" % model.loss_history[-1])
    print("Confusion matrix (rows=actual, cols=predicted):")
    print(model.confusion_matrix(y, predictions))

    # Predict the priority of one new request
    new_request = [0, 3, 3, 3, 2, 3.0, 1]
    print("New request prediction:", model.predict_priority(new_request))

    # Test training from the project dataset (if dataset.csv is present)
    print("\n--- Project Dataset Training Test ---")

    try:
        trained_model = train_mlp_model()
        sample_features = [0, 3, 3, 3, 2, 3.7, 1]
        result = trained_model.predict_with_confidence(sample_features)
        print("Sample Features:", sample_features)
        print("Predicted Class:", result["predictions"][0])
        print("Confidence: %.2f %%" % (float(result["confidence"][0]) * 100))
        print("Class Probabilities:", trained_model.predict_proba(sample_features)[0])
    except (OSError, ValueError) as error:
        print("Dataset test skipped:", error)
