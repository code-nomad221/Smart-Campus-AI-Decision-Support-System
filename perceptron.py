
# Perceptron model for binary urgency classification.
# Classifies requests as Urgent (1) or Not Urgent (0).
#
# IMPORTANT PROJECT RULE: this model only PREDICTS URGENCY.
# It never approves or rejects a request (that is the Logic / KB module's job).


import numpy as np


# This initializes the model's learning rate, training iterations, weights and bias.
class Perceptron:

    def __init__(self, learning_rate=0.01, epochs=100):
        """
        Initialize the Perceptron with its learning parameters.
        weights stay None until fit() is called.
        """

        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = 0

        # Number of wrongly classified samples in every epoch (learning curve)
        self.errors_per_epoch = []

    # This function converts the model's calculated value into a binary prediction:
    # - 1 = Urgent
    # - 0 = Not Urgent
    def activation(self, value):
        """
        Apply the step activation function.
        Returns 1 for zero or positive values, otherwise 0.
        """

        return 1 if value >= 0 else 0

    def check_data(self, X, y=None):
        """
        Validate the shape of the input data and return clean arrays.
        X must be 2-D with 7 features per row; y (if given) must contain only
        0 or 1, one value per row. Raises ValueError with a clear message.
        """

        X = np.array(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        if X.ndim != 2 or X.shape[1] != 7:
            raise ValueError("X must have shape (samples, 7): seven features per request.")

        if y is None:
            return X, None

        y = np.array(y)

        if y.ndim != 1 or len(y) != X.shape[0]:
            raise ValueError("y must contain exactly one label per sample.")

        if not np.all(np.isin(y, [0, 1])):
            raise ValueError("Perceptron labels must be 0 (Not Urgent) or 1 (Urgent).")

        return X, y

    def fit(self, X, y):
        """
        Train the Perceptron using the Perceptron learning rule:
        weights += learning_rate * error * features (updated after every sample).
        Stops early if a whole epoch has no mistakes (final weights are the
        same as if all epochs had run, because no more updates would happen).
        """

        X, y = self.check_data(X, y)

        self.weights = np.zeros(X.shape[1])
        self.bias = 0
        self.errors_per_epoch = []

        for epoch in range(self.epochs):

            mistakes = 0

            for features, actual in zip(X, y):

                weighted_sum = np.dot(features, self.weights) + self.bias

                prediction = self.activation(weighted_sum)

                error = actual - prediction

                if error != 0:
                    mistakes += 1

                self.weights += self.learning_rate * error * features
                self.bias += self.learning_rate * error

            self.errors_per_epoch.append(mistakes)

            if mistakes == 0:
                break

    def predict(self, X):
        """
        Predict binary classes (1 = Urgent, 0 = Not Urgent) for the given
        input features. Raises ValueError if the model is not trained.
        """

        if self.weights is None:
            raise ValueError("The Perceptron has not been trained yet. Call fit() first.")

        X, _ = self.check_data(X)

        predictions = []

        for features in X:
            weighted_sum = np.dot(features, self.weights) + self.bias
            prediction = self.activation(weighted_sum)
            predictions.append(prediction)

        return np.array(predictions)

    def predict_urgent(self, features):
        """
        Predict whether ONE request (a list of 7 ANN features) is urgent.
        Returns {"urgent": True/False}. Advisory only; never approves requests.
        """

        return {"urgent": bool(self.predict(features)[0] == 1)}

    def accuracy(self, actual, predicted):
        """
        Calculate the percentage of correct predictions.
        """

        actual = np.array(actual)
        predicted = np.array(predicted)

        correct = np.sum(actual == predicted)

        return (correct / len(actual)) * 100


if __name__ == "__main__":

    # Feature order: Role, RequestType, Severity, TimeSensitivity,
    #                CrowdLevel, Distance, Eligibility
    X = [
        [0, 3, 3, 3, 2, 3.7, 1],
        [0, 0, 0, 0, 0, 1.2, 1],
        [1, 3, 2, 3, 2, 5.0, 1],
        [0, 1, 0, 0, 1, 2.0, 1],
        [2, 4, 3, 3, 2, 6.0, 1],
        [0, 2, 1, 1, 1, 2.5, 0]
    ]

    y = [1, 0, 1, 0, 1, 0]

    model = Perceptron(learning_rate=0.01, epochs=100)

    model.fit(X, y)

    predictions = model.predict(X)

    accuracy = model.accuracy(y, predictions)

    print("Weights:", model.weights)
    print("Bias:", model.bias)
    print("Predictions:", predictions)
    print("Actual Labels:", y)
    print("Training Accuracy:", accuracy, "%")
    print("Mistakes per epoch (first 10):", model.errors_per_epoch[:10])
    print("Epochs needed:", len(model.errors_per_epoch))
    print("New request:", model.predict_urgent([0, 3, 3, 3, 2, 3.0, 1]))
