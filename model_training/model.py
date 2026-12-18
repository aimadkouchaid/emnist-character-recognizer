import os
import numpy as np


WEIGHTS_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights_emnist.npz")

CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

INPUT_SIZE = 784
HIDDEN_SIZE_1 = 512
HIDDEN_SIZE_2 = 256
OUTPUT_SIZE = len(CLASSES)

np.random.seed(42)

W1 = np.random.randn(INPUT_SIZE, HIDDEN_SIZE_1) * np.sqrt(2 / INPUT_SIZE)
b1 = np.zeros((1, HIDDEN_SIZE_1))

W2 = np.random.randn(HIDDEN_SIZE_1, HIDDEN_SIZE_2) * np.sqrt(2 / HIDDEN_SIZE_1)
b2 = np.zeros((1, HIDDEN_SIZE_2))

W3 = np.random.randn(HIDDEN_SIZE_2, OUTPUT_SIZE) * np.sqrt(1 / HIDDEN_SIZE_2)
b3 = np.zeros((1, OUTPUT_SIZE))


def relu(x):
    return np.maximum(0, x)


def relu_derivative(x):
    return (x > 0).astype(float)


def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x)

    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def forward(X):

    Z1 = X @ W1 + b1
    A1 = relu(Z1)

    Z2 = A1 @ W2 + b2
    A2 = relu(Z2)

    Z3 = A2 @ W3 + b3
    A3 = softmax(Z3)

    return Z1, A1, Z2, A2, Z3, A3


def calculate_loss(Y, predictions):

    m = Y.shape[0]

    loss = -np.sum(
        Y * np.log(predictions + 1e-9)
    ) / m

    return loss


def backward(X, Y, Z1, A1, Z2, A2, A3):

    m = X.shape[0]

    dZ3 = (A3 - Y) / m

    dW3 = A2.T @ dZ3
    db3 = np.sum(dZ3, axis=0, keepdims=True)

    dA2 = dZ3 @ W3.T
    dZ2 = dA2 * relu_derivative(Z2)

    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * relu_derivative(Z1)

    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    return dW1, db1, dW2, db2, dW3, db3


def update_parameters(dW1, db1, dW2, db2, dW3, db3, learning_rate):

    global W1, b1, W2, b2, W3, b3

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    W3 -= learning_rate * dW3
    b3 -= learning_rate * db3


def evaluate(X, Y):

    *_, predictions = forward(X)

    predicted_labels = np.argmax(predictions, axis=1)
    actual_labels = np.argmax(Y, axis=1)

    return np.mean(predicted_labels == actual_labels)


EPOCHS = 15
BATCH_SIZE = 64
LEARNING_RATE = 0.1


def train():

    import tensorflow_datasets as tfds

    (X_train, y_train), (X_test, y_test) = tfds.as_numpy(
        tfds.load(
            "emnist/byclass",
            split=["train", "test"],
            batch_size=-1,
            as_supervised=True
        )
    )

    X_train = X_train.reshape(-1, 28, 28).transpose(0, 2, 1)
    X_test = X_test.reshape(-1, 28, 28).transpose(0, 2, 1)

    X_train = X_train.astype(np.float32).reshape(-1, 784) / 255.0
    X_test = X_test.astype(np.float32).reshape(-1, 784) / 255.0

    y_train = np.eye(len(CLASSES), dtype=np.float32)[y_train]
    y_test = np.eye(len(CLASSES), dtype=np.float32)[y_test]

    for epoch in range(EPOCHS):

        indices = np.random.permutation(len(X_train))

        X_train = X_train[indices]
        y_train = y_train[indices]

        total_loss = 0

        for i in range(0, len(X_train), BATCH_SIZE):

            X_batch = X_train[i:i + BATCH_SIZE]
            Y_batch = y_train[i:i + BATCH_SIZE]

            Z1, A1, Z2, A2, Z3, A3 = forward(X_batch)

            loss = calculate_loss(Y_batch, A3)

            grads = backward(X_batch, Y_batch, Z1, A1, Z2, A2, A3)

            update_parameters(*grads, LEARNING_RATE)

            total_loss += loss * len(X_batch)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} - "
            f"Loss: {total_loss / len(X_train):.4f}"
        )

    accuracy = evaluate(X_test, y_test)

    print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

    np.savez(WEIGHTS_FILE, W1=W1, b1=b1, W2=W2, b2=b2, W3=W3, b3=b3)


def load_weights():

    global W1, b1, W2, b2, W3, b3

    if not os.path.exists(WEIGHTS_FILE):
        print("No saved weights found, training the network (one time only)...")
        train()
        return

    weights = np.load(WEIGHTS_FILE)

    W1, b1 = weights["W1"], weights["b1"]
    W2, b2 = weights["W2"], weights["b2"]
    W3, b3 = weights["W3"], weights["b3"]


if __name__ == "__main__":
    train()