import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "data")
MODEL_PATH = os.path.join(MODEL_DIR, "linear_model.keras")

DATA_URL = "http://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"

COLUMN_NAMES = [
    "MPG", "Cylinders", "Displacement", "Horsepower",
    "Weight", "Acceleration", "Model Year", "Origin",
]

FEATURE_COLUMNS = [
    "Cylinders", "Displacement", "Horsepower", "Weight",
    "Acceleration", "Model Year", "USA", "Europe", "Japan",
]


def load_data():
    raw_dataset = pd.read_csv(
        DATA_URL, names=COLUMN_NAMES, na_values="?",
        comment="\t", sep=" ", skipinitialspace=True,
    )
    dataset = raw_dataset.copy().dropna()
    dataset["Origin"] = dataset["Origin"].map({1: "USA", 2: "Europe", 3: "Japan"})
    dataset = pd.get_dummies(dataset, columns=["Origin"], prefix="", prefix_sep="")
    return dataset


def train_model():
    dataset = load_data()
    train_dataset = dataset.sample(frac=0.8, random_state=0)
    test_dataset = dataset.drop(train_dataset.index)

    train_features = train_dataset.copy()
    test_features = test_dataset.copy()
    train_labels = train_features.pop("MPG")
    test_labels = test_features.pop("MPG")

    train_features = train_features[FEATURE_COLUMNS].astype("float32")
    test_features = test_features[FEATURE_COLUMNS].astype("float32")

    normalizer = layers.Normalization(axis=-1)
    normalizer.adapt(np.array(train_features))

    linear_model = tf.keras.Sequential([normalizer, layers.Dense(units=1)])
    linear_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.1),
        loss="mean_absolute_error",
    )
    linear_model.fit(train_features, train_labels, epochs=100, verbose=0, validation_split=0.2)
    test_mae = linear_model.evaluate(test_features, test_labels, verbose=0)

    os.makedirs(MODEL_DIR, exist_ok=True)
    linear_model.save(MODEL_PATH)
    return linear_model, test_mae


_model_cache = None

def get_model():
    global _model_cache
    if _model_cache is not None:
        return _model_cache
    if os.path.exists(MODEL_PATH):
        _model_cache = tf.keras.models.load_model(MODEL_PATH)
    else:
        _model_cache, _ = train_model()
    return _model_cache


def predict_mpg(cylinders, displacement, horsepower, weight, acceleration, model_year, origin):
    model = get_model()
    row = {
        "Cylinders": cylinders, "Displacement": displacement, "Horsepower": horsepower,
        "Weight": weight, "Acceleration": acceleration, "Model Year": model_year,
        "USA": 1.0 if origin == "USA" else 0.0,
        "Europe": 1.0 if origin == "Europe" else 0.0,
        "Japan": 1.0 if origin == "Japan" else 0.0,
    }
    X = pd.DataFrame([row])[FEATURE_COLUMNS].astype("float32")
    prediction = model.predict(X, verbose=0)
    return round(float(prediction[0][0]), 2)


if __name__ == "__main__":
    m, mae = train_model()
    print(f"Modèle entraîné, MAE (test) = {mae:.3f} MPG")