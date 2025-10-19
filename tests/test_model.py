import os
import joblib
import pandas as pd

def test_model_exists():
    assert os.path.exists("models/iris_model.pkl")

def test_model_prediction():
    model = joblib.load("models/iris_model.pkl")
    sample = [[5.1, 3.5, 1.4, 0.2]]  # example iris input
    pred = model.predict(sample)
    assert pred[0] in [0, 1, 2]  # sanity check
