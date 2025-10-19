
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score

def evaluate():
    # Load dataset
    url = "https://raw.githubusercontent.com/IITMBSMLOps/ga_resources/week_1/data/v1/data.csv"
    df = pd.read_csv(url)

    X = df.drop("target", axis=1)
    y = df["target"]

    # Load model
    model = joblib.load("models/iris_model.pkl")

    preds = model.predict(X)
    acc = accuracy_score(y, preds)
    print(f"✅ Model accuracy: {acc:.2f}")
    return acc

if __name__ == "__main__":
    evaluate()
