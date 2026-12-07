from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
MODEL_PATH = Path(__file__).parent / "model.joblib"

def train_and_save_model():
    """Download the public Titanic sample data, train the model, and save it."""
    df = pd.read_csv(DATA_URL)
    df = df[["pclass", "sex", "age", "fare", "survived"]].copy()
    df["age"] = df["age"].fillna(df["age"].mean())
    df["sex"] = df["sex"].map({"female": 1, "male": 0})

    X = df[["pclass", "sex", "age", "fare"]]
    y = df["survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))
    joblib.dump(model, MODEL_PATH)
    return accuracy

if __name__ == "__main__":
    score = train_and_save_model()
    print(f"Model saved to {MODEL_PATH}")
    print(f"Test accuracy: {score * 100:.2f}%")
