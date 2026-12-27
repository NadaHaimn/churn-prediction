from pathlib import Path
import argparse
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEFAULT_OUTPUT_PATH = BASE_DIR / "models" / "churn_bundle.joblib"

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
TARGET_COL = "Churn"


def train(data_path: Path, output_path: Path) -> None:
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{data_path}'. "
            "Place WA_Fn-UseC_-Telco-Customer-Churn.csv in the data/ folder "
            "or pass --data <path>."
        )

    df = pd.read_csv(data_path)
    if "customerID" in df.columns:
        df = df.drop("customerID", axis=1)

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    encoders: dict[str, LabelEncoder] = {}
    for col in CATEGORICAL_FEATURES:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    # Encode target column
    target_encoder = LabelEncoder()
    df[TARGET_COL] = target_encoder.fit_transform(df[TARGET_COL])

    X = df.drop(TARGET_COL, axis=1)
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Fill missing TotalCharges using training-set mean (avoids data leakage)
    total_charges_mean = float(X_train["TotalCharges"].mean())
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train["TotalCharges"] = X_train["TotalCharges"].fillna(total_charges_mean)
    X_test["TotalCharges"] = X_test["TotalCharges"].fillna(total_charges_mean)

    rf_c = RandomForestClassifier(
        n_estimators=2000,
        criterion="gini",
        random_state=100,
        max_depth=12,
        min_samples_leaf=8,
        n_jobs=-1,
    )
    rf_c.fit(X_train, y_train)
    y_pred = rf_c.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(
        classification_report(
            y_test, y_pred, target_names=list(target_encoder.classes_)
        )
    )
    bundle = {
        "model": rf_c,
        "encoders": encoders,
        "target_encoder": target_encoder,
        "feature_columns": list(X.columns),
        "total_charges_mean": total_charges_mean,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path, compress=3)
    print(f"Saved model bundle to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Telco Churn model.")
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to WA_Fn-UseC_-Telco-Customer-Churn.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output path for the serialized joblib bundle",
    )
    args = parser.parse_args()
    train(args.data, args.output)
