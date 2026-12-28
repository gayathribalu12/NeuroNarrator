
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

DATA_PATH = "data/archive (3)/combined_train_dataset.csv"

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20


def load_data():
    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["label"])
    y = df["label"]

    return X, y


def get_feature_groups(X):

    left_features = [
        col for col in X.columns
        if col.startswith("left_")
    ]

    right_features = [
        col for col in X.columns
        if col.startswith("right_")
    ]

    return {
        "Both hands": left_features + right_features,
        "Left hand only": left_features,
        "Right hand only": right_features
    }


def train_and_evaluate(X_train, X_val, y_train, y_val, features, name):

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    )

    model.fit(X_train[features], y_train)

    predictions = model.predict(X_val[features])

    accuracy = accuracy_score(y_val, predictions)

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro"
    )

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    print("Number of features:", len(features))
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Macro F1:", round(macro_f1, 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_val,
            predictions,
            zero_division=0
        )
    )

    return model, accuracy, macro_f1


def main():

    X, y = load_data()

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    feature_groups = get_feature_groups(X)

    results = []

    for name, features in feature_groups.items():

        model, accuracy, macro_f1 = train_and_evaluate(
            X_train,
            X_val,
            y_train,
            y_val,
            features,
            name
        )

        results.append({
            "Model": name,
            "Accuracy": round(accuracy * 100, 2),
            "Macro F1": round(macro_f1, 4)
        })

    print("\n\nFINAL COMPARISON")
    print("=" * 50)

    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
