
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

TRAIN_PATH = "data/archive (3)/combined_train_dataset.csv"
TEST_PATH = "data/archive (3)/held_out_dataset.csv"

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

X_train = train_df.drop(columns=["label"])
y_train = train_df["label"]

X_test = test_df.drop(columns=["label"])
y_test = test_df["label"]

left_features = [
    col for col in X_train.columns
    if col.startswith("left_")
]

right_features = [
    col for col in X_train.columns
    if col.startswith("right_")
]

feature_groups = {
    "Both hands": left_features + right_features,
    "Right hand only": right_features
}

for name, features in feature_groups.items():

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    model.fit(X_train[features], y_train)

    predictions = model.predict(X_test[features])

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    print(
        "Held-out accuracy:",
        round(accuracy_score(y_test, predictions) * 100, 2),
        "%"
    )

    print(
        "Held-out macro F1:",
        round(f1_score(y_test, predictions, average="macro"), 4)
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )
