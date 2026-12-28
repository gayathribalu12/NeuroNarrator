
import os
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from src.data_preprocessing import (
    load_datasets,
    validate_datasets,
    VALIDATION_SIZE,
    RANDOM_STATE,
    LABEL_COLUMN
)


# =====================================
# 1. MODEL CONFIGURATION
# =====================================

MODEL_PATH = "models/isl_random_forest.joblib"


# =====================================
# 2. LOAD AND PREPARE DATA
# =====================================

def prepare_model_data():

    train_data, held_out_data = load_datasets()

    X, y = validate_datasets(train_data, held_out_data)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_held_out = held_out_data.drop(columns=[LABEL_COLUMN])
    y_held_out = held_out_data[LABEL_COLUMN]

    print("\nDATA READY")
    print("----------------------------")
    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Held-out samples:", len(X_held_out))
    print("Features:", X.shape[1])
    print("Classes:", y.nunique())

    return (
        X_train, X_val, X_held_out,
        y_train, y_val, y_held_out
    )


# =====================================
# 3. CREATE RANDOM FOREST MODEL
# =====================================

def create_model():

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    )

    return model


# =====================================
# 4. EVALUATE MODEL
# =====================================

def evaluate_model(model, X, y, dataset_name):

    predictions = model.predict(X)

    accuracy = accuracy_score(y, predictions)
    macro_f1 = f1_score(
        y,
        predictions,
        average="macro"
    )

    print(f"\n{dataset_name} RESULTS")
    print("=" * 40)
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro F1-score: {macro_f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(y, predictions))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y, predictions))

    return accuracy, macro_f1


# =====================================
# 5. SAVE TRAINED MODEL
# =====================================

def save_model(model, feature_columns):

    os.makedirs("models", exist_ok=True)

    model_data = {
        "model": model,
        "feature_columns": list(feature_columns),
        "classes": list(model.classes_)
    }

    joblib.dump(model_data, MODEL_PATH)

    print("\nMODEL SAVED SUCCESSFULLY")
    print("Location:", MODEL_PATH)


# =====================================
# 6. COMPLETE TRAINING PIPELINE
# =====================================

def train_and_evaluate():

    (
        X_train, X_val, X_held_out,
        y_train, y_val, y_held_out
    ) = prepare_model_data()

    print("\nTRAINING RANDOM FOREST...")
    
    model = create_model()
    model.fit(X_train, y_train)

    print("TRAINING COMPLETED!")

    evaluate_model(
        model,
        X_val,
        y_val,
        "VALIDATION"
    )

    evaluate_model(
        model,
        X_held_out,
        y_held_out,
        "HELD-OUT"
    )

    save_model(model, X_train.columns)

    return model


# =====================================
# 7. LOAD MODEL FOR FUTURE PREDICTIONS
# =====================================

def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Trained model not found. Train the model first."
        )

    model_data = joblib.load(MODEL_PATH)

    return model_data

# =====================================
# 8. PREDICT SIGN
# =====================================

def predict_sign(features):

    model_data = load_model()

    model = model_data["model"]
    feature_columns = model_data["feature_columns"]

    if len(features) != len(feature_columns):
        raise ValueError(
            f"Expected {len(feature_columns)} features, got {len(features)}"
        )

    prediction = model.predict([features])[0]
    confidence = max(model.predict_proba([features])[0])

    return prediction, confidence


# =====================================
# 8. MAIN
# =====================================

if __name__ == "__main__":
    train_and_evaluate()
