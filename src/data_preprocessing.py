
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split


TRAIN_PATH = "data/archive (3)/combined_train_dataset.csv"
TEST_PATH = "data/archive (3)/held_out_dataset.csv"

LABEL_COLUMN = "label"
VALIDATION_SIZE = 0.20
RANDOM_STATE = 42


def load_datasets():
    """Load training and held-out datasets."""

    train_data = pd.read_csv(TRAIN_PATH)
    held_out_data = pd.read_csv(TEST_PATH)

    return train_data, held_out_data


def validate_datasets(train_data, held_out_data):
    """Check dataset structure and data quality."""

    if LABEL_COLUMN not in train_data.columns:
        raise ValueError("Training dataset has no label column.")

    if LABEL_COLUMN not in held_out_data.columns:
        raise ValueError("Held-out dataset has no label column.")

    if list(train_data.columns) != list(held_out_data.columns):
        raise ValueError("Training and held-out columns do not match.")

    X = train_data.drop(columns=[LABEL_COLUMN])
    y = train_data[LABEL_COLUMN]

    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
        raise ValueError("Non-numeric feature columns found.")

    if X.isnull().values.any() or held_out_data.isnull().values.any():
        raise ValueError("Missing values detected.")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Non-finite training features detected.")

    if not np.isfinite(
        held_out_data.drop(columns=[LABEL_COLUMN]).to_numpy()
    ).all():
        raise ValueError("Non-finite held-out features detected.")

    if set(y.unique()) != set(held_out_data[LABEL_COLUMN].unique()):
        raise ValueError("Training and held-out classes do not match.")

    return X, y


def prepare_data():
    """Load, validate and split the training dataset."""

    train_data, held_out_data = load_datasets()

    X, y = validate_datasets(train_data, held_out_data)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("DATA PREPROCESSING COMPLETED")
    print("--------------------------------")
    print("Total training samples:", len(X))
    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Number of features:", X.shape[1])
    print("Number of classes:", y.nunique())

    print("\nTraining class distribution:")
    print(y_train.value_counts().sort_index())

    print("\nValidation class distribution:")
    print(y_val.value_counts().sort_index())

    print("\nHeld-out samples kept separate:", len(held_out_data))

    return X_train, X_val, y_train, y_val


if __name__ == "__main__":
    prepare_data()
