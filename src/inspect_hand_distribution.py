
import pandas as pd

DATA_PATH = "data/archive (3)/combined_train_dataset.csv"

df = pd.read_csv(DATA_PATH)

for side in ["left", "right"]:

    columns = [
        f"{side}_lm{i}_{axis}"
        for i in range(21)
        for axis in ["x", "y", "z"]
    ]

    df[f"{side}_missing"] = (df[columns] == 0).all(axis=1)

    print(f"\n{side.upper()} HAND MISSING BY CLASS")
    print("=" * 40)

    result = df.groupby("label")[f"{side}_missing"].agg(
        ["sum", "count"]
    )

    result["percentage"] = (
        result["sum"] / result["count"] * 100
    ).round(2)

    print(result)

