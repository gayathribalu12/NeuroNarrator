
import pandas as pd

FILES = {
    "Training": "data/archive (3)/combined_train_dataset.csv",
    "Held-out": "data/archive (3)/held_out_dataset.csv"
}

for dataset_name, path in FILES.items():

    df = pd.read_csv(path)

    print("\n", "=" * 50)
    print(dataset_name.upper())
    print("=" * 50)

    for side in ["left", "right"]:

        columns = [
            f"{side}_lm{i}_{axis}"
            for i in range(21)
            for axis in ["x", "y", "z"]
        ]

        df[f"{side}_missing"] = (
            df[columns] == 0
        ).all(axis=1)

        print(f"\n{side.upper()} HAND MISSING (%)")

        result = (
            df.groupby("label")[f"{side}_missing"]
            .mean()
            .mul(100)
            .round(2)
        )

        print(result.to_string())
