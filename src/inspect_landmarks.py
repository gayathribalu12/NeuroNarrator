
import pandas as pd

DATA_PATH = "data/archive (3)/combined_train_dataset.csv"

df = pd.read_csv(DATA_PATH)

print("LANDMARK DATA INSPECTION")
print("=" * 40)

for side in ["left", "right"]:

    columns = [
        f"{side}_lm{i}_{axis}"
        for i in range(21)
        for axis in ["x", "y", "z"]
    ]

    hand_data = df[columns]

    # Check whether all 63 values for a hand are zero
    all_zero_rows = (hand_data == 0).all(axis=1).sum()

    # Count individual zero values
    zero_values = (hand_data == 0).sum().sum()
    total_values = hand_data.size

    print(f"\n{side.upper()} HAND")
    print("-" * 30)

    print("Entire hand is zero:", all_zero_rows)
    print(
        "Percentage of zero values:",
        round((zero_values / total_values) * 100, 2),
        "%"
    )

    print("Minimum coordinate:", hand_data.min().min())
    print("Maximum coordinate:", hand_data.max().max())

print("\nInspection completed.")
