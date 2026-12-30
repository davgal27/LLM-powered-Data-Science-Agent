# this variation randomly adds extra outliers and invald values. 
import pandas as pd 
import numpy as np
import random
import sys

BFN = 999999999 # flok bfg :) 

original_data = pd.read_csv(sys.argv[1])

valid_ranges = {
    "release_year": (1900, None),
    "active_accounts": (0, None),
    "season_number": (1, None),
    "spotlight_week": (0, 1),
    "marketing_index": (0, 120),
    "social_mentions": (0, None),
    "user_rating": (0, 10),
    "completion_rate": (0, 1),
    "next_week_watch_hours": (0, None),
    "watch_hours": (0, None),
    "following_week_buzz": (None, None)
}

# for the invalids (range violations)
invalid_values = {
    "release_year": 1565,
    "active_accounts": -200,
    "season_number": 0,
    "spotlight_week": 2, 
    "marketing_index": 1200,
    "social_mentions": -1,
    "user_rating": 100,
    "completion_rate": 10,
    "next_week_watch_hours": -1000,
    "watch_hours": -1000,
    "following_week_buzz": np.inf
}

# some columns cant have very high outliers, theyd end up as range violations
set_outliers= {
    "marketing_index": 120,
    "user_rating": 0, # 0 is probably rare than 10 
    "completion_rate": 1 
}

outlier_columns = [
    column for column in valid_ranges
    if column != "spotlight_week" # this is binary, cant really have "outliers" only invalid
]

def coordinate_lottery(data, level):
    available_rows = data.shape[0]

    if level == 1:
        rounds = 0.01 * available_rows
    elif level == 2:
        rounds = 0.05 * available_rows
    elif level == 3:
        rounds = 0.25 * available_rows
    else:
        raise ValueError("you wanted a higher level than 3?")

    chosen_coords = []
    chosen_rows = set()

    random.seed(2)

    while len(chosen_coords) < rounds:
        coord_row = random.choice(range(available_rows))

        if coord_row in chosen_rows:
            continue

        # alternate between putting an invalid and an outlier 
        if len(chosen_coords) % 2 == 0:
            column = random.choice(list(invalid_values))
        else:
            column = random.choice(outlier_columns)

        coord_col = data.columns.get_loc(column)
        value = data.iat[coord_row, coord_col]

        if pd.isna(value):
            continue
        current_val = float(value)
        lower, upper = valid_ranges[column] # get ranges 

        # skip values that are already invalid
        if not np.isfinite(current_val):
            continue
        if lower is not None and current_val < lower:
            continue
        if upper is not None and current_val > upper:
            continue

        chosen_coords.append((coord_row, coord_col))
        chosen_rows.add(coord_row)

    return chosen_coords


print("\n\n======= EXTRA SUSPISCIOUS VALUES VARIATION DATASET GENERATION =========")
print("A suspiscious value constitutes a value which is either a range violation, or simply an outlier")
print ("\nThis script adds suspiscious values to a set percentage of existing rows depending on the level specified")
print("Note: this adds suspiscious values onto what is ALREADY PRESENT in the dataset")
print("\nLevel 1: 1% \nLevel 2: 5% \nLevel 3: 25%\n")

levels = [1, 2, 3]

for level in levels:
    variation_data = original_data.copy()

    invalid_count = 0
    outlier_count = 0

    for index, (row, col) in enumerate(coordinate_lottery(original_data, level)):
        column = original_data.columns[col]

        if index % 2 == 0:
            variation_data.iat[row, col] = invalid_values[column]
            invalid_count += 1
        
        else:
            if column in set_outliers:
                variation_data.iat[row, col] = set_outliers[column]
            elif column in outlier_columns:
                current_val = float(original_data.iat[row, col])    
                variation_data.iat[row, col] = current_val * BFN
            outlier_count += 1

    print(f"\nLevel {level}")
    print("Introduced range violations:", invalid_count)
    print("Introduced intended outliers:", outlier_count)

    variation_data.to_csv(f"evidence/part_a_development/dataset_variations/suspicious_level_{level}.csv", index=False)