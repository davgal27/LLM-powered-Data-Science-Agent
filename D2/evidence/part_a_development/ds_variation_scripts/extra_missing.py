# this variation randomly removes values from columns
import pandas as pd 
import numpy as np
import random
import sys
original_data = pd.read_csv(sys.argv[1])

def get_current_missingness(data):
    available_rows = data.shape[0]
    available_cols = data.shape[1]
    available_cells = available_rows * available_cols

    missing_count = 0
    for column in data.columns:
        for value in data[column]:
            if pd.isna(value):
                missing_count += 1

    missing_percentage = (missing_count / available_cells) * 100

    return round(missing_percentage, 2)

    
def coordinate_lottery(data, level):
    available_rows = data.shape[0]
    available_cols = data.shape[1]
    available_cells = available_rows * available_cols

    if level == 1:
        rounds = 0.05 * available_cells
    elif level == 2:
        rounds = 0.15 * available_cells
    elif level == 3:
        rounds = 0.45 * available_cells
    else:
        raise ValueError("you wanted a higher level than 3?")
    
    chosen_coords = set()

    random.seed(2)  
    while len(chosen_coords) < rounds:
        coord_row = random.choice(range(available_rows))
        coord_col = random.choice(range(available_cols))
        coord = (coord_row, coord_col)
        value = data.iat[coord_row, coord_col]

        if coord not in chosen_coords and not pd.isna(value):
            chosen_coords.add(coord)
    
    return chosen_coords 

# now apply the functions 
print("\n\n======= MISSINGNESS VARIATION DATASET GENERATION =========")
print ("\nThis script adds a set missingness percentage depending on the level specified")
print("Note: this adds missingess onto what is ALREADY PRESENT in the dataset")
print("\nLevel 1: 5% \nLevel 2: 15% \nLevel 3: 45%\n\n")

print(f"Original missingness: {get_current_missingness(original_data)}%")
levels = [1, 2, 3]

for level in levels:
    variation = original_data.copy()
    for row, col in coordinate_lottery(original_data, level):
        variation.iat[row, col] = np.nan # make it missing
    print(f"Level {level} missingness: {get_current_missingness(variation)}%")
    variation.to_csv(f"evidence/part_a_development/dataset_variations/missing_level_{level}.csv", index=False)