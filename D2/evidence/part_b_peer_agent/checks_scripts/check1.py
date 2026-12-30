'''
CLAIM: Findings show variability in watch hours across territories and weeks. (request 5)

We aim to investigate:
Do the findings support the LLM's claim that watch hours vary across territories and weeks?

=============================================================================================

To get a fair insight to this claim, we need to see what numbers the LLM recieved before making the claim:

The agent's generated report, under "## Findings" in summary.md, states:
- Finding 1:
    Across 28 observed weeks, median watch_hours ranged from
    51553 to 77477 (first: 57490, last: 67231).

- Finding 4:
    Territory median watch_hours ranged from 2797.8 to 270240.

These Python-generated findings were returned in the executed select_investigation outcome (request 4),
and subsequently supplied to the LLM in request 5.

=============================================================================================

For fair comparison, we must apply any exclusion rules previously performed beforehand during EDA:

According to the executed tool's reported results:

- Missing observation keys:          0
- Invalid observation keys:         12
- Conflicting observation keys:      0
- Redundant exact copies:          28
- Missing watch_hours:            214
- Invalid watch_hours:             13

Total excluded: 267
Observations used: 4969

After verifying that post the post-exclusion dataset matches the above, we calculate:
    1) The weekly watch_hour median
    2) The territorial watch hour median

'''

import pandas as pd
import sys
import math
import matplotlib.pyplot as plt
from pathlib import Path

# luckily, every single check can be adapted from my agent's audit functions 
def apply_exclusions(data, remove_duplicates=True):
    filtered_data = data.copy()
    prim_key = ["series_id", "territory", "week_start"]

    # 1) Missing keys - adapted from audit_missing_vals()
    missing_key_indices = []
    for key in prim_key:
        for index, value in filtered_data[key].items():
            if pd.isna(value): # EXACT COPY from my audit
                if index not in missing_key_indices:
                    missing_key_indices.append(index)

    print("Missing keys:", len(missing_key_indices))
    filtered_data = filtered_data.drop(index=missing_key_indices)

    # 2) invalid keys - adapted from audit_consistency()
    invalid_key_indices = []
    for index, record in filtered_data.iterrows():
        week_start = record["week_start"]
        territory = record["territory"]

        try:
            date = pd.to_datetime(week_start, format="%Y-%m-%d")
        except (ValueError, TypeError):
            date = None

        if pd.notna(date):
            if date.weekday() != 0: # Monday is 0
                invalid_key_indices.append(index)

        if pd.notna(territory):
            if territory not in ["ES", "GB", "MT", "US"]:
                if index not in invalid_key_indices:
                    invalid_key_indices.append(index)

    print("Invalid keys:", len(invalid_key_indices))
    filtered_data = filtered_data.drop(index=invalid_key_indices)


    # 3) Conflicting keys - adapted from audit_duplicates()
    # we also need to find a way to ignore the duplicates and only find conflicts (for check 2!)
    # chatGPT was used for some of the syntax and logic
    no_dup_data = filtered_data.drop_duplicates() # work without the duplicates

    conflicts = no_dup_data[no_dup_data.duplicated(subset=prim_key, keep=False)] # get true conflicts
    conflicting_keys = set(conflicts[prim_key].itertuples(index=False, name=None)) # and their keys

    conflicting_indices = []
    for index, record in filtered_data.iterrows():
        key = (record["series_id"], record["territory"], record["week_start"])
        if key in conflicting_keys:
            conflicting_indices.append(index)

    print("Rows with conflicting keys:", len(conflicting_indices))
    filtered_data = filtered_data.drop(index=conflicting_indices)

    # 4) Exact duplicates - adapted from audit_duplicates()
    exact_duplicates_count = int(filtered_data.duplicated().sum())
    print("Exact duplicates:", exact_duplicates_count)
    if remove_duplicates == True:
        filtered_data = filtered_data.drop_duplicates()


    # 5) Missing watch_hours -adapted from audit_missing_vals()
    missing_hours_indices = []
    for index, value in filtered_data["watch_hours"].items():
        if pd.isna(value):
            missing_hours_indices.append(index)

    print("Missing watch_hours:", len(missing_hours_indices))
    filtered_data = filtered_data.drop(index=missing_hours_indices)


    # 6) Invalid watch_hours - adapted from audit_sus_values()
    invalid_hours_indices = []
    for index, value in filtered_data["watch_hours"].items():
        if pd.isna(value):
            continue # dont handle missing values here 
        try:
            num = float(value)
        except (ValueError, TypeError):
            continue
        if not math.isfinite(num) or num < 0:
            invalid_hours_indices.append(index)

    print("Invalid watch_hours:", len(invalid_hours_indices))
    filtered_data = filtered_data.drop(index=invalid_hours_indices)
    print("Rows remaining:", len(filtered_data))


    return filtered_data

def calculate_week_variability(data):
    weekly_wh_medians = []
    weeks = sorted(data["week_start"].unique())
    for week in weeks:
        weekly_wh_medians.append((data[data["week_start"] == week]["watch_hours"]).median())
    return weekly_wh_medians # return a list we can take from

def calculate_territory_variability(data):
    territory_wh_medians = []
    territories = sorted(data["territory"].unique())
    for territory in territories:
        territory_wh_medians.append((data[data["territory"] == territory]["watch_hours"]).median())
    return territory_wh_medians # also a list 


def run_check1(data):
    filtered_data = apply_exclusions(data)
    weekly_wh_medians = calculate_week_variability(filtered_data)
    territory_wh_medians = calculate_territory_variability(filtered_data)

    print("\nWEEKLY VARIABILITY")

    print("First week:", weekly_wh_medians[0], "| Peer: 57490")
    print("Last week:", weekly_wh_medians[-1], "| Peer: 67231")
    print("Lowest median:", min(weekly_wh_medians), "| Peer: 51553")
    print("Highest median:", max(weekly_wh_medians), "| Peer: 77477")

    print("\nTERRITORY VARIABILITY")
    print("Lowest median:", min(territory_wh_medians), "| Peer: 2797.8")
    print("Highest median:", max(territory_wh_medians), "| Peer: 270240")

    # the claim is that watch hours varies by weeks...
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(weekly_wh_medians)
    axes[0].set_xlabel("Week")
    axes[0].set_ylabel("Median watch_hours")
    axes[0].set_title("Weekly Median watch_hours")

    # ... and by territory 
    territories = sorted(filtered_data["territory"].unique())
    axes[1].bar(territories, territory_wh_medians)
    axes[1].set_xlabel("Territory")
    axes[1].set_ylabel("Median watch_hours")
    axes[1].set_title("Territory Median watch_hours")

    plt.tight_layout()
    # save the figures
    output_dir = Path(__file__).parent / "figures_generated"
    output_dir.mkdir(exist_ok=True)

    plt.savefig(output_dir / "check1_variability.png", dpi=150)
    plt.show()