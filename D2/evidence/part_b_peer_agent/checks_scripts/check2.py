'''
QUESTIONABLE CLEANING DECISION:
- Retaining exact duplicates.

In request 2, the LLM chose to retain duplicates.

The agent executed resolve_duplicates with action "retain", so, consequently
no rows were removed.

We aim to investigate whether retaining these observations could distort
the numerical findings or affect later analyses.

Conveniently, the previous check provided a baseline of weekly and territory
medians calculated after excluding unusable observations.

To investigate, we will thus compare the weekly watch hour, and territorial watch hour medians as follows:

1) The B2.1 results, with all EDA exclusions applied.
2) The same exclusions, but retaining exact duplicates.

We will compare the resulting medians and plots to determine
whether this decision affects the reported variability.

We also check how retaining duplicates inflates total watch hours
'''

from check1 import apply_exclusions, calculate_week_variability, calculate_territory_variability
import pandas as pd
import sys
import matplotlib.pyplot as plt
from pathlib import Path

def run_check2(data):
    baseline = apply_exclusions(data)
    keep_duplicates = apply_exclusions(data, remove_duplicates=False)

    # medians using check 1 funcs
    baseline_weekly = calculate_week_variability(baseline)
    baseline_territory = calculate_territory_variability(baseline)

    duplicates_weekly = calculate_week_variability(keep_duplicates)
    duplicates_territory = calculate_territory_variability(keep_duplicates)

    #compare the two scenarios
    scenarios = [
        ("Baseline", baseline, baseline_weekly, baseline_territory),
        ("Keep duplicates", keep_duplicates, duplicates_weekly, duplicates_territory)
    ]

    for name, dataset, weekly, territory in scenarios:
        print("\n", name)
        print("Rows:", len(dataset))
        print("First weekly median:", weekly[0])
        print("Last weekly median:", weekly[-1])
        print("Lowest weekly median:", min(weekly))
        print("Highest weekly median:", max(weekly))
        print("Lowest territory median:", min(territory))
        print("Highest territory median:", max(territory))
        print("Total watch_hours:", dataset["watch_hours"].sum())

    # check the effect of retaining duplicates on total watch_hours
    difference = keep_duplicates["watch_hours"].sum() - baseline["watch_hours"].sum()
    percentage = difference / baseline["watch_hours"].sum() * 100

    print("\nEFFECT OF DUPLICATE RETENTION")
    print("Additional watch_hours:", difference)
    print("Percentage increase:", percentage)


    # Compare the weekly and territory medians visually
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # weekly variation plot
    axes[0].plot(baseline_weekly, label="Baseline")
    axes[0].plot(duplicates_weekly, label="Keep duplicates", linestyle="--")
    axes[0].set_xlabel("Week")
    axes[0].set_ylabel("Median watch_hours")
    axes[0].set_title("Weekly Median watch_hours")
    axes[0].legend()

    # territory variation plot (as a percentage change from baseline)
    territories = sorted(baseline["territory"].unique())
    territory_changes = []

    for index in range(len(territories)):
        original = baseline_territory[index]
        with_dups = duplicates_territory[index]
        percentage = (with_dups - original) / original * 100
        territory_changes.append(percentage)

    axes[1].bar(territories, territory_changes)
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set_xlabel("Territory")
    axes[1].set_ylabel("Change in median watch_hours (%)")
    axes[1].set_title("Effect of Retaining Duplicates by Territory")

    plt.tight_layout()
    output_dir = Path(__file__).parent / "figures_generated"
    output_dir.mkdir(exist_ok=True)

    plt.savefig(output_dir / "check2_duplicate_retention.png", dpi=150)
    plt.show()

