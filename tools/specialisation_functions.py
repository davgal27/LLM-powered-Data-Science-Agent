import math
import pandas as pd
import numpy as np

def eda_numerical(context):
    data = context["data"]
    schema = context["schema"]

    eda_statistics = {}
    numerical_results = {}

    # select numerical variables 
    for column in schema["columns"]:
        name = column["name"]
        expected_type = column["dtype"]

        if expected_type not in ["integer", "float", "float_nullable"]:
            continue # not to be worked on here 
        if name in schema["column_roles"]["identifier"]:
            continue # these are not viable numerical variables

        # how many usable values are left after the cleaning ?
        # this value will be an indicator for statistic relaibility, which influences 
        # the LLM decision on which visualisation / research question to pick

        # first obtain usable values for statistics
        usable_values = pd.to_numeric(data[name], errors = "coerce")
        usable_values = usable_values.replace([np.inf, -np.inf], np.nan) # check from chatGPT
        # now count: 
        usable_count = int(usable_values.count()) # pandas excludes na from the count function
        unusable_count = int(usable_values.isna().sum())

        usable_percentage = usable_count / len(data) * 100 # reliability score 

        # Descriptive statistics 
        eda_statistics[name] = {
            "usable_count": usable_count,
            "unusable_count": unusable_count,
            "usable_percentage": usable_percentage,
            "min": usable_values.min(),
            "max": usable_values.max(),
            "std": usable_values.std(),
            "q1": usable_values.quantile(0.25),
            "q3": usable_values.quantile(0.75),
            "iqr": usable_values.quantile(0.75) - usable_values.quantile(0.25),
            "mean": usable_values.mean(),
            "median": usable_values.median(),
            "mode": usable_values.mode(),
            "skewness": usable_values.skew(),
            "kurtosis": usable_values.kurt()
        }

        # populate numerical results for verification
        for stat_name, value in eda_statistics[name].items():
            value = round(float(value), 2) # prevent very long decimal points 
            eda_statistics[name][stat_name] = value
            numerical_results[f"eda_{name}_{stat_name}"] = value

    return {
        "eda_statistics": eda_statistics,
        "numerical_results": numerical_results
    }

    


def eda_categorical(context):
    pass


def eda_correlations(context):
    pass


# eda provides general descriptive statistics to the LLM
# from this EDA, we then tell the LLM to choose which visualisation they would like to do,
# For each visualisation chosen, they have to specify which statistic influenced their decision
# The LLM must also consider unresolved data quality problems from the cleaning phase.
# The LLM weighs analytical potential against data limitations to select a visualisation.
def eda(context):
    return {
        "numerical": eda_numerical(context),
        "categorical": eda_categorical(context),
        "correlations": eda_correlations(context)
    }



#Comparison: How does viewership change during the three weeks before and after a spotlight promotion?
def plot_comparison(context):
    pass


# Relationship: How are marketing activity and user ratings associated? 
def plot_relationship(context):
    pass


# Distribution: How does the distribution of weekly viewing hours across genres differ between territories?
def plot_distribution(context):
    pass


# Composition: Do services attract disproportionate viewing relative to their catalogue exposure?
def plot_composition(context):
    pass
