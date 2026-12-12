import math
import pandas as pd
import numpy as np
from scipy.stats import shapiro
from itertools import combinations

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
            "skewness": usable_values.skew(),
            "kurtosis": usable_values.kurt()
        }

        # populate the 2 dicts (numerical results + the statistics)
        for stat_name, value in eda_statistics[name].items():
            value = round(float(value), 2) # prevent very long decimal points 
            eda_statistics[name][stat_name] = value
            numerical_results[f"eda_{name}_{stat_name}"] = value

    return {
        "eda_statistics": eda_statistics,
        "numerical_results": numerical_results
    }


def eda_categorical(context):
    data = context["data"]
    schema = context["schema"]

    eda_statistics = {}
    numerical_results = {}

    # select categorical variables 
    for column in schema["columns"]:
        name = column["name"]
        expected_type = column["dtype"]

        if expected_type not in ["category", "boolean_as_0_1"]:
            continue # not to be worked on here 

        # first obtain usable values for statistics
        usable_values = data[name]

        # now count: 
        usable_count = int(usable_values.count()) # pandas excludes na from the count function
        unusable_count = int(usable_values.isna().sum())
        usable_percentage = usable_count / len(data) * 100 # reliability score 

        # Descriptive statistics 
        eda_statistics[name] = {
            "usable_count": usable_count,
            "unusable_count": unusable_count,
            "usable_percentage": usable_percentage,
            "unique_count": usable_values.nunique(), # i was using .unique, which chatGPT caught as a mistake
            "frequencies": usable_values.value_counts(),
            "relative_frequencies": usable_values.value_counts(normalize=True) * 100,
            "mode": usable_values.mode().tolist(),
        }

        # populate the 2 dicts (numerical results + the statistics)
        # structure of the following assisted from chatGPT
        for stat_name, value in eda_statistics[name].items():
            if stat_name == "mode":
                continue 

            if stat_name in ["frequencies", "relative_frequencies"]: # these have nested values, we need to extract them 
                category_results = {}

                for category, category_value in value.items():
                    category_value = round(float(category_value),2 )
                    category_results[str(category)] = category_value
                    numerical_results[f"eda_{name}_{stat_name}_{category}"] = category_value

                eda_statistics[name][stat_name] = category_results 

            else: # repeat like in numerical eda 
                value = round(float(value), 2) # prevent very long decimal points 
                eda_statistics[name][stat_name] = value
                numerical_results[f"eda_{name}_{stat_name}"] = value

    return {
        "eda_statistics": eda_statistics,
        "numerical_results": numerical_results
    }


def eda_correlations(context):
    data = context["data"]
    schema = context["schema"]

    eda_statistics = {}
    numerical_results = {}
    numerical_data = {}

    # select numerical variables 
    for column in schema["columns"]:
        name = column["name"]
        expected_type = column["dtype"]

        if expected_type not in ["integer", "float", "float_nullable"]:
            continue # not to be worked on here 

        if name in schema["column_roles"]["identifier"]:
            continue

        # first obtain usable values for statistics
        usable_values = pd.to_numeric(data[name], errors = "coerce")
        usable_values = usable_values.replace([np.inf, -np.inf], np.nan)

        numerical_data[name] = usable_values # populate numerical_data for each column

    # calculate correlations for every unique pair of numerical variables
    for var1, var2 in combinations(numerical_data, 2): # use of combinations from itertools suggest from chatGPT
        pair_name = f"{var1}_vs_{var2}"

        # Descriptive statistics
        # originally, I was going to do a test of normality (shapiro-wilk) to see if pearson
        # or spearman was more sufficient to provide; however, providing both gives LLM abit more 
        # of a decision to make, besides the relationship between spearman and person having 
        # some information in and of itself. This also comes with the indirect benefit of less to do :) 

        eda_statistics[pair_name] = {
            "pearson": numerical_data[var1].corr(numerical_data[var2], method="pearson"),
            "spearman": numerical_data[var1].corr(numerical_data[var2], method="spearman")
        }

        # populate the 2 dicts (numerical results + the statistics)
        for stat_name, value in eda_statistics[pair_name].items():
            value = round(float(value), 2)
            eda_statistics[pair_name][stat_name] = value
            numerical_results[f"eda_{pair_name}_{stat_name}"] = value

    return {
        "eda_statistics": eda_statistics,
        "numerical_results": numerical_results
    }



# eda provides general descriptive statistics to the LLM
# from this EDA, we then tell the LLM to choose which visualisation they would like to do,
# For each visualisation chosen, they have to specify which statistic influenced their decision
# The LLM must also consider unresolved data quality problems from the cleaning phase.
# The LLM weighs analytical potential against data limitations to select a visualisation.
def eda(context):
    numerical = eda_numerical(context)
    categorical = eda_categorical(context)
    correlations = eda_correlations(context)

    numerical_results = {}

    numerical_results.update(numerical["numerical_results"])
    numerical_results.update(categorical["numerical_results"])
    numerical_results.update(correlations["numerical_results"])

    return {
        "eda_statistics": {
            "numerical": numerical["eda_statistics"],
            "categorical": categorical["eda_statistics"],
            "correlations": correlations["eda_statistics"]
        },
        "numerical_results": numerical_results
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
