import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from itertools import combinations
import seaborn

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

# note: something I found very useful for the plotting code, was having chatGPT generate an example
# of what I wanted to plot, and then having the plot infront of me as refernce whilst implementing
# most of the plotting code was repetition between the functions, however for things like captions merging into the plot
# and overall neatness, AI was used extensively. 

# How does viewership change during the three weeks before and after a spotlight promotion?
def plot_spotlight_effect(context):
    data = context["data"].copy()
    schema = context["schema"]

    statistics = {}
    numerical_results = {}

    return {
        "plot_path": plot_path,
        "statistics": statistics,
        "numerical_results": numerical_results
    }

# Which genres attract proportionally more viewing hours? 
def plot_genre_hours(context):
    data = context["data"].copy()
    schema = context["schema"]

    numerical_results = {}

    # 1): Prepare the data
    data = data[["primary_genre", "watch_hours", "active_accounts"]].copy()
    for column in ["watch_hours", "active_accounts"]: # check by chatGPT
        data[column] = pd.to_numeric(data[column], errors = "coerce")
    # exclude missing and infinite values 
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna()
    # keep only valid observations 
    data = data[(data["watch_hours"] >= 0) & (data["active_accounts"] > 0)].copy()

    # 2) Calculate what you need to plot the data 
    # atch hours per 1000 active accounts 
    data["normalised_hours"] = (data["watch_hours"] / data["active_accounts"] * 1000)
    # I use the median because from eda notebook I found normalised hours to be positively skewed
    genre_hours = data.groupby("primary_genre")["normalised_hours"].median()

    # 3) use the calculations for plotting 
    genre_hours = genre_hours.sort_values(ascending=True)
    # create horizontal bar chart
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(
        genre_hours.index,
        genre_hours.values,
        color = "#0B07F3"# last 2 digits are opacity 
    )

    # display numerical values beside each bar (chatGPT gave syntax)
    ax.bar_label(ax.containers[0], fmt="%.2f", padding=4)

    # configure title and axis labels
    ax.set_title("Relative Viewership Across Genres")
    ax.set_xlabel("Median watch hours per 1,000 active accounts")
    ax.set_ylabel("Genre")

    # use a common zero baseline and leave space for labels
    ax.set_xlim(0, genre_hours.max() * 1.15)

    # remove unnecessary borders
    ax.spines[["top", "right"]].set_visible(False)

    # add figure caption
    fig.text(
        0.5, 0.02,
        "Genres ranked by median weekly watch hours per 1,000 active accounts.",
        ha="center",
        fontsize=10
    )

    ax.grid(axis="x", alpha = 0.4)
    ax.set_axisbelow(True)
    # reserve space for the caption
    fig.tight_layout(rect=(0, 0.06, 1, 1))

    # save the plot
    plot_path = os.path.join(context["output_dir"],"results", "genre_hours.png")

    fig.savefig(plot_path, dpi= 150)
    plt.close(fig)

    # 4) now store numerical results 
    for genre, hours in genre_hours.items():
        numerical_results[f"genre_hours_{genre}_median"] = round(float(hours), 2)

    return {
        "plot_path": plot_path,
        "numerical_results": numerical_results
    }

# which streaming service has greater audience engagement relative to subscriber base?
def plot_service_engagement(context):
    data = context["data"].copy()
    schema = context["schema"]

    numerical_results = {}

    # 1): Prepare the data
    data = data[["service", "territory", "watch_hours", "active_accounts"]].copy()
    for column in ["watch_hours", "active_accounts"]: # check by chatGPT
        data[column] = pd.to_numeric(data[column], errors = "coerce")
    # exclude missing and infinite values 
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna()
    # keep only valid observations 
    data = data[(data["watch_hours"] >= 0) & (data["active_accounts"] > 0)].copy()

    # 2) Calculate what you need to plot the data 
    # atch hours per 1000 active accounts 
    data["normalised_hours"] = (data["watch_hours"] / data["active_accounts"] * 1000)
    # from EDA notebook we see positively skewed distributions, so we use median 
    service_hours = data.groupby(["territory", "service"])["normalised_hours"].median().unstack() 

    # 3) use the calculations for plotting

    # create grouped vertical bar chart 
    fig, ax = plt.subplots(figsize=(10, 7))
    service_hours.plot.bar(
        ax = ax,
        color=["#0B07F3", "#F10300"],
        width = 0.75,
        rot = 0
    )

    # display numerical values beside each bar
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=4)

    # configure title and axis labels
    ax.set_title("Relative Audience Engagement Across Streaming Services")
    ax.set_xlabel("Territory")
    ax.set_ylabel("Median watch hours per 1,000 active accounts")

    # use a common zero baseline and leave space for labels
    ax.set_ylim(0, max(1, service_hours.max().max() * 1.15))

    # remove unnecessary borders
    ax.spines[["top", "right"]].set_visible(False)

    # identify streaming services
    ax.legend(title="Streaming Service")

    # add figure caption
    fig.text(
        0.5, 0.02,
        "Median weekly watch hours per 1,000 active accounts by service and territory.",
        ha="center",
        fontsize=10
    )

    ax.grid(axis="y", alpha=0.4)
    ax.set_axisbelow(True)
    # reserve space for the caption
    fig.tight_layout(rect=(0, 0.06, 1, 1))

    # save the plot
    plot_path = os.path.join(context["output_dir"], "results", "service_engagement.png")

    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    # 4) now store numerical results
    for territory in service_hours.index:
        for service in service_hours.columns:

            hours = service_hours.loc[territory, service]

            if pd.notna(hours):
                numerical_results[f"service_engagement_{territory}_{service}_median"] = round(float(hours), 2)

    return {
        "plot_path": plot_path,
        "numerical_results": numerical_results
    }
# How does genre popularity differ across territories? 
def plot_genre_territory(context):
    data = context["data"].copy()
    schema = context["schema"]

    numerical_results = {}

    # 1): Prepare the data
    data = data[["primary_genre", "territory", "watch_hours", "active_accounts"]].copy()
    for column in ["watch_hours", "active_accounts"]: # check by chatGPT
        data[column] = pd.to_numeric(data[column], errors = "coerce")
    # exclude missing and infinite values 
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna()
    # keep only valid observations 
    data = data[(data["watch_hours"] >= 0) & (data["active_accounts"] > 0)].copy()

    # 2) Calculate what you need to plot the data 
    # watch hours per 1000 active accounts 
    data["normalised_hours"] = (data["watch_hours"] / data["active_accounts"] * 1000)
    # # EDA showed positively skewed distributions of normalised watch hours across genre-territory combinations, 
    # which is why median was used once again 

    # calculate median normalised hours for each territory
    territory_hours = data.groupby("territory")["normalised_hours"].median()
    # calculate median normalised hours for each genre and territory
    genre_hours = data.groupby(["primary_genre", "territory"])["normalised_hours"].median().unstack()
    # calculate percentage deviation from territory median 
    territory_hours = territory_hours.replace(0, np.nan) # prevent division by zero (chatGPT suggestion)
    genre_deviation = ((genre_hours - territory_hours) / territory_hours) * 100
    
    # 3) use the calculations for plotting

    # symmetric colour scale centred at zero
    colour_limit = max(1, genre_deviation.abs().max().max())

    # create heatmap
    fig, ax = plt.subplots(figsize=(10, 7))

    seaborn.heatmap(
        genre_deviation,
        ax=ax,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-colour_limit,
        vmax=colour_limit,
        linewidths=0.5,
        cbar_kws={
            "label": "Deviation from territory median (%)"
        }
    )

    # configure title and axis labels
    ax.set_title("Relative Genre Popularity Across Territories")
    ax.set_xlabel("Territory")
    ax.set_ylabel("Genre")

    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)

    # add figure caption
    fig.text(
        0.5, 0.02,
        "Percentage deviation in median normalised watch hours "
        "from each territory's median.",
        ha="center",
        fontsize=10
    )

    # reserve space for the caption
    fig.tight_layout(rect=(0, 0.06, 1, 1))

    # save the plot
    plot_path = os.path.join(context["output_dir"], "results", "genre_territory.png")

    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    # 4) now store numerical results 
    for genre in genre_deviation.index:
        for territory in genre_deviation.columns:
            deviation = genre_deviation.loc[genre, territory]

            if pd.notna(deviation):
                numerical_results[f"genre_territory_{genre}_{territory}_deviation"] = round(float(deviation), 2)

    return {
        "plot_path": plot_path,
        "numerical_results": numerical_results
    }