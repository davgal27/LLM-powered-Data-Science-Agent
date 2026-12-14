import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from itertools import combinations
import seaborn

def specialisation_complete(context):
    completed_plots = set() # prevent 2 of the same plot counting as 2 separate plots by using a set 

    for entry in context["specialisation"]["specialisation_history"]:
        completed_plots.add(entry["action"]["name"])
    return len(completed_plots) >= 3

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

        usable_percentage = 0
        if len(data) > 0: # protect against div by 0 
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
            if not np.isfinite(value): # defensive check suggestion from chatGPT
                eda_statistics[name][stat_name] = None 
                continue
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
        usable_percentage = 0
        if len(data) > 0: # protect against div by 0 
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

        if expected_type not in ["integer", "float", "float_nullable", "boolean_as_0_1"]:# spotlight week is bool 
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
            if not np.isfinite(value): # defensive check 
                eda_statistics[pair_name][stat_name] = None 
                continue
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

def compact_eda(statistics):
    numerical = {}
    categorical = {}
    correlations = {}

    for name, stats in statistics["numerical"].items():
        numerical[name] = {
            "usable_percentage": stats["usable_percentage"],
            "mean": stats["mean"],
            "median": stats["median"],
            "skewness": stats["skewness"]
        }

    for name, stats in statistics["categorical"].items():
        categorical[name] = {
            "usable_percentage": stats["usable_percentage"],
            "unique_count": stats["unique_count"],
            "frequencies": stats["frequencies"]
        }

    for name, stats in statistics["correlations"].items():
        if "watch_hours" in name.split("_vs_"):
            correlations[name] = stats

    return {
        "numerical": numerical,
        "categorical": categorical,
        "correlations": correlations
    }

# note: something I found very useful for the plotting code, was having chatGPT generate an example
# of what I wanted to plot, and then having the plot infront of me as refernce whilst implementing
# most of the plotting code was repetition between the functions, however for issues like captions merging into the plot
# and fixing overall neatness, AI was used extensively. 



# Which genres attract proportionally more viewing hours? 
def plot_genre_hours(context):
    data = context["data"].copy()

    numerical_results = {}

    # 1): Prepare the data================================================
    data = data[["primary_genre", "watch_hours", "active_accounts"]].copy()
    for column in ["watch_hours", "active_accounts"]: # check by chatGPT
        data[column] = pd.to_numeric(data[column], errors = "coerce")
    # exclude missing and infinite values 
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna()
    # keep only valid observations 
    data = data[(data["watch_hours"] >= 0) & (data["active_accounts"] > 0)].copy()

    # 2) Calculate what you need to plot the data ================================================
    # atch hours per 1000 active accounts 
    data["normalised_hours"] = (data["watch_hours"] / data["active_accounts"] * 1000)
    # I use the median because from eda notebook I found normalised hours to be positively skewed
    genre_hours = data.groupby("primary_genre")["normalised_hours"].median()

    if len(genre_hours) < 2: # check from chatGPT
        raise ValueError("not enough genres for comparison")

    # 3) use the calculations for plotting ================================================
    genre_hours = genre_hours.sort_values(ascending=True)
    # create horizontal bar chart
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(
        genre_hours.index,
        genre_hours.values,
        color = "#0502AE"# last 2 digits are opacity 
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

    # 4) now store numerical results ================================================
    for genre, hours in genre_hours.items():
        numerical_results[f"genre_hours_{genre}_median"] = round(float(hours), 2)

    return {
        "plot_path": plot_path,
        "numerical_results": numerical_results
    }


# which streaming service has greater audience engagement relative to subscriber base?
def plot_service_engagement(context):
    data = context["data"].copy()

    numerical_results = {}

    # 1): Prepare the data ================================================
    data = data[["service", "territory", "watch_hours", "active_accounts"]].copy()
    for column in ["watch_hours", "active_accounts"]: # check by chatGPT
        data[column] = pd.to_numeric(data[column], errors = "coerce")
    # exclude missing and infinite values 
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna()
    # keep only valid observations 
    data = data[(data["watch_hours"] >= 0) & (data["active_accounts"] > 0)].copy()

    # 2) Calculate what you need to plot the data ================================================
    # watch hours per 1000 active accounts 
    data["normalised_hours"] = (data["watch_hours"] / data["active_accounts"] * 1000)
    # from EDA notebook we see positively skewed distributions, so we use median 
    service_hours = data.groupby(["territory", "service"])["normalised_hours"].median().unstack() 

    if not (service_hours.notna().sum(axis=1) >= 2).any():
        raise ValueError("Insufficient services for comparison.")

    # 3) use the calculations for plotting ================================================
    # create grouped vertical bar chart 
    fig, ax = plt.subplots(figsize=(10, 7))
    service_hours.plot.bar(
        ax = ax,
        color=["#0502AE", "#C50A07"],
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

    # 4) now store numerical results ================================================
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

    numerical_results = {}

    # 1): Prepare the data ================================================
    data = data[["primary_genre", "territory", "watch_hours", "active_accounts"]].copy()
    for column in ["watch_hours", "active_accounts"]: # check by chatGPT
        data[column] = pd.to_numeric(data[column], errors = "coerce")
    # exclude missing and infinite values 
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna()
    # keep only valid observations 
    data = data[(data["watch_hours"] >= 0) & (data["active_accounts"] > 0)].copy()

    # 2) Calculate what you need to plot the data ================================================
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

    genre_deviation = genre_deviation.dropna(axis=0, how="all")
    genre_deviation = genre_deviation.dropna(axis=1, how="all")

    if genre_deviation.shape[0] < 2 or genre_deviation.shape[1] < 2: # do we have less than 2 rows or less than 2 columns?
        raise ValueError("Insufficient genre-territory comparisons.")
    
    # 3) use the calculations for plotting ================================================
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

    # 4) now store numerical results ================================================
    for genre in genre_deviation.index:
        for territory in genre_deviation.columns:
            deviation = genre_deviation.loc[genre, territory]

            if pd.notna(deviation):
                numerical_results[f"genre_territory_{genre}_{territory}_deviation"] = round(float(deviation), 2)

    return {
        "plot_path": plot_path,
        "numerical_results": numerical_results
    }

# How does viewership change during the three weeks before and after a spotlight promotion?
def plot_spotlight_effect(context):
    data = context["data"].copy()

    numerical_results = {}

    # 1): Prepare the data================================================
    data = data[["series_id", "territory", "week_start", "watch_hours", "spotlight_week"]].copy()
    data["week_start"] = pd.to_datetime(data["week_start"], errors = "coerce") # convert dates 
    for column in ["watch_hours", "spotlight_week"]: # numerical checks
        data[column] = pd.to_numeric(data[column], errors = "coerce")
    # exclude missing and infinite values 
    data = data.replace([np.inf, -np.inf], np.nan)
    # data = data.dropna() -> dont do this here because we will later have stricter criteria on what to allow 

    # 2) Calculate what you need to plot the data ================================================
    relavant_weeks = [-3,-2,-1,0,1,2,3,4,5]
    # how many spotlight events do we have in total? 
    spotlight_count = int((data["spotlight_week"] == 1).sum())
    spotlight_rows = data[data["spotlight_week"] == 1]

    trajectories = [] # holds 7 points for each time there was a spotlight for any series 

    for _, event in spotlight_rows.iterrows():
        # get the observations for series x territory
        group_observ = data[
            (data["series_id"] == event["series_id"]) &
            (data["territory"] == event["territory"])
        ]
        group_observ = group_observ.sort_values("week_start")
        spotlight_date = event["week_start"]

        # now, we only want to plot valid 7 week windows: 
        if pd.isna(spotlight_date):
            continue
        if spotlight_date.weekday()!= 0:
            continue

        expected_weeks = [] # what we theoretically should have if the data is perfect
        for offset in relavant_weeks:
            expected_date = spotlight_date + pd.DateOffset(weeks=offset)# idea to use offset was mine, exact syntax from chatGPT
            expected_weeks.append(expected_date)

        window = group_observ[group_observ["week_start"].isin(expected_weeks)].copy() # what we actually have

        # ensure the window has 7 weeks, and there are no duplicate weeks 
        if len(window) != len(relavant_weeks):
            continue
        if window["week_start"].nunique() != len(relavant_weeks):
            continue
        # a few checks, mostly caught by chatGPT
        # check for missing or negative watch hours
        if window["watch_hours"].isna().any():
            continue
        if (window["watch_hours"] < 0).any():
            continue
        # ensure spotlight indicators are either 0 or 1
        if not window["spotlight_week"].isin([0, 1]).all():
            continue
        # ensure there is only one spotlight promotion within the window => this was the one I originally thought of.
        if window["spotlight_week"].sum() != 1:
            continue

        # our baseline is: what was viewership before anything happened? 
        baseline = window.iloc[:3]["watch_hours"].mean()
        # then we see during, and each subsequent week after, how much it shifted from this baseline 
        # avoid division by zero (chatGPT)
        if baseline <= 0:
            continue
        percentage_change = ((window["watch_hours"] - baseline) / baseline) * 100
        # store the seven percentage changes for this spotlight event
        trajectories.append(percentage_change.tolist())

    # ensure we have usable spotlight events
    if len(trajectories) == 0:
        raise ValueError("No valid spotlight windows found.")
    # show the median of all series 
    median_trajectory = np.median(trajectories, axis=0)


    # 3) use the calculations for plotting ================================================
    fig, ax = plt.subplots(figsize=(10, 7))
    # plot ech spotlight event 
    for trajectory in trajectories:
        ax.plot(
            relavant_weeks,
            trajectory,
            color="#7FBFF3",
            alpha=0.5,
            linewidth=1
        )
    # plot the median trajectory
    ax.plot(
        relavant_weeks,
        median_trajectory,
        color="#003F88",
        linewidth=3,
        marker="o",
        label="Median trajectory"
    )
    
    # vertical reference line indicating spotlight week
    ax.axvline(x=0, color="#E69F00", linestyle="--", label="Spotlight week")
    # horizontal reference line indicating baseline
    ax.axhline(y=0, color="grey", linestyle="--", label="Baseline")
    # configure title and axis labels
    ax.set_title("Viewership Before and After Spotlight Promotions")
    ax.set_xlabel("Weeks relative to spotlight promotion")
    ax.set_ylabel("Percentage change in watch hours from baseline (%)")
    ax.set_xticks(relavant_weeks)
    # remove unnecessary borders
    ax.spines[["top", "right"]].set_visible(False)
    # add figure caption
    fig.text(
        0.5, 0.02,
        "Individual spotlight trajectories and their median relative "
        "to the three-week pre-promotion baseline.",
        ha="center",
        fontsize=10
    )
    ax.grid(axis="x", alpha = 0.15)
    ax.set_axisbelow(True)
    ax.legend()
    # reserve space for the caption
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    # save the plot
    plot_path = os.path.join(context["output_dir"],"results", "spotlight_effect.png")
    fig.savefig(plot_path, dpi= 150)
    plt.close(fig)

    # 4) now store numerical results ================================================
    # number of spotlight events
    numerical_results["spotlight_total_events"] = spotlight_count
    numerical_results["spotlight_usable_events"] = len(trajectories)
    numerical_results["spotlight_excluded_events"] = spotlight_count - len(trajectories)

    # median percentage change for each relative week
    for week, change in zip(relavant_weeks, median_trajectory):
        numerical_results[f"spotlight_week_{week}_median_change"] = round(float(change), 2)

    return {
        "plot_path": plot_path,
        "numerical_results": numerical_results
    }

SPECIALISATION_FUNCTIONS = {
    "plot_genre_hours": plot_genre_hours,
    "plot_service_engagement": plot_service_engagement,
    "plot_genre_territory": plot_genre_territory,
    "plot_spotlight_effect": plot_spotlight_effect
}

SPECS_SPECS = {
    "plot_genre_hours": {
        "type": "function",
        "function": {
            "name": "plot_genre_hours",
            "description": (
                "Investigate which genres attract proportionally more viewing hours. "
                "Generate a ranked horizontal bar chart of median watch hours "
                "per 1,000 active accounts across genres. "
                "Requires reliable primary_genre, watch_hours and active_accounts."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False
            }
        }
    },

    "plot_service_engagement": {
        "type": "function",
        "function": {
            "name": "plot_service_engagement",
            "description": (
                "Investigate which streaming service achieves greater audience "
                "engagement relative to its subscriber base. "
                "Generate a grouped bar chart comparing median watch hours "
                "per 1,000 active accounts across services and territories. "
                "Requires reliable service, territory, watch_hours and active_accounts."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False
            }
        }
    },

    "plot_genre_territory": {
        "type": "function",
        "function": {
            "name": "plot_genre_territory",
            "description": (
                "Investigate how relative genre popularity varies across territories. "
                "Generate a heatmap showing percentage deviations in median "
                "normalised watch hours from each territory's median. "
                "Requires reliable primary_genre, territory, watch_hours "
                "and active_accounts."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False
            }
        }
    },

    "plot_spotlight_effect": {
        "type": "function",
        "function": {
            "name": "plot_spotlight_effect",
            "description": (
                "Investigate how viewership changes during the three weeks before "
                "and five weeks after a spotlight promotion. "
                "Generate a spaghetti plot of individual promotional trajectories "
                "and their median percentage change from the pre-promotion baseline. "
                "Requires reliable series_id, territory, week_start, watch_hours "
                "and spotlight_week, with complete and isolated promotional windows."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False
            }
        }
    }
}