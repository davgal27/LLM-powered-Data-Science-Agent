# eda provides general descriptive statistics to the LLM
# from this EDA, we then tell the LLM to choose which visualisation they would like to do,
# For each visualisation chosen, they have to specify which statistic influenced their decision

def eda_numerical(context):
    pass


def eda_categorical(context):
    pass


def eda_correlations(context):
    pass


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
