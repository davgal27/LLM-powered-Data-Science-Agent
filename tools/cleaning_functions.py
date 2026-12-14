import math
import pandas as pd
import numpy as np 
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor

def audit(context): # audit wrapper func
    results = {}

    for name, function in AUDIT_FUNCTIONS.items():
        results[name] = function(context)

    return results

def compact_audit(audit_results):
    compact_results = {}

    for name, result in audit_results.items():
        if result["found_problem"]:
            compact_results[name] = result["problems_found"]

    return compact_results
# developed largely with assistance of chatGPT 
def pending_audit(context):
    current_audit = context["data_audit"]["current_audit"]
    previous_strategies = {}
    pending = {}

    # Get the latest executed strategy for each problem
    for entry in context["data_audit"]["cleaning_history"]:
        previous_strategies.update(entry["applied_strategies"])

    # Identify problems still requiring a decision
    for name, result in current_audit.items():
        remaining = {}

        for problem, evidence in result["problems_found"].items():

            # Statistical outliers have already been assessed
            if problem.endswith("_outliers"):
                if previous_strategies.get(problem) == "retain":
                    continue

            remaining[problem] = evidence
        if remaining:
            pending[name] = remaining

    return pending

def compact_schema(schema):
    return {
        "primary_key": schema["primary_key"],
        "unit_of_observation": schema["unit_of_observation"],
        "column_roles": schema["column_roles"],
        "columns": [
            {
                key: value
                for key, value in column.items()
                if key != "definition"
            }
            for column in schema["columns"]
        ]
    }
# we might not be able to solve eveyrthing in 8 cleaning steps,
# so we append whatveer remains after the last audit as limitations
def problems_remain(context):
    limitations = compact_audit(context["data_audit"]["current_audit"])
    do_any_remain = bool(pending_audit(context))
    return do_any_remain, limitations


# ========================================================
#                        AUDITING 
# ========================================================

def audit_types(context):
    data = context["data"]
    problems_found = {}
    affected_indices = {}
    statistics = {}
    numerical_results = {}

    # schema reveals the types, so use that 
    schema = context["schema"]

    for column in schema["columns"]:
        name = column["name"]
        expected_type = column["dtype"]
        actual_type = str(data[name].dtype) # type of the column
        values = data[name].dropna() # cant check for incorrect types if theyre missing
        checked_values = len(values)

        valid_count = 0
        invalid_indices = []
        
        for index, value in values.items():
            previous_valid_count = valid_count
            if expected_type == "string":
                if isinstance(value, str):
                    valid_count += 1

            elif expected_type == "category":
                if isinstance(value, str):
                    valid_count += 1

            elif expected_type == "integer":
                if isinstance(value, (float,int)): # concept of checking both floats and int recommended by chatGPT
                    if value % 1 == 0: # we might have a float which is a valid integer (eg 100.0)
                        valid_count += 1

            elif expected_type == "float":
                if isinstance(value, (float, int)):
                        valid_count += 1

            elif expected_type == "float_nullable":
                if isinstance(value, (float, int)):
                        valid_count += 1

            elif expected_type == "date": # implementation assisted through chatGPT
                try:
                    pd.to_datetime(value, format="%Y-%m-%d")
                    valid_count += 1
                except (ValueError, TypeError):
                    pass

            elif expected_type == "boolean_as_0_1":
                if isinstance(value, (int, float)):
                    if value in [0, 1]:
                        valid_count += 1

            if valid_count == previous_valid_count: # no valids found
                invalid_indices.append(index)
        
        invalid_count = checked_values - valid_count

        # now populate the return
        statistics[name] = {
            "expected_type": expected_type,
            "actual_type": actual_type,
            "checked_values": checked_values,
            "valid_count": valid_count,
            "invalid_count": invalid_count
        }

        if invalid_count > 0:
            problems_found[f"{name}_type_mismatch"] = statistics[name]
            affected_indices[f"{name}_type_mismatch"] = invalid_indices
        
        numerical_results[f"{name}_invalid_type_count"] = invalid_count

    return {
        "found_problem": bool(problems_found),
        "problems_found": problems_found,
        "affected_indices": affected_indices,
        "current_row_count": len(data),
        "statistics": statistics,
        "numerical_results": numerical_results
    }

def audit_missing_vals(context):
    data = context["data"]
    problems_found = {}
    affected_indices = {}
    statistics = {}
    numerical_results = {}

    schema = context["schema"]

    for column in schema["columns"]:
        name = column["name"]
        expected_type = column["dtype"]
        missing_indices = []

        for index, value in data[name].items():
            if pd.isna(value):
                missing_indices.append(index)
        missing_count = len(missing_indices)
        missing_percentage = 0 # idea from chatGPT

        if len(data) > 0:
            missing_percentage = round(missing_count/len(data) *100, 2) # 2dp

        statistics[name] = {
            "missing_count": missing_count,
            "missing_percentage": missing_percentage
        }

        numerical_results[f"{name}_missing_count"] = missing_count

        # some columns like next_week_watch_hours, and following_week_buzz allow missing values
        # this is not necessarily a problem, since they are nullable
        if missing_count > 0 and expected_type != "float_nullable":
            problems_found[f"{name}_missing_values"] = statistics[name]
            affected_indices[f"{name}_missing_values"] = missing_indices
            # check the following for when were imputing
            if expected_type in ["integer", "float", "boolean_as_0_1"]:
                values = data[name].dropna()
                # exact syntax by chatGPT
                if pd.api.types.is_numeric_dtype(values) and len(values) > 0:
                    statistics[name]["mean"] = float(values.mean())
                    statistics[name]["median"] = float(values.median())
                    statistics[name]["skewness"] = float(values.skew())
        
    return {
        "found_problem": bool(problems_found),
        "problems_found": problems_found,
        "affected_indices": affected_indices,
        "current_row_count": len(data),
        "statistics": statistics,
        "numerical_results": numerical_results
    }

def audit_duplicates(context):
    data = context["data"]
    problems_found = {}
    affected_indices = {}
    statistics = {}
    numerical_results = {}

    schema = context["schema"]
    pk = schema["primary_key"] # series_id, territory, week start

    # we should identify two duplicates:
    # 1) exact duplicate (everything the same, including pk)
    # 2) pk duplicates (pk should be individual)

    exact_duplicates_count = int(data.duplicated().sum())
    exact_duplicate_indices = data[data.duplicated()].index.tolist()

    unique_data = data.drop_duplicates()

    pk_duplicates_count = int(unique_data.duplicated(subset = pk).sum())
    # syntax for the following line from chatGPT
    pk_duplicate_indices = unique_data[unique_data.duplicated(subset=pk, keep=False)].index.tolist()

    statistics = {
        "exact_duplicates": exact_duplicates_count,
        "primary_key_duplicates": pk_duplicates_count
    }

    if exact_duplicates_count > 0:
        problems_found["exact_duplicates"] = exact_duplicates_count
        affected_indices["exact_duplicates"] = exact_duplicate_indices

    if pk_duplicates_count > 0:
        problems_found["primary_key_duplicates"] = pk_duplicates_count
        affected_indices["primary_key_duplicates"] = pk_duplicate_indices


    numerical_results = {
        "exact_duplicate_count": exact_duplicates_count,
        "conflicting_key_duplicate_count": pk_duplicates_count
    }

    return {
        "found_problem": bool(problems_found),
        "problems_found": problems_found,
        "affected_indices": affected_indices,
        "current_row_count": len(data),
        "statistics": statistics,
        "numerical_results": numerical_results
    }


# general strucutre (like 2 seperate for loops) was layed out in a conversation
# with chatGPT, specific details are my own
def audit_sus_values(context):
    data = context["data"]
    problems_found = {}
    affected_indices = {}
    statistics = {}
    numerical_results = {}

    # we distinguish between:
    # 1) range violations (eg: a series released in 2030, or in the 1500s)
    # 2) outliers. The LLM decides on whether these are to keep or not 

    # first, what defines a range violation?
    valid_ranges = {
        "release_year": (1900, None),
        "active_accounts": (0, None),
        "season_number": (1, None),
        "spotlight_week": (0, 1), # yes or no 
        "marketing_index": (0, 120), # from schema, "roughly 1-100"
        "social_mentions": (0, None),
        "user_rating": (0, 10), # 0-10
        "completion_rate": (0, 1), # schema says this is a fraction, so cant be above 1 
        "next_week_watch_hours": (0, None),
        "watch_hours": (0, None),
        "following_week_buzz": (None, None)
    }

    # secondly, what defines an outlier?
    outliers = {}
    
    for name in valid_ranges: 
        lower_bound, upper_bound = valid_ranges[name]

        # spitlight_week is a yes or no, cant find outliers
        if name == "spotlight_week":
            continue
        else:
            # chatGPT suggestion I should have caught: 
            # exclude invalid values from influencing the bounds
            valid_values = []
            for value in data[name].dropna():
                try:
                    num = float(value)
                except (ValueError, TypeError):
                    continue

                # if any of these fails, continue; its invalid
                if math.isfinite(num) == False:
                    continue
                elif lower_bound != None and num < lower_bound:
                    continue
                elif upper_bound != None and num > upper_bound:
                    continue

                valid_values.append(num)

            values = pd.Series(valid_values)

            if len(values) == 0:
                continue

            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)
            iqr = q3 - q1

            lower_bound = q1 - 1.5 * iqr # tukey fences 
            upper_bound = q3 + 1.5 * iqr

            outliers[name] = (lower_bound, upper_bound)

    # now count occurences of range violations, and outliers 
    for name in valid_ranges:
        lower_bound, upper_bound = valid_ranges[name]

        violation_indices = []
        outlier_indices = []

        for index, value in data[name].dropna().items():
            try:
                num = float(value)
            except (ValueError, TypeError):
                continue

            if not math.isfinite(num):
                violation_indices.append(index)
            elif lower_bound != None and num < lower_bound:
                violation_indices.append(index)
            elif upper_bound != None and num > upper_bound:
                violation_indices.append(index)

            elif name in outliers:
                outlier_lower, outlier_upper = outliers[name]
                if num < outlier_lower or num > outlier_upper:
                    outlier_indices.append(index)

        violation_count = len(violation_indices)
        outlier_count = len(outlier_indices)

        # fill in the dictionaries 
        statistics[name] = {
            "valid_range": valid_ranges[name],
            "outlier_range": outliers.get(name),
            "violation_count": violation_count,
            "outlier_count": outlier_count
        }

        if violation_count > 0:
            problems_found[f"{name}_range_violations"] = violation_count
            affected_indices[f"{name}_range_violations"] = violation_indices

        if outlier_count > 0:
            problems_found[f"{name}_outliers"] = outlier_count
            affected_indices[f"{name}_outliers"] = outlier_indices

        numerical_results[f"{name}_range_violation_count"] = violation_count
        numerical_results[f"{name}_outlier_count"] = outlier_count
        

    return {
        "found_problem": bool(problems_found),
        "problems_found": problems_found,
        "affected_indices": affected_indices,        
        "current_row_count": len(data),
        "statistics": statistics,
        "numerical_results": numerical_results
    }

# throughout this function, chatGPT was continuously prompted for guidance in implementation
def audit_consistency(context):
    data = context["data"]
    problems_found = {}
    affected_indices = {}
    statistics = {}
    numerical_results = {}

    # we define 3 consistnecy checks:
    # 1) General consistency checks, which apply to any dataset
    # 2) Dataset specific cons. checks:
        # 2.1) in record consistency checks
        # 2.2) cross record consistnecy checks 
        
    # GENERAL CONSISTENCY =============================================
        # whitespace (eg: "   DOOM")
        # empty strings
        # variations in writing (eg: doom, Doom, DOOM)
    schema = context["schema"]

    for column in schema["columns"]:
        if column["dtype"] != "category":
            continue # we handle numerical inconsistency in audit_types

        name = column["name"]
        values = data[name].dropna()

        whitespace_indices = []
        empty_indices = []
        variation_indices = []
        variations = {}

        for index, value in values.items():
            if not isinstance(value, str):
                continue

            if value != value.strip(): # can we strip without it changing?
                whitespace_indices.append(index)

            if value.strip() == "": # did we strip to nothing?
                empty_indices.append(index)
                continue # not a variation

            standard = value.strip().lower()

            if standard not in variations:
                variations[standard] = {}

            variations[standard][index] = value 

        variation_count = 0

        for variants in variations.values():
            if len(set(variants.values())) > 1: # syntax from chatGPT
                variation_count += 1
                variation_indices.extend(variants) 

        whitespace_count = len(whitespace_indices)
        empty_count = len(empty_indices)

        statistics[name] = {
            "whitespace_count": whitespace_count,
            "empty_count": empty_count,
            "variation_count": variation_count
        }

        if whitespace_count > 0:
            problems_found[f"{name}_whitespace"] = whitespace_count
            affected_indices[f"{name}_whitespace"] = whitespace_indices

        if empty_count > 0:
            problems_found[f"{name}_empty_strings"] = empty_count
            affected_indices[f"{name}_empty_strings"] = empty_indices

        if variation_count > 0:
            problems_found[f"{name}_variations"] = variation_count
            affected_indices[f"{name}_variations"] = variation_indices

        numerical_results[f"{name}_whitespace_count"] = whitespace_count
        numerical_results[f"{name}_empty_count"] = empty_count
        numerical_results[f"{name}_variation_count"] = variation_count

    # IN RECORD CONSISTENCY ==================================
    # do values in a single row agree with each other? 
    # I identified some areas where inconsitency can arise:
        #1) week_start date before the release_year
        #2) positive completion rate, with zero watch hours 
        #3) week_start should always be monday 
        #4) service and territory must be within the available options (chatGPT pointed this out)

        # I was going to catch the case where we have zero accounts,
        # and positive watch hours, however, besides it being one less check to implement,
        # that people may be watching with no account, we aren't given info on the 
        # services themselves and their regulation. 

    available_services = schema["fictional_services"]
    available_territories = schema["territory_codes"]

    inconsistent_dates_indices = []
    inconsistent_completion_indices = []
    inconsistent_weekday_indices = []
    inconsistent_service_indices = []
    inconsistent_territory_indices = []

    # idea of the try/except structure from chatGPT
    # aswell as using float() to compare (done to ensure numerical values for comparison)
    for index, record in data.iterrows():
        # gather every value we need to compare 
        week_start = record["week_start"]
        release_year = record["release_year"]
        completion_rate = record["completion_rate"]
        watch_hours = record["watch_hours"]
        service = record["service"]
        territory = record["territory"]

        # start with 1 and 3 together 
        try: # get the date of the week
            date = pd.to_datetime(week_start, format = "%Y-%m-%d")
        except (ValueError, TypeError):
            date = None

        if pd.notna(date):
            try:
                if date.weekday() != 0: # pandas uses 0 as monday
                    inconsistent_weekday_indices.append(index)

                if float(release_year) > date.year:
                    inconsistent_dates_indices.append(index)
            except (ValueError, TypeError):
                pass 
        # 2
        try:
            if float(completion_rate) > 0 and float(watch_hours) == 0:
                inconsistent_completion_indices.append(index)
        except (ValueError, TypeError):
            pass 

        # 4
        if pd.notna(service):
            if service not in available_services:
                inconsistent_service_indices.append(index)

        if pd.notna(territory):
            if territory not in available_territories:
                inconsistent_territory_indices.append(index)

    statistics["in_record_consistency"] = {
        "inconsistent_weekday": len(inconsistent_weekday_indices),
        "inconsistent_dates": len(inconsistent_dates_indices),
        "inconsistent_completion": len(inconsistent_completion_indices),
        "inconsistent_service": len(inconsistent_service_indices),
        "inconsistent_territory": len(inconsistent_territory_indices)
    }

    if len(inconsistent_weekday_indices) > 0:
        affected_indices["inconsistent_weekday"] = inconsistent_weekday_indices
    if len(inconsistent_dates_indices) > 0:
        affected_indices["inconsistent_dates"] = inconsistent_dates_indices
    if len(inconsistent_completion_indices) > 0:
        affected_indices["inconsistent_completion"] = inconsistent_completion_indices
    if len(inconsistent_service_indices) > 0:
        affected_indices["inconsistent_service"] = inconsistent_service_indices
    if len(inconsistent_territory_indices) > 0:
        affected_indices["inconsistent_territory"] = inconsistent_territory_indices


    for name, count in statistics["in_record_consistency"].items():
        if count > 0:
            problems_found[name] = count 
        numerical_results[f"{name}_count"] = count 

    # CROSS RECORD CONSISTENCY ============================================
    # do records referring to the same thing agree? 
    # besides primary key clashes, which we detect in other functoins,
    # here we focus that anything with an _id is consistent. 
        # series_id -> same id should have same facts (about the series!)
        # record_id -> same record id should have same facts (all of them!)


    # series id
    series_facts = ["series_title", "primary_genre", "release_year"]

    for fact in series_facts:
        inconsistent_ids = []
        inconsistent_indices = []
        # group the records by series_id, check if theres more than one unique one (syntax by chatGPT)
        groups = data.groupby("series_id")[fact].nunique()

        for series_id, count in groups.items():
            if count > 1:
                inconsistent_ids.append(series_id)
        for index, series_id in data["series_id"].items():
            if series_id in inconsistent_ids:
                inconsistent_indices.append(index)

        inconsistencies = len(inconsistent_ids)

        statistics[f"series_id_{fact}"] = inconsistencies
        numerical_results[f"series_id_{fact}_inconsistent_count"] = inconsistencies

        if inconsistencies > 0:
            problems_found[f"series_id_{fact}_inconsistencies"] = inconsistencies
            affected_indices[f"series_id_{fact}_inconsistencies"] = inconsistent_indices

    # record_id 
    unique_data = data.drop_duplicates()
    unique_data = unique_data.dropna(subset=["record_id"])

    inconsistencies = int(unique_data.duplicated(subset=["record_id"]).sum())
    inconsistent_indices = unique_data[unique_data.duplicated(subset=["record_id"], keep=False)].index.tolist()
    
    statistics["record_id_inconsistencies"] = inconsistencies
    numerical_results["record_id_inconsistencies"] = inconsistencies

    if inconsistencies > 0:
        problems_found[f"record_id_inconsistencies"] = inconsistencies
        affected_indices["record_id_inconsistencies"] = inconsistent_indices


    return {
        "found_problem": bool(problems_found),
        "problems_found": problems_found,
        "affected_indices": affected_indices,
        "current_row_count": len(data),
        "statistics": statistics,
        "numerical_results": numerical_results
    }

# not exposed to the llm;
# an audit happens at the beginning of the run automatically
# LLM then reads audit report, and chooses a function from CLEANING
# after each call to cleaning, an audit happens once again automatically
AUDIT_FUNCTIONS = {
    "audit_types": audit_types,
    "audit_missing_vals": audit_missing_vals,
    "audit_duplicates": audit_duplicates,
    "audit_sus_values": audit_sus_values,
    "audit_consistency": audit_consistency
}
# ========================================================
#                        CLEANING
# ========================================================
# helper function to recieve the audit and know which indices to clean on 
# this way, the LLM does not need to go through the extra step of saying which indices
# it wants to clean; eg: it says clean columns_x y z , and cleaning function has the indices 
# it needs to clean, instead of the LLM saying clean column_x[indices], y[indices], ...
def get_affected_indices(context, audit_name, problem_key):
    current_audit = context["data_audit"]["current_audit"]
    affected_indices = current_audit[audit_name]["affected_indices"]

    if problem_key not in affected_indices:
        raise ValueError(f"{problem_key} not identified by the audit")

    return affected_indices[problem_key]

def clean_types(context, cleaning_plan):
    data = context["data"].copy()
    previous_row_count = len(data)
    actions = {}
    modifications = {}
    numerical_results = {}

    current_audit = context["data_audit"]["current_audit"]
    type_audit = current_audit["audit_types"]

    for instruction in cleaning_plan:
        column = instruction["column"]
        if column in actions: # prevent multiple strategies in one column
            raise ValueError("Column already addressed") # chatGPT suggestion
        strategy = instruction["strategy"]
        problem_key = f"{column}_type_mismatch"
        indices = get_affected_indices(context, "audit_types", problem_key)

        remaining_indices = [] # prevent attempting to remove a previously removed row
        for index in indices:
            if index in data.index:
                remaining_indices.append(index)
        indices = remaining_indices

        expected_type = type_audit["problems_found"][problem_key]["expected_type"]
        
        converted_count = 0
        failed_count = 0
        missing_count = 0
        removed_count = 0
        retained_count = 0

        if strategy == "convert":

            data[column] = data[column].astype(object) # prevent pandas rejecting assingments during conversion (chatGPT)
            for index in indices: 
                value = data.at[index,column]
                try: 
                    if expected_type in ["string", "category"]:
                        converted_value = str(value)

                    elif expected_type == "integer":
                        num = float(value)
                        if num % 1 != 0:
                            raise ValueError("Not a whole number")
                        converted_value = int(num)

                    elif expected_type in ["float", "float_nullable"]:
                        converted_value = float(value)

                    elif expected_type == "date":
                        converted_value = pd.to_datetime(value).strftime("%Y-%m-%d")

                    elif expected_type == "boolean_as_0_1":
                        num = float(value)
                        if num not in [0, 1]:
                            raise ValueError("Invalid boolean")
                        converted_value = int(num)
                    else:
                        raise ValueError("Unsupported data type")

                    if pd.isna(converted_value): # recommended by chatGPT
                        raise ValueError("Conversion produced a missing value")
                    
                    data.at[index, column] = converted_value
                    converted_count += 1
                
                except (ValueError, TypeError, OverflowError): # overflow error suggested by chatGPT
                    failed_count += 1
            data[column] = data[column].infer_objects() # pandas gets column type after conversion

        elif strategy == "set_missing": # then cleaned by imputation (clean missing vals)
            data.loc[indices, column] = float("nan")
            missing_count = len(indices)

        elif strategy == "remove":
            data = data.drop(index=indices)
            removed_count = len(indices)

        elif strategy == "retain":
            # do absolutely nothing! 
            retained_count = len(indices)

        else:
            raise ValueError("Invalid cleaning strategy")
        
        actions[column] = strategy


        modifications[column] = {
            "converted_count": converted_count,
            "failed_count": failed_count,
            "missing_count": missing_count,
            "removed_count": removed_count,
            "retained_count": retained_count
        }
        numerical_results[f"{column}_converted_count"] = converted_count
        numerical_results[f"{column}_failed_count"] = failed_count
        numerical_results[f"{column}_set_missing_count"] = missing_count
        numerical_results[f"{column}_removed_count"] = removed_count
        numerical_results[f"{column}_retained_count"] = retained_count

    context["data"] = data # update the context (chatGPT reminded me to do this)

    return {
        "actions": actions,
        "modifications": modifications,
        "previous_row_count": previous_row_count,
        "new_row_count": len(context["data"]),
        "numerical_results": numerical_results
    }

# Regression, kNN implementations adapted from 
# https://medium.com/@Cambridge_Spark/tutorial-introduction-to-missing-data-imputation-4912b51c34eb
def clean_missing_vals(context, cleaning_plan):
    data = context["data"].copy()
    previous_row_count = len(data)

    actions = {}
    modifications = {}
    numerical_results = {}

    for instruction in cleaning_plan:
        column = instruction["column"]

        if column in actions:
            raise ValueError("Column already addressed")

        strategy = instruction["strategy"]
        problem_key = f"{column}_missing_values"

        indices = get_affected_indices(context, "audit_missing_vals", problem_key)

        remaining_indices = []

        for index in indices:
            if index in data.index:
                remaining_indices.append(index)

        indices = remaining_indices

        imputed_count = 0
        failed_count = 0
        removed_count = 0
        retained_count = 0

        # I'm not sure if all these imputation strategies are overkill,
        # however i find the decision of how to impute a value quite interesting
        # so I did my best to include as many methods as I could find 

        if strategy == "mean":
            imputed_value = data[column].mean()
            data.loc[indices, column] = imputed_value

        elif strategy == "median":
            imputed_value = data[column].median()
            data.loc[indices, column] = imputed_value

        elif strategy == "mode":
            modes = data[column].mode()

            if len(modes) > 0:
                imputed_value = modes.iloc[0]
                data.loc[indices, column] = imputed_value
        
        elif strategy == "ratio": 
            reference_column = instruction["reference_column"]
            observed = data[[column, reference_column]].dropna()

            sum_y = observed[column].sum()
            sum_x = observed[reference_column].sum()

            if sum_x == 0: # check from chatGPT
                raise ValueError("div by zero error")

            ratio = sum_y/sum_x

            for index in indices:
                x = data.at[index, reference_column]
                if pd.notna(x): #only attempt imputation if reference is available (chatGPT suggestion)
                    imputed_values = ratio * x 
                    data.at[index,column] = imputed_values# successfully impute 

        elif strategy == "regression":
            reference_column = instruction["reference_column"]
            observed = data[[column, reference_column]].dropna()

            if len(observed) < 2: # check from chatGPT: need 2 for it to be linear
                raise ValueError("Insufficient obervations for regression")

            missing_reference = data.loc[indices, [reference_column]].dropna()

            X = observed[[reference_column]]
            y = observed[column]

            lm = LinearRegression().fit(X, y)
            if len(missing_reference) > 0: # validation from chatGPT
                imputed_values = lm.predict(missing_reference)
                data.loc[missing_reference.index, column] = imputed_values

        # random hot_deck instead of NN hot deck due to time constraints
        # https://kflisikowsky.github.io/Descriptive_Statistics/wrangling/#how-to-deal-with-missing-data
        elif strategy == "hot_deck":
            non_null_values = data[column].dropna().values
            if len(non_null_values) == 0: # check from chatGPT
                raise ValueError("No available donor values")
            data[column] = data[column].apply(lambda x: np.random.choice(non_null_values) if pd.isna(x) else x)

        elif strategy == "knn":
            predictors = instruction["predictors"]
            observed = data[predictors + [column]].dropna()

            if len(observed) < 3:
                raise ValueError("Insufficient observations for kNN") # like for regression
            
            knn = KNeighborsRegressor(3, weights="distance")
            model_3nn = knn.fit(observed.loc[:, predictors], observed.loc[:, column])

            missing_data = data.loc[indices, predictors].dropna()

            if len(missing_data) > 0: # same check as for regresion
                imputed_values = model_3nn.predict(missing_data)
                data.loc[missing_data.index, column] = imputed_values

        elif strategy == "remove":
            data = data.drop(index=indices)
            removed_count = len(indices)

        elif strategy == "retain":
            # do nothing once again 
            retained_count = len(indices)

        else:
            raise ValueError("Invalid cleaning strategy")

        if strategy not in ["remove", "retain"]:
            for index in indices:
                if pd.isna(data.at[index, column]): #check by chatGPT
                    failed_count += 1
                else:
                    imputed_count += 1

        actions[column] = strategy
        modifications[column] = {
            "imputed_count": imputed_count,
            "failed_count": failed_count,
            "removed_count": removed_count,
            "retained_count": retained_count
        }

        numerical_results[f"{column}_imputed_count"] = imputed_count
        numerical_results[f"{column}_imputation_failed_count"] = failed_count
        numerical_results[f"{column}_removed_count"] = removed_count
        numerical_results[f"{column}_retained_count"] = retained_count

    context["data"] = data

    return {
        "actions": actions,
        "modifications": modifications,
        "previous_row_count": previous_row_count,
        "new_row_count": len(context["data"]),
        "numerical_results": numerical_results
    }

def clean_duplicates(context, cleaning_plan):
    data = context["data"].copy()
    previous_row_count = len(data)

    actions = {}
    modifications = {}
    numerical_results = {}

    pk = context["schema"]["primary_key"]

    for instruction in cleaning_plan:
        problem_key = instruction["problem"]

        if problem_key in actions:
            raise ValueError("Problem already addressed")

        indices = get_affected_indices(context, "audit_duplicates", problem_key)

        remaining_indices = []
        for index in indices:
            if index in data.index:
                remaining_indices.append(index)
        indices = remaining_indices

        removed_count = 0

        if problem_key == "exact_duplicates":
            data = data.drop(index = indices)# from the audit we mark the first seen as False
            removed_count = len(indices)

        elif problem_key == "primary_key_duplicates":
            if data.duplicated().any(): # check if any duplicates remain (chatGPT caught this)
                raise ValueError("Remove exact duplicates first") # prevent mixing duplicate removal counts 
            
            remove_indices = data[data.duplicated(subset=pk, keep="first")].index.tolist()

            data = data.drop(index=remove_indices)
            removed_count = len(remove_indices)

        else:
            raise ValueError("Invalid duplicate problem")

        actions[problem_key] = "keep_first"


        modifications[problem_key] = {
            "removed_count": removed_count,
        }

        numerical_results[f"{problem_key}_removed_count"] = removed_count

    context["data"] = data

    return {
        "actions": actions,
        "modifications": modifications,
        "previous_row_count": previous_row_count,
        "new_row_count": len(context["data"]),
        "numerical_results": numerical_results
    }

def clean_sus_values(context, cleaning_plan):
    data = context["data"].copy()
    previous_row_count = len(data)
    actions = {}
    modifications = {}
    numerical_results = {}

    for instruction in cleaning_plan:
        column = instruction["column"]
        problem = instruction["problem"]

        problem_key = f"{column}_{problem}"

        if problem_key in actions:
            raise ValueError("Problem already addressed")

        indices = get_affected_indices(context, "audit_sus_values", problem_key)

        remaining_indices = []
        for index in indices:
            if index in data.index:
                remaining_indices.append(index)

        indices = remaining_indices

        removed_count = 0
        retained_count = 0

        # Out of range: automatic removal
        # Outlier: may be retained, may be removed, up to the LLM
        if problem == "range_violations":
            strategy = "remove"
            data = data.drop(index=indices)
            removed_count = len(indices)

        elif problem == "outliers":
            strategy = instruction["strategy"]

            if strategy == "remove":
                data = data.drop(index=indices)
                removed_count = len(indices)

            elif strategy == "retain":
                retained_count = len(indices)

            else:
                raise ValueError("Invalid strategy")

        else:
            raise ValueError("Invalid problem")

        actions[problem_key] = strategy

        modifications[problem_key] = {
            "removed_count": removed_count,
            "retained_count": retained_count
        }

        numerical_results[f"{problem_key}_removed_count"] = removed_count
        numerical_results[f"{problem_key}_retained_count"] = retained_count

    context["data"] = data

    return {
        "actions": actions,
        "modifications": modifications,
        "previous_row_count": previous_row_count,
        "new_row_count": len(context["data"]),
        "numerical_results": numerical_results
    }

def clean_consistency(context, cleaning_plan):
    data = context["data"].copy()
    previous_row_count = len(data)

    actions = {}
    modifications = {}
    numerical_results = {}
    warnings = []

    for instruction in cleaning_plan:
        problem_key = instruction["problem"]
        # Only allow strategy selection when it is called for 
        if problem_key in ["inconsistent_completion","record_id_inconsistencies"]:
            if "strategy" not in instruction:
                print(f"[WARNING]: LLM did not provide a required strategy for {problem_key}")
                raise ValueError(f"A strategy is required for {problem_key}")
        elif "strategy" in instruction:
            warning = f"[WARNING]: LLM provided an unnecessary strategy for {problem_key}. Using predetermined strategy instead."
            warnings.append(warning)
            print(f"[WARNING]: {warning}")

        if problem_key in actions:
            raise ValueError("Problem already addressed")

        indices = get_affected_indices(context, "audit_consistency", problem_key)

        remaining_indices = []

        for index in indices:
            if index in data.index:
                remaining_indices.append(index)

        indices = remaining_indices

        corrected_count = 0
        missing_count = 0
        removed_count = 0
        retained_count = 0

        # GENERAL CONSISTENCY ==================================================
            #1) whitespace: strip all whitespace 
            #2) Empty strings: send to the imputer 
            #3) Category variations: standardise capitalisation and whitespace
                # according to format seen in dataset 
        
        # endswith, remove suffix idea from chatGPT
        if problem_key.endswith("_whitespace"):
            column = problem_key.removesuffix("_whitespace")
            strategy = "strip"

            for index in indices:
                value = data.at[index, column]
                data.at[index, column] = value.strip() # actually remove it 
                corrected_count += 1

        elif problem_key.endswith("_empty_strings"):
            column = problem_key.removesuffix("_empty_strings")
            strategy = "set_missing"

            data.loc[indices, column] = float("nan")
            missing_count = len(indices)

        elif problem_key.endswith("_variations"):
            column = problem_key.removesuffix("_variations")
            strategy = "standardise"

            for index in indices:
                value = data.at[index, column]

                if isinstance(value, str):
                    standardised_value = value.strip()

                    if column == "primary_genre":
                        standardised_value = standardised_value.title()
                    elif column == "territory":
                        standardised_value = standardised_value.upper()
                    elif column == "service":
                        for service in context["schema"]["fictional_services"]:
                            if standardised_value.lower() == service.lower(): # if te spelling matches
                                standardised_value = service

                    if value != standardised_value:
                        data.at[index,column] = standardised_value # fix whatever you find to be non standard
                        corrected_count += 1 
                    
        # IN RECORD CONSISTENCY =========================================================
            #1) Week_start before release_year: remove inconsistent records
            #2) Positive completion rate with zero watch hours: remove or retain (LLM chooses)
            #3) Week_start not a Monday: remove 
            #4) service and territory: correct if possible, otherwise remove 

        elif problem_key == "inconsistent_dates":
            strategy = "remove"
            data = data.drop(index = indices)
            removed_count = len(indices)

        elif problem_key == "inconsistent_completion":
            strategy = instruction["strategy"]

            if strategy == "remove":
                data = data.drop(index=indices)
                removed_count = len(indices)

            elif strategy == "retain":
                retained_count = len(indices)

            else:
                raise ValueError("Invalid strategy")

        elif problem_key == "inconsistent_weekday":
            strategy = "remove"

            data = data.drop(index=indices)
            removed_count = len(indices)

        elif problem_key == "inconsistent_service":
            strategy = "correct_or_remove"

            # similar logic to before when checking for variations 
            for index in indices:
                value = data.at[index, "service"]
                matched = False

                if isinstance(value, str):
                    for service in context["schema"]["fictional_services"]:
                        if value.strip().lower() == service.lower():
                            # we can technically do more rigorous testing like checking for 
                            # spelling mistakes, however I did not have enough time 
                            if value != service:
                                data.at[index, "service"] = service
                                corrected_count += 1

                            matched = True
                            break

                if not matched:
                    data = data.drop(index=index)
                    removed_count += 1

        elif problem_key == "inconsistent_territory": 
            strategy = "correct_or_remove"

            for index in indices:
                value = data.at[index, "territory"]
                matched = False

                if isinstance(value, str):
                    for territory in context["schema"]["territory_codes"]:
                        if value.strip().lower() == territory.lower():
                            if value != territory:
                                data.at[index, "territory"] = territory
                                corrected_count += 1

                            matched = True
                            break
                if not matched:
                    data = data.drop(index = index)
                    removed_count += 1

        
        # CROSS RECORD CONSISTNECY ===================================
            #1) Series_id: use most frequent value found 
            #2) # record_id: remove or retain (LLM decides)

        # chatGPT assited throughout this 
        elif problem_key in [
            "series_id_series_title_inconsistencies",
            "series_id_primary_genre_inconsistencies",
            "series_id_release_year_inconsistencies"
        ]:
            strategy = "mode" # most commmon value 

            column = problem_key.removeprefix("series_id_")
            column = column.removesuffix("_inconsistencies")

            # from the audit, get the series id, and have only one of it 
            affected_series = data.loc[indices, "series_id"].unique()

            for series_id in affected_series:
                records = data.loc[data["series_id"] == series_id]
                mode = records[column].mode()
                # mode of pandas can return more than one if there are equal occurences
                correct_value = mode.iloc[0]  # so choose the first one, it shouldnt matter

                for index in records.index:
                    value = data.at[index, column]

                    if pd.notna(value) and value != correct_value: # not na check from chatGPT
                        data.at[index, column] = correct_value
                        corrected_count += 1

        elif problem_key == "record_id_inconsistencies":
            strategy = instruction["strategy"]

            if strategy == "remove":
                data = data.drop(index=indices)
                removed_count = len(indices)

            elif strategy == "retain":
                retained_count = len(indices)

            else:
                raise ValueError("Invalid strategy")

        else: raise ValueError("you tried to solve an unknown consistency problem")
        actions[problem_key] = strategy

        modifications[problem_key] = {
            "corrected_count": corrected_count,
            "missing_count": missing_count,
            "removed_count": removed_count,
            "retained_count": retained_count
        }

        numerical_results[f"{problem_key}_corrected_count"] = corrected_count
        numerical_results[f"{problem_key}_set_missing_count"] = missing_count
        numerical_results[f"{problem_key}_removed_count"] = removed_count
        numerical_results[f"{problem_key}_retained_count"] = retained_count

    context["data"] = data

    return {
        "actions": actions,
        "modifications": modifications,
        "previous_row_count": previous_row_count,
        "new_row_count": len(context["data"]),
        "numerical_results": numerical_results,
        "warnings": warnings
    }


CLEANING_FUNCTIONS = {
    "clean_types": clean_types,
    "clean_missing_vals": clean_missing_vals,
    "clean_duplicates": clean_duplicates,
    "clean_sus_values": clean_sus_values,
    "clean_consistency": clean_consistency
}

# after implementing the specs for clean_types, 
# I asked chatGPT to implement the rest, and then verified them visually, 
# since the structure is exactly the same 
CLEANING_SPECS = {
    "clean_types": {
        "type": "function",
        "function": {
            "name": "clean_types",
            "description": (
                "Resolve data type mismatches identified by the audit. "
                "Choose an appropriate cleaning strategy for each affected column."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "cleaning_plan": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "column": {
                                    "type": "string",
                                    "description": "Column with a type mismatch identified by audit_types"
                                },
                                "strategy": {
                                    "type": "string",
                                    "enum": [
                                        "convert",
                                        "set_missing",
                                        "remove",
                                        "retain"
                                    ]
                                }
                            },
                            "required": ["column", "strategy"],
                            "additionalProperties": False
                        },
                        "minItems": 1
                    }
                },
                "required": ["cleaning_plan"],
                "additionalProperties": False

            }
        }
    },
    
    "clean_missing_vals": {
        "type": "function",
        "function": {
            "name": "clean_missing_vals",
            "description": (
                "Address missing values identified by audit_missing_vals. "
                "Choose a suitable imputation strategy based on the data. "
                "Alternatively, remove affected records or retain missing values. "
                "Ratio and regression require reference_column. "
                "KNN requires predictors."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "cleaning_plan": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "column": {
                                    "type": "string",
                                    "description": "Column with missing values identified by audit_missing_vals."
                                },
                                "strategy": {
                                    "type": "string",
                                    "enum": [
                                        "mean",
                                        "median",
                                        "mode",
                                        "ratio",
                                        "regression",
                                        "hot_deck",
                                        "knn",
                                        "remove",
                                        "retain"
                                    ]
                                },
                                "reference_column": {
                                    "type": "string",
                                    "description": "Numeric reference column required for ratio or regression."
                                },
                                "predictors": {
                                    "type": "array",
                                    "description": "Numeric predictor columns required for knn.",
                                    "items": {
                                        "type": "string"
                                    },
                                    "minItems": 1,
                                    "uniqueItems": True
                                }
                            },
                            "required": ["column", "strategy"],
                            "additionalProperties": False
                        },
                        "minItems": 1
                    }
                },
                "required": ["cleaning_plan"],
                "additionalProperties": False
            }
        }
    },

    "clean_duplicates": {
        "type": "function",
        "function": {
            "name": "clean_duplicates",
            "description": (
                "Remove duplicates identified by audit_duplicates, "
                "keeping the first occurrence. "
                "Exact duplicates must be addressed before primary key duplicates."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "cleaning_plan": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "problem": {
                                    "type": "string",
                                    "enum": [
                                        "exact_duplicates",
                                        "primary_key_duplicates"
                                    ]
                                }
                            },
                            "required": ["problem"],
                            "additionalProperties": False
                        },
                        "minItems": 1
                    }
                },
                "required": ["cleaning_plan"],
                "additionalProperties": False
            }
        }
    },

    "clean_sus_values": {
        "type": "function",
        "function": {
            "name": "clean_sus_values",
            "description": (
                "Address suspicious values identified by audit_sus_values. "
                "Range violations are automatically removed. "
                "For statistical outliers, choose whether to remove or retain them. "
                "Outliers are not necessarily errors and may represent legitimate observations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "cleaning_plan": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "column": {
                                    "type": "string",
                                    "description": "Column with suspicious values identified by audit_sus_values."
                                },
                                "problem": {
                                    "type": "string",
                                    "enum": [
                                        "range_violations",
                                        "outliers"
                                    ]
                                },
                                "strategy": {
                                    "type": "string",
                                    "description": "Required when addressing outliers.",
                                    "enum": [
                                        "remove",
                                        "retain"
                                    ]
                                }
                            },
                            "required": ["column", "problem"],
                            "additionalProperties": False
                        },
                        "minItems": 1
                    }
                },
                "required": ["cleaning_plan"],
                "additionalProperties": False
            }
        }
    },

    "clean_consistency": {
        "type": "function",
        "function": {
            "name": "clean_consistency",
            "description": (
                "Address inconsistencies identified by audit_consistency. "
                "Use the exact problem keys provided by the audit. "
                "Only provide a strategy for inconsistent_completion "
                "and record_id_inconsistencies. "
                "For all other problems, provide only the problem key. "
                "Python determines their correction strategy."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "cleaning_plan": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "problem": {
                                    "type": "string",
                                    "description": (
                                        "Exact problem key identified by audit_consistency."
                                    )
                                },
                                "strategy": {
                                    "type": "string",
                                    "description": (
                                        "ONLY provide for inconsistent_completion and "
                                        "record_id_inconsistencies. "
                                        "DO NOT provide for any other problem."
                                    ),
                                    "enum": ["remove", "retain"]
                                }
                            },
                            "required": ["problem"],
                            "additionalProperties": False
                        },
                        "minItems": 1
                    }
                },
                "required": ["cleaning_plan"],
                "additionalProperties": False
            }
        }
    }
}
