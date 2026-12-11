import math
import pandas as pd
def audit(context): # audit wrapper func
    results = {}

    for name, function in AUDIT_FUNCTIONS.items():
        results[name] = function(context)

    return results

# we might not be able to solve eveyrthing in 8 cleaning steps,
# so we append whatveer remains after the last audit as limitations
def problems_remain(current_audit):
    limitations = {}
    do_any_remain = False

    for name, result in current_audit.items():
        if result["found_problem"]:
            do_any_remain = True
            limitations[name] = result["problems_found"]

    return do_any_remain, limitations


# ========================================================
#                        AUDITING 
# ========================================================

def audit_types(context):
    data = context["data"]
    problems_found = {}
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
        
        for value in values:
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
                except ValueError:
                    pass

            elif expected_type == "boolean_as_0_1":
                if isinstance(value, (int, float)):
                    if value in [0, 1]:
                        valid_count += 1
        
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
        
        numerical_results[f"{name}_invalid_type_count"] = invalid_count

    return {
        "found_problem": bool(problems_found),
        "problems_found": problems_found,
        "current_row_count": len(data),
        "statistics": statistics,
        "numerical_results": numerical_results
    }

def audit_missing_vals(context):
    data = context["data"]
    problems_found = {}
    statistics = {}
    numerical_results = {}

    schema = context["schema"]

    for column in schema["columns"]:
        name = column["name"]
        expected_type = column["dtype"]
        missing_count = int(data[name].isna().sum())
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
        
    return {
        "found_problem": bool(problems_found),
        "problems_found": problems_found,
        "current_row_count": len(data),
        "statistics": statistics,
        "numerical_results": numerical_results
    }

def audit_duplicates(context):
    data = context["data"]
    problems_found = {}
    statistics = {}
    numerical_results = {}

    schema = context["schema"]
    pk = schema["primary_key"] # identifier 

    # we should identify two duplicates:
    # 1) exact duplicate (everything the same, including pk)
    # 2) pk duplicates (pk should be individual)

    exact_duplicates_count = int(data.duplicated().sum())

    unique_data = data.drop_duplicates()

    pk_duplicates_count = int(unique_data.duplicated(subset = pk).sum())

    statistics = {
        "exact_duplicates": exact_duplicates_count,
        "primary_key_duplicates": pk_duplicates_count
    }

    if exact_duplicates_count > 0:
        problems_found["exact_duplicates"] = exact_duplicates_count
    if pk_duplicates_count > 0:
        problems_found["primary_key_duplicates"] = pk_duplicates_count


    numerical_results = {
        "exact_duplicate_count": exact_duplicates_count,
        "conflicting_key_duplicate_count": pk_duplicates_count
    }
    return {
        "found_problem": bool(problems_found),
        "problems_found": problems_found,
        "current_row_count": len(data),
        "statistics": statistics,
        "numerical_results": numerical_results
    }

def audit_sus_values(context):
    data = context["data"]
    problems_found = {}
    statistics = {}
    numerical_results = {}

    # Perform auditing here

    return {
        "found_problem": bool(problems_found),
        "problems_found": problems_found,
        "current_row_count": len(data),
        "statistics": statistics,
        "numerical_results": numerical_results
    }

def audit_consistency(context):
    data = context["data"]
    problems_found = {}
    statistics = {}
    numerical_results = {}

    # Perform auditing here

    return {
        "found_problem": bool(problems_found),
        "problems_found": problems_found,
        "current_row_count": len(data),
        "statistics": statistics,
        "numerical_results": numerical_results
    }

def audit_misleading_assoc(context):
    data = context["data"]
    problems_found = {}
    statistics = {}
    numerical_results = {}

    # Perform auditing here

    return {
        "found_problem": bool(problems_found),
        "problems_found": problems_found,
        "current_row_count": len(data),
        "statistics": statistics,
        "numerical_results": numerical_results
    }

def audit_time_dependencies(context):
    data = context["data"]
    problems_found = {}
    statistics = {}
    numerical_results = {}

    # Perform auditing here

    return {
        "found_problem": bool(problems_found),
        "problems_found": problems_found,
        "current_row_count": len(data),
        "statistics": statistics,
        "numerical_results": numerical_results
    }


# ========================================================
#                        CLEANING
# ========================================================

def clean_types(context):
    data = context["data"]
    previous_row_count = len(data)
    actions = {}
    modifications = {}
    numerical_results = {}

    # Perform cleaning here

    return {
        "actions": actions,
        "modifications": modifications,
        "previous_row_count": previous_row_count,
        "new_row_count": len(context["data"]),
        "numerical_results": numerical_results
    }

def clean_missing_vals(context):
    data = context["data"]
    previous_row_count = len(data)
    actions = {}
    modifications = {}
    numerical_results = {}

    # Perform cleaning here

    return {
        "actions": actions,
        "modifications": modifications,
        "previous_row_count": previous_row_count,
        "new_row_count": len(context["data"]),
        "numerical_results": numerical_results
    }

def clean_duplicates(context):
    data = context["data"]
    previous_row_count = len(data)
    actions = {}
    modifications = {}
    numerical_results = {}

    # Perform cleaning here

    return {
        "actions": actions,
        "modifications": modifications,
        "previous_row_count": previous_row_count,
        "new_row_count": len(context["data"]),
        "numerical_results": numerical_results
    }

def clean_sus_values(context):
    data = context["data"]
    previous_row_count = len(data)
    actions = {}
    modifications = {}
    numerical_results = {}

    # Perform cleaning here

    return {
        "actions": actions,
        "modifications": modifications,
        "previous_row_count": previous_row_count,
        "new_row_count": len(context["data"]),
        "numerical_results": numerical_results
    }

def clean_consistency(context):
    data = context["data"]
    previous_row_count = len(data)
    actions = {}
    modifications = {}
    numerical_results = {}

    # Perform cleaning here

    return {
        "actions": actions,
        "modifications": modifications,
        "previous_row_count": previous_row_count,
        "new_row_count": len(context["data"]),
        "numerical_results": numerical_results
    }

CLEANING_FUNCTIONS = {
    "clean_types": clean_types,
    "clean_missing_vals": clean_missing_vals,
    "clean_duplicates": clean_duplicates,
    "clean_sus_values": clean_sus_values,
    "clean_consistency": clean_consistency,
}
CLEANING_SPECS = {
    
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
    "audit_consistency": audit_consistency,
    "audit_misleading_assoc": audit_misleading_assoc,
    "audit_time_dependencies": audit_time_dependencies
}