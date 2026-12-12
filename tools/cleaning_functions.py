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
                except (ValueError, TypeError):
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
    pk = schema["primary_key"] # series_id, territory, week start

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


# general strucutre (like 2 seperate for loops) was layed out in a conversation
# with chatGPT, specific details are my own
def audit_sus_values(context):
    data = context["data"]
    problems_found = {}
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
        "marketing_index": (0, 100), # marketing index seems to be capped at 100
        "social_mentions": (0, None),
        "user_rating": (0, 10), # 0-10
        "completion_rate": (0, 1), # only 11 rows where above 1, clearly range was meant to be 0-1
        "watch_hours": (0, None),
        "next_week_watch_hours": (0, None),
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

        violation_count = 0
        outlier_count = 0
        for value in data[name].dropna():
            try:
                num = float(value)
            except (ValueError, TypeError):
                continue

            if not math.isfinite(num):
                violation_count += 1
            elif lower_bound != None and num < lower_bound:
                violation_count += 1
            elif upper_bound != None and num > upper_bound:
                violation_count += 1

            elif name in outliers:
                outlier_lower, outlier_upper = outliers[name]
                if num < outlier_lower or num > outlier_upper:
                    outlier_count += 1

        # fill in the dictionaries 
        statistics[name] = {
            "valid_range": valid_ranges[name],
            "outlier_range": outliers.get(name),
            "violation_count": violation_count,
            "outlier_count": outlier_count
        }

        if violation_count > 0:
            problems_found[f"{name}_range_violations"] = violation_count

        if outlier_count > 0:
            problems_found[f"{name}_outliers"] = outlier_count

        numerical_results[f"{name}_range_violation_count"] = violation_count
        numerical_results[f"{name}_outlier_count"] = outlier_count

    return {
        "found_problem": bool(problems_found),
        "problems_found": problems_found,
        "current_row_count": len(data),
        "statistics": statistics,
        "numerical_results": numerical_results
    }

# throughout this function, chatGPT was continuously prompted for guidance in implementation
def audit_consistency(context):
    data = context["data"]
    problems_found = {}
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

        whitespace_count = 0
        empty_count = 0
        variations = {}

        for value in values:
            if not isinstance(value, str):
                continue

            if value != value.strip(): # can we strip without it changing?
                whitespace_count += 1

            if value.strip() == "": # did we strip to nothing?
                empty_count += 1
                continue # not a variation

            standard = value.strip().lower()

            if standard not in variations:
                variations[standard] = set() # variations = {"standard": set()

            variations[standard].add(value) # variations = {"standard": {"variation"}}

        variation_count = 0

        for variants in variations.values():
            if len(variants) > 1:
                variation_count += 1

        statistics[name] = {
            "whitespace_count": whitespace_count,
            "empty_count": empty_count,
            "variation_count": variation_count
        }

        if whitespace_count > 0:
            problems_found[f"{name}_whitespace"] = whitespace_count
        if empty_count > 0:
            problems_found[f"{name}_empty_strings"] = empty_count
        if variation_count > 0:
            problems_found[f"{name}_variations"] = variation_count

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

    inconsistent_dates_count = 0
    inconsistent_completion_count = 0
    inconsistent_weekday_count = 0
    inconsistent_service_count = 0
    inconsistent_territory_count = 0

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
                    inconsistent_weekday_count += 1

                if float(release_year) > date.year:
                    inconsistent_dates_count += 1
            except (ValueError, TypeError):
                pass 
        # 2
        try:
            if float(completion_rate) > 0 and float(watch_hours) == 0:
                inconsistent_completion_count += 1
        except (ValueError, TypeError):
            pass 

        # 4
        if pd.notna(service):
            if service not in available_services:
                inconsistent_service_count += 1

        if pd.notna(territory):
            if territory not in available_territories:
                inconsistent_territory_count += 1

    statistics["in_record_consistency"] = {
        "inconsistent_weekday_count": inconsistent_weekday_count,
        "inconsistent_dates_count": inconsistent_dates_count,
        "inconsistent_completion_count": inconsistent_completion_count,
        "inconsistent_service_count": inconsistent_service_count,
        "inconsistent_territory_count": inconsistent_territory_count
    }

    for name, count in statistics["in_record_consistency"].items():
        if count > 0:
            problems_found[name] = count 
        numerical_results[name] = count 

    # CROSS RECORD CONSISTENCY ============================================
    # do records referring to the same thing agree? 
    # besides primary key clashes, which we detect in other functoins,
    # here we focus that anything with an _id is consistent. 
        # series_id -> same id should have same facts (about the series!)
        # record_id -> same record id should have same facts (all of them!)


    # series id
    series_facts = ["series_title", "primary_genre", "release_year"]

    for fact in series_facts:
        inconsistencies = 0
        # group the records by series_id, check if theres more than one unique one (syntax by chatGPT)
        groups = data.groupby("series_id")[fact].nunique()

        # for count in groups:
        #     if count  >1:
        #         inconsistencies += 1
        # the above was mine; we avoid a nested for loop with the following:
        # (suggested from chatGPT)
        inconsistencies = int((groups > 1).sum())
        statistics[f"series_id_{fact}"] = inconsistencies
        numerical_results[f"series_id_{fact}_inconsistent_count"] = inconsistencies

        if inconsistencies > 0:
            problems_found[f"series_id_{fact}_inconsistencies"] = inconsistencies

    # record_id 
    unique_data = data.drop_duplicates()
    unique_data = unique_data.dropna(subset=["record_id"])

    inconsistencies = int(unique_data.duplicated(subset=["record_id"]).sum())
    statistics["record_id_inconsistencies"] = inconsistencies
    numerical_results["record_id_inconsistencies"] = inconsistencies

    if inconsistencies > 0:
        problems_found[f"record_id_inconsistencies"] = inconsistencies

    return {
        "found_problem": bool(problems_found),
        "problems_found": problems_found,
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
