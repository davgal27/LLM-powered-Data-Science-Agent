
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

    # Perform auditing here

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

    # Perform auditing here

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

    # Perform auditing here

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