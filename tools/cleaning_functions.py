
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
    pass

def audit_missing_vals(context):
    pass

def audit_duplicates(context):
    pass

def audit_sus_values(context):
    pass

def audit_consistency(context):
    pass

def audit_misleading_assoc(context):
    pass

def audit_time_dependencies(context):
    pass


# ========================================================
#                        CLEANING
# ========================================================

def clean_types(context):
    pass

def clean_missing_vals(context):
    pass

def clean_duplicates(context):
    pass

def clean_sus_values(context):
    pass

def clean_consistency(context):
    pass

def clean_misleading_assoc(context):
    pass

def clean_time_dependencies(context):
    pass


CLEANING_FUNCTIONS = {
    "clean_types": clean_types,
    "clean_missing_vals": clean_missing_vals,
    "clean_duplicates": clean_duplicates,
    "clean_sus_values": clean_sus_values,
    "clean_consistency": clean_consistency,
    "clean_misleading_assoc": clean_misleading_assoc,
    "clean_time_dependencies": clean_time_dependencies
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