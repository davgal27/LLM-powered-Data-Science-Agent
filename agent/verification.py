import json
# verification file serves the following purposes: 
# 1) numerically verify what the llm puts out with python
# 2) to critically check the decisions the llm makes every stpe
    # The cleaning decisions
    # the specialisation decisions


# checking model generated numerical assertions by "running the numbers"
def run_the_numbers(what_python_gave, what_the_llm_gave):
    unsupported_assertions = {}

    for operation, llm_number in what_the_llm_gave.items():
        if type(llm_number) not in (int, float): # idea for check from chatGPT
            unsupported_assertions[operation] = "Invalid numerical value"

        elif operation not in what_python_gave:
            unsupported_assertions[operation] = "warning: no supported evidence via python"

        elif llm_number!= what_python_gave[operation]:
            unsupported_assertions[operation] = {
                "what_llm_gave:": llm_number,
                "what_python_gave": what_python_gave[operation]
            }

    #return if there where any mismatches, if so, which they where 
    if unsupported_assertions: # does the dictionary have anything in it?
        return False, unsupported_assertions # false -> something did not match
    else:
        return True, unsupported_assertions
    
def numerical_verification(final_answer, what_python_gave):

    # numerical assertion checking during the final answer
    has_numerical_results = False # check if we need to perform numerical assertion in the first place
    for value in what_python_gave.values():
        if type(value) in (int, float):
            has_numerical_results = True
            break
    what_the_llm_gave = None

    if "NUMERICAL_RESULTS:" in final_answer:
        try:
            #json load the split so that its saved as a dict instead of a string
            what_the_llm_gave = json.loads(final_answer.split("NUMERICAL_RESULTS:", 1)[-1].strip())

            # check if llm gave a dictionary, and if so, not an empty one (idea for these checks from chatGPt)
            if not isinstance(what_the_llm_gave, dict): 
                final_answer += (f"WARNING: numerical results invalid (not a dictionary!)")

            elif what_the_llm_gave == {}: 
                if has_numerical_results:
                    final_answer += (f"\nWARNING: the numerical results dictionary is empty!") 
                else:
                    final_answer += (f"\nNo numerical results to verify")
            else: 
                is_verified, unsupported_assertions = run_the_numbers(what_python_gave, what_the_llm_gave)
                if is_verified == False:
                    final_answer += (f"\nWARNING: Unsupported numerical assertions: {unsupported_assertions}")
                else:
                    final_answer += "\nSUCCESS: All reported numerical results of the LLM match the python outputs."

        except json.JSONDecodeError as err:
            final_answer += "\nWARNING: model provided incorrect formatting for numerical results"
    
    else:
        if has_numerical_results: 
            final_answer += "\nWARNING: the model did not provide numerical results"
        else:
            final_answer += "\nNo Numerical results to verify"

    return final_answer

# I assumed that by a critical check of the decision, we see that
# the LLM actually resolved what it set out to resolve
def check_cleaning_decision(before_audit, after_audit, result):
    # Identify statistical outliers deliberately retained
    retained_outliers = {}

    for problem, strategy in result["actions"].items():
        if problem.endswith("_outliers") and strategy == "retain":
            retained_outliers[problem] = (result["modifications"][problem]["retained_count"])

    # Check whether the action consisted entirely of retaining outliers
    only_retained_outliers = (bool(retained_outliers) and 
                              len(retained_outliers) == len(result["actions"]) and 
                              result["previous_row_count"] == result["new_row_count"])
    # above code mostly generated from chatGPT to solve the issue that retaining outliers, which may be valid,
    # was always being marked as a problem. 
    problems_resolved = {}
    problems_remaining = {}
    problems_introduced = {}

    improved = []
    worsened = []

    for audit_function in before_audit:
        problems_before = before_audit[audit_function]["problems_found"]
        problems_after = after_audit[audit_function]["problems_found"]
        indices_before = before_audit[audit_function]["affected_indices"]
        indices_after = after_audit[audit_function]["affected_indices"]


        for p in problems_before:
            if p not in problems_after:
                problems_resolved[p] = problems_before[p]
            else:
                # did the individual problem improve
                before_count = len(indices_before[p])
                after_count = len(indices_after[p])
                # increase or decrease in outliers doesnt mean problems necessarily improved or worsened 
                if p.endswith("_outliers"):
                    if after_count > before_count:
                        status = "outlier_count_increased"
                    elif after_count < before_count:
                        status = "outlier_count_decreased"
                    else:
                        status = "outlier_count_unchanged"

                elif after_count < before_count:
                    status = "improved"
                    improved.append(p)

                elif after_count > before_count:
                    status = "worsened"
                    worsened.append(p)

                else:
                    status = "unchanged"

                problems_remaining[p] = {
                    "before_count": before_count,
                    "after_count": after_count,
                    "status": status
                }

        for p in problems_after:
            if p not in problems_before:
                problems_introduced[p] = problems_after[p]


    if problems_introduced and len(worsened) > 0:
        assessment = ("That LLM Decision was incredibly terrible, "
            "it introduced new problems while somehow making the problem it tried to solve worse!")
    elif len(worsened) > 0:
        assessment = "That LLM Decision was terrible, it worsened existing problems!"
    elif problems_introduced:
        assessment = "That LLM Decision was terrible, introduced new problems!"
    elif problems_resolved and len(improved) > 0:
        assessment = ("That LLM Decision was very good, it resolved problems and improved others!")
    elif problems_resolved:
        assessment = "That LLM Decision was good, it resolved existing problems!"
    elif len(improved) > 0:
        assessment = "That LLM Decision was decent, it improved existing problems!"
    elif only_retained_outliers:
        assessment = ("Statistical outliers were deliberately retained. "
            "No rows were removed. Retention may be appropriate "
            "because statistical outliers are not necessarily errors.")
    elif problems_remaining:
        assessment = "That LLM Decision was poor, did not improve or resolve any problems."
    else: # if all 3 are empty
        assessment = "No Cleaning was needed. Why did we clean? something must have gone wrong"

    return {
        "problems_resolved": problems_resolved,
        "problems_remaining": problems_remaining,
        "problems_introduced": problems_introduced,
        "assessment": assessment,
        "retained_outliers": retained_outliers
    }

def check_specialisation_decision(context, name, variable):

    # columns relevant to the visualisations we have 
    required_columns = {
        "plot_genre_hours": [
            "primary_genre", "watch_hours", "active_accounts"
        ],
        "plot_service_engagement": [
            "service", "territory", "watch_hours", "active_accounts"
        ],
        "plot_genre_territory": [
            "primary_genre", "territory", "watch_hours", "active_accounts"
        ],
        "plot_spotlight_effect": [
            "series_id", "territory", "week_start",
            "watch_hours", "spotlight_week"
        ]
    }

    variables = variable.split("_vs_") # LLM sometimes returns the x vs y instead of just a single variable 
    valid_columns = True

    for column in variables:
        if column not in context["data"].columns:
            valid_columns = False

    if not valid_columns:
        return {
            "variable": variable,
            "relevant": None,
            "affected_percentage": None,
            "poor_quality": None,
            "assessment": (
                "Unable to verify variable relevance because "
                "the LLM did not identify a valid column name."
            )
        }

    # 1) Are the variables relavant to the plot?
    relevant = True
    for column in variables:
        if column not in required_columns[name]:
            relevant = False

    # 2) How many rows have unresolved problems?
    current_audit = context["data_audit"]["current_audit"]
    affected_rows = set() # set prevents counting affected row more than once (chatGPT suggestion)

    for audit in current_audit.values():
        for problem, indices in audit["affected_indices"].items():

            # outliers are not necessarily errors
            if problem.endswith("_outliers"):
                continue

            for column in variables:
                if (
                    problem.startswith(f"{column}_")
                    or problem == f"inconsistent_{column}"
                    or problem == f"series_id_{column}_inconsistencies"
                ):
                    affected_rows.update(indices)

    affected_percentage = (
        len(affected_rows) / len(context["data"]) * 100
    )

    poor_quality = affected_percentage >= 10

    # 3) Assess the decision
    if relevant and not poor_quality:
        assessment = "That LLM Decision was good!"
    elif relevant and poor_quality:
        assessment = ("That LLM Decision was questionable, it selected "
            "a relevant variable with substantial data quality issues")
    elif not relevant and not poor_quality:
        assessment = ("That LLM Decision was bad, it used an irrelevant variable")
    else:
        assessment = ("That LLM Decision was terrible, it used an irrelevant "
            "variable with substantial data quality issues!")

    return {
        "variable": variable,
        "relevant": relevant,
        "affected_percentage": round(affected_percentage, 2),
        "poor_quality": poor_quality,
        "assessment": assessment
    }