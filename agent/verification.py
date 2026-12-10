# verification file serves the following purposes: 
# 1) numerically verify what the llm puts out with python
# 2) to critically check the decisions the llm makes every stpe
    # The cleaning decisions
    # the specialisation decisions


# ALSO ADD NUMERICAL VERIFICATION HERE 

# I assumed that by a critical check of the decision, we see that
# the LLM actually resolved what it set out to resolve
def check_cleaning_decision(before_audit, after_audit, result):
    problems_resolved = {}
    problems_remaining = {}
    problems_introduced = {} # idea for this one from chatGPT

    for audit_function in before_audit:
        problems_before = before_audit[audit_function]["problems_found"]
        problems_after = after_audit[audit_function]["problems_found"]

        for p in problems_before:
            if p not in problems_after:
                problems_resolved[p] = problems_before[p]
            else:
                problems_remaining[p] = problems_after[p]

        for p in problems_after:
            if p not in problems_before:
                problems_introduced[p] = problems_after[p]

    