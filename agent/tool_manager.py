from tools.testing_functions import TESTING_FUNCTIONS, TESTING_SPECS
from tools.cleaning_functions import CLEANING_FUNCTIONS, CLEANING_SPECS, compact_audit
from tools.specialisation_functions import SPECIALISATION_FUNCTIONS, SPECS_SPECS
import jsonschema
# Main registry
TOOLS = {
    "testing": TESTING_FUNCTIONS,
    "cleaning": CLEANING_FUNCTIONS,
    "specialisation": SPECIALISATION_FUNCTIONS
}

# SPECS registry 
TOOL_SPECS = {
    "testing": TESTING_SPECS,
    "cleaning": CLEANING_SPECS,
    "specialisation": SPECS_SPECS
}

def tool_call_is_text(answer):
    # both ideas of the subsequent checks come from the notebook regex line. 
    # check 1: is tool_call written explicitly
    if "<tool_call>" in answer: 
        return True
    # check 2: is there a "name:" followed by name of the function written?
    for tool_type in TOOLS:
        for name in TOOLS[tool_type]:
            if f'"name": "{name}"' in answer:
                return True

    return False # checks pass; it looks like a tool call because it is one 

def get_tool_type(name):

    for tool_type in TOOLS:
        if name in TOOLS[tool_type]:
            return tool_type

    return None

def get_allowed_tools(allowed, context, previous_error):
    tools = []

    for tool_type in TOOL_SPECS:
        if tool_type in allowed:
            for name in TOOL_SPECS[tool_type]:
                spec = TOOL_SPECS[tool_type][name]
                tools.append(spec)

    if "cleaning" in allowed:
        # Only expose tools that address detected problems
        current_audit = compact_audit(
            context["data_audit"]["current_audit"]
        )

        tools = [
            tool for tool in tools
            if tool["function"]["name"].replace("clean_", "audit_", 1)
            in current_audit
        ]

        # Temporarily exclude a failed tool if alternatives exist
        if isinstance(previous_error, dict) and len(tools) > 1:
            tools = [
                tool for tool in tools
                if tool["function"]["name"] != previous_error["tool"]
            ]

    elif "specialisation" in allowed:
        completed_plots = []

        for entry in context["specialisation"]["specialisation_history"]:
            completed_plots.append(entry["action"]["name"])

        # Prevent repeated visualisations
        tools = [
            tool for tool in tools
            if tool["function"]["name"] not in completed_plots
        ]

    return tools

# now, validate and if okay, execute 
# reference and idea of using jsonschema from below link
# https://stackoverflow.com/questions/52114920/generating-validation-code-from-json-schema
def validate_tool(tool_type, name, args):
    schema = TOOL_SPECS[tool_type][name]["function"]["parameters"]

    try:
        jsonschema.validate(instance = args, schema = schema)
        return True, None
    
    except jsonschema.ValidationError as error:
        return False, error.message

# reference from the provided notebook (thankyou)
def dispatch_tool(tool_type, name, args, allowed, context):

    if tool_type not in TOOLS:
        return{"error": f"unknown category of tool: {tool_type}"}, True
    
    if name not in TOOLS[tool_type]:
        return {"error": f"unknown name of tool: {name}"}, True

    if tool_type not in allowed:
        return{"error": f"{tool_type} functions not allowed. adjust allowed tool list in config!"}, True
    
    if validate_tool(tool_type, name, args)[0] == True:
        # its valid so dispatch it, now test for errors
        try:
            # testing functions dont need context
            if tool_type == "testing":
                return TOOLS[tool_type][name](**args), False
            else:
                return TOOLS[tool_type][name](context, **args), False
        # we separate timeout because it is a subclass of OS error,
        # the dispatcher could accidentaly catch the wall-clock timeout,
        # stopping only the current tool instead of the entire agent (like it should be doing).
        # ChatGPT noticed this issue, and I would not have realised this issue otherwise. 
        except TimeoutError:
            raise

        except (ValueError, OSError, KeyError, TypeError) as error:
            return {"error": str(error)}, True
        
    else:
        return {"error": validate_tool(tool_type, name, args)[1]}, True # access the error.message
