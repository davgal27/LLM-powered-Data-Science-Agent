from tools.testing_functions import TESTING_FUNCTIONS, TESTING_SPECS
from tools.cleaning_functions import CLEANING_FUNCTIONS, CLEANING_SPECS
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


def get_tool_type(name):

    for tool_type in TOOLS:
        if name in TOOLS[tool_type]:
            return tool_type

    return None

def get_all_tools(allowed):
    tools = []

    for tool_type in TOOL_SPECS:
        if tool_type in allowed: # dont allow testing functions in production

            for name in TOOL_SPECS[tool_type]:
                spec = TOOL_SPECS[tool_type][name]
                tools.append(spec)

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

        except (ValueError, OSError) as error:
            return {"error": str(error)}, True
        
    else:
        return {"error": validate_tool(tool_type, name, args)[1]}, True # access the error.message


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