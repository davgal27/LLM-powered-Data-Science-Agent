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

def get_all_tools():
    tools = []

    for tool_type in TOOL_SPECS:
        for name in TOOL_SPECS[tool_type]:
            spec = TOOL_SPECS[tool_type][name]
            tools.append(spec)

    return tools

# now, validate and if okay, execute 
# reference from https://stackoverflow.com/questions/52114920/generating-validation-code-from-json-schema
def validate_tool(tool_type, name, args):
    schema = TOOL_SPECS[tool_type][name]["function"]["parameters"]

    try:
        jsonschema.validate(instance = args, schema = schema)
        return True, None
    
    except jsonschema.ValidationError as error:
        return False, error.message


