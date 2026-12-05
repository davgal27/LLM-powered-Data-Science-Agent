from tools.testing_functions import TESTING_FUNCTIONS, TESTING_SPECS
from tools.cleaning_functions import CLEANING_FUNCTIONS, CLEANING_SPECS
from tools.specialisation_functions import SPECIALISATION_FUNCTIONS, SPECS_SPECS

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
