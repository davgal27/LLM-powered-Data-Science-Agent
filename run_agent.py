import json
from agent.communication import setup_client, setup_response
from agent.tool_manager import get_all_tools

# Load configuration
with open("config.json", "r") as file:
    model_config = json.load(file)

OPTIONS = {
    "temperature": model_config["temperature"],
    "seed": model_config["seed"]
}
# test instruction 
TASK = "Use the available tools to randomly select a game"

messages = [
    {
        "role": "user",
        "content": TASK
    }
]


tools = get_all_tools()
client = setup_client(model_config)
response = setup_response(model_config, client, messages, OPTIONS, tools)

print(response.message.content)
print(response.message.tool_calls)