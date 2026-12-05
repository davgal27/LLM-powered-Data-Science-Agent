import json
from agent.communication import setup_client, setup_response

# Load configuration
with open("config.json", "r") as file:
    model_config = json.load(file)

OPTIONS = {
    "temperature": model_config["temperature"],
    "seed": model_config["seed"]
}

# test instruction to see that it skips the 3 and obeys specific instructions
TASK = "Say only what follows the exclamation mark: ! hello 12456"

messages = [
    {
        "role": "user",
        "content": TASK
    }
]

client = setup_client(model_config)

response = setup_response(model_config, client, messages, OPTIONS)

print(response.message.content)