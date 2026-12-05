import ollama
import json

# Load configuration
with open("config.json", "r") as file:
    model_config = json.load(file)

HOST_URL = "http://localhost:11434"
MODEL = "qwen3:4b-instruct-2507-q4_K_M"

OPTIONS = {
    "temperature": model_config["temperature"],
    "seed": model_config["model"]
}

# test instruction to see that it skips the 3 and obeys specific instructions
TASK = "say only what I am typing after the exclamation: Hi I am Ollama. ! hello 12456"

messages = [
  {
    'role': 'user',
    'content': TASK
  }
]

# Setup client 
client = ollama.Client(
    host = HOST_URL,
    trust_env = False
)

response = client.chat(
  model = MODEL,
  messages = messages,
  options = OPTIONS,
  stream = False 
)

print(response.message.content)