import ollama


HOST_URL = "http://localhost:11434"
MODEL = "qwen3:4b-instruct-2507-q4_K_M"
TASK = "say only what I am typing after the exclamation: Hi I am Ollama. ! hello 12456"

messages = [
  {
    'role': 'user',
    'content': TASK
  }
]

client = ollama.Client(
    host = HOST_URL,
    trust_env = False
)

response = client.chat(
  model = MODEL,
  messages = messages,
  stream = False 
)

print(response.message.content)