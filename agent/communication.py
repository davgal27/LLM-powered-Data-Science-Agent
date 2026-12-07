import ollama

# Setup client 
def setup_client(config):
    return ollama.Client(
        host = config["host"],
        trust_env = False,
        req_timeout = config["req_timeout"]
    )   

# setup response 
def setup_response(config, client, messages, options, tools):
    return client.chat(
        model = config["model"],
        messages = messages,
        options = options,
        stream = False,
        tools = tools 
    )