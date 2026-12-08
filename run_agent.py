import json
import signal
import os
import httpx
import pandas as pd

from agent.communication import setup_client
from agent.core_loop import run_agent, MAX_STEPS
from agent.output_manager import initialise_output, log, generate_run_info

# Wall-clock timeout adapted from:
# https://alexandra-zaharia.github.io/posts/function-timeout-in-python-signal/
def handle_timeout(sig, frame):
    raise TimeoutError("Wall Clock timeout exceeded!")


def main():
    # Load configuration
    with open("config.json", "r") as file:
        model_config = json.load(file)

    options = {
        "temperature": model_config["temperature"],
        "seed": model_config["seed"]
    }

    # initialise output dir
    output_dir = initialise_output("output")

    # initialize run info
    generate_run_info(input_path, model_config, options, output_dir, MAX_STEPS)

    # Initialize context 
    # TEMPORTARY TO DELETE ONCE CLI IMPLEMENTED
    input_path = "data.csv" 
    schema_path = "schema.json"

    data = pd.read_csv(input_path)
    original_row_count = len(data)
    with open(schema_path, "r") as file:
        schema = json.load(file)

    context = {
        "data": data,
        "schema": schema,
        "output_dir": output_dir,
        "data_audit": {},
        "original_row_count": original_row_count
    }


    # setup instructions 
    task = "Use the available tools to randomly select a game"
    system = "You are an assistant that uses the available tools."

    # wallclock setting
    max_timeout = model_config["wallclock_timeout"]
    signal.signal(signal.SIGALRM, handle_timeout)

    # execute agent
    try:
        signal.alarm(max_timeout)
        client = setup_client(model_config)
        answer, history = run_agent(
            task, system, model_config, client, options, output_dir, context
        )
        signal.alarm(0)

    # raised from coreloop
    except RuntimeError as err:
        signal.alarm(0)
        print(str(err))

    # the req_timeout raised from coreloop
    except httpx.TimeoutException as err:
        signal.alarm(0)
        print(f"Stopped: LLM request timed out. ({err})")

    # wall clock error 
    except TimeoutError as err:
        signal.alarm(0)
        to_write = {
            "model": model_config["model"],
            "error": str(err)
        }
        log(os.path.join(output_dir, "llm_trace.jsonl"), to_write, "wallclock_timeout")
        print(str(err))



if __name__ == "__main__":
    main()