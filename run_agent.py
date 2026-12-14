import json
import signal
import os
import ollama
import httpx
from pathlib import Path
import pandas as pd
from threading import Timer
from agent.interface import parse_cli_args, is_missing, check_schema, print_llm_performance
from agent.communication import setup_client, SYSTEM
from agent.core_loop import run_agent, MAX_STEPS
from agent.output_manager import initialise_output,gen_run_info, gen_cleaned_data, gen_data_audit, gen_summary, gen_llm_trace, gen_specialisation_results

# Wall-clock timeout adapted from:
# https://alexandra-zaharia.github.io/posts/function-timeout-in-python-signal/
def handle_timeout(sig, frame):
    raise TimeoutError("Wall Clock timeout exceeded!")

def main():
    cli_args = parse_cli_args()
    # Load configuration
    with open("config.json", "r") as file:
        model_config = json.load(file)

    options = {
        "temperature": model_config["temperature"],
        "seed": model_config["seed"],
        "num_ctx": model_config["context_size"]
    }

    # initialise the files from the cli args 
    input_path = cli_args.input
    schema_path = cli_args.schema

    # now we setup 
    try: 
        # check you have everything needed to start
        if is_missing(input_path):
            raise FileNotFoundError(f"Dataset missing: {input_path}")
        elif is_missing(schema_path):
            raise FileNotFoundError(f"Schema missing: {schema_path}")    

        # Load dataset 
        data = pd.read_csv(input_path)
        original_row_count = len(data)
        
        # load schema and check it 
        with open(schema_path, "r") as file:
            schema = json.load(file)
        check_schema(schema, data)

        # initialize output dir
        output_dir = initialise_output(cli_args.output) 

        # initialize run info
        gen_run_info(input_path, model_config, options, output_dir, MAX_STEPS)

        # initialize context
        context = {
            "data": data,
            "schema": schema,
            "output_dir": output_dir,
            "original_row_count": original_row_count,
            "data_audit": {
                "clean_slate_audit": {}, # audit of the original dataset
                "current_audit": {}, # most recent audt
                "cleaning_history": [], 
            },
            "specialisation": {
                "eda_statistics" :{},
                "specialisation_history" : []
            },
            "llm_replies": [] # for printing the summaries 
        }

        # wallclock setting
        max_timeout = model_config["wallclock_timeout"]
        signal.signal(signal.SIGALRM, handle_timeout)

    except Exception as error:
        print(f"setup failed: {error}")
        return
    # if successful setup print the following: 
    print("\n========= SETUP ========")
    print(f"Model: {model_config['model']}")
    print(f"Input: {input_path}")
    print(f"Schema: {schema_path}")
    print(f"Output: {output_dir}")
    print("Setup completed successfully.")
    print("")
    Timer(5, print, args=("Cogitating ...",)).start()
    Timer(10, print, args=("Discombobulating ...",)).start()
    Timer(15, print, args=("Taking my sweet time to generate a simple response...",)).start()
    # setup done,  now execute agent
    try:
        signal.alarm(max_timeout)
        client = setup_client(model_config)
        final_answer = run_agent(SYSTEM, model_config, client, options, output_dir, context)
        signal.alarm(0) # cancel the countdown alarm

    # raised from coreloop
    except (ConnectionError, ollama.ResponseError)  as err:
        signal.alarm(0)
        final_answer = (f"Could not get a reply from Ollama. Is the server "
            f"running, and has the model been pulled? ({err})")

    # the req_timeout raised from coreloop
    except httpx.TimeoutException as err:
        signal.alarm(0)

        final_answer = f"Stopped: LLM request timed out. ({err})"

    # wall clock error 
    except TimeoutError as err:
        signal.alarm(0)
        gen_llm_trace(output_dir, "wallclock_timeout", step = None, 
                      model_id = model_config["model"], error = str(err))
        
        final_answer = str(err)

    except Exception as err: # idea from chatGPT to handle unexpected exceptions
        signal.alarm(0)
        final_answer = f"Stopped: unexpected error. ({err})"
        gen_llm_trace(output_dir,"unexpected_error",step=None, model_id=model_config["model"], error=str(err))
    # Final message
    print("\n========== FINAL RESPONSE: ==============")
    print(final_answer)

    # generate outputs 
    gen_cleaned_data(context)
    gen_data_audit(context)
    gen_specialisation_results(context)
    gen_summary(context, final_answer)

    print("\n========== OUTPUTS ==========")
    print(f"Output files saved to: {output_dir}/")
    print_llm_performance(context["llm_replies"])

if __name__ == "__main__":
    main()