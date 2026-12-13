import json
import time 
import os 
import hashlib  # for the SHA-256
from datetime import datetime
import platform # for py version
from importlib.metadata import version, distributions # for lib versions
from pathlib import Path

# Logging function that all output generation will use 
# make ollama objects json serialisable, so when we json dump it is compatible
def make_compatible(obj):
    if hasattr(obj, "model_dump"):
        # convert to a dict. False to see which fields are present 
        return obj.model_dump(exclude_none = False) 
    else:
        return str(obj) 
    
'''
adapted from step 6 of the notebook, however some parts I had 
trouble with like the jsonl case I used chatGPT for understanding 
some ways I could go about it. 

chatGPT was also used for suggestion of certain parameters within the
writing functions (eg index=False for the csv)
'''
def log(output_file, to_write, event_kind = None):
    file_ext = Path(output_file).suffix

    match file_ext:
        # for jsonl, append a new line of info
        case ".jsonl":
            dict = {
                "kind": event_kind,
                "time": time.time(),
                **to_write # all other fields
            }
            # if json fails to serialize, fallback is to make it compatible 
            with Path(output_file).open("a", encoding = "utf-8") as file:
                # dump's' because we dump a 's'tring
                file.write(json.dumps(dict, default = make_compatible, 
                                      ensure_ascii = False) + "\n")
        
        # for json, the files are new everytime, so overwrite
        case ".json": 
            with Path(output_file).open("w", encoding = "utf-8") as file:
                json.dump(to_write, file, default = make_compatible,
                           ensure_ascii = False)
                
        # same for csv and md; files are new 
        case ".csv":
            to_write.to_csv(output_file, index=False)

        case ".md":
            with Path(output_file).open("w", encoding = "utf-8") as file:
                file.write(to_write)

        case _:
            raise ValueError(f"Unspoorted file extension: {file_ext}")
# =========== cleaned_data.csv ===============================
def gen_cleaned_data(context):
    log(os.path.join(context["output_dir"], "cleaned_data.csv"), 
        context["data"]) # this will be modified by the cleaning functions
    
# =========== data_audit.json ==================================
def gen_data_audit(context):
    audit = {
        "before_row_count": context["original_row_count"],
        "after_row_count": len(context["data"]), # modified by cleaning,
        **context["data_audit"]
    }

    log(os.path.join(context["output_dir"], "data_audit.json"), audit)

# ========== decision_log.josnl ===============================
def gen_decision_log(output_dir, step, history, proposed_action, executed_action, result,
                     reasoning, is_error, check_of_decision):
    decision = {
        "step": step,
        "observation": history,
        "proposed_action": proposed_action,
        "executed_action": executed_action,
        "observed_outcome": result,
        "reasoning": reasoning, # LLM will be instructed to give reasoning before choosing any tool 
        "is_error": is_error,
        "check_of_decision": check_of_decision # evaluation of decision
    }

    log(os.path.join(output_dir, "decision_log.jsonl"), decision, "decision")
    
# ============= summary.md ===================================
def gen_summary(context, final_answer): # LLM will be instructed to give a summary as the final answer. 
    log(os.path.join(context["output_dir"], "summary.md"), final_answer)

# =============== results/ =====================================
def initialise_output(output_dir):
 # outputs/, and outputs/results for the specialization
    os.makedirs(output_dir, exist_ok=True)
    results_dir = os.path.join(output_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Initialise empty log files for the a second run. Opening with w automatially clears it
    # ChatGPT caught this issue with the code as I had logs of previous runs
    file = open(os.path.join(output_dir, "llm_trace.jsonl"), "w")
    file.close()

    file = open(os.path.join(output_dir, "decision_log.jsonl"), "w")
    file.close()

    # also clear results similarly
    for file in Path(results_dir).iterdir():
        if file.is_file():
            file.unlink()

    return output_dir

# =========== llm _trace.jsonl =======================================================
def gen_llm_trace(output_dir, event_kind, step, model_id=None, messages=None, response=None, 
                    proposed_action=None, tool_error=None, error=None):
    trace = {
        "step": step,
        "llm_model_id": model_id, #rather than config["model"] so that we get runtime model. 
        "messages": messages, # request/prompt contents 
        "response": response,
        "parsed_proposed_action": proposed_action,
        "rejected_or_failed_tool_requests": tool_error,
        "error": error # model errors instead of tool errors
    }

    log(os.path.join(output_dir, "llm_trace.jsonl"), trace, event_kind) # event kind can be tool call or model call 

# ========== run_info.json  =======================================================
def get_input_hash(input_path):
    with open(input_path, "rb") as file: # rb-> read binary
        return(hashlib.sha256(file.read()).hexdigest()) # hash as a 64-char hexadecimal string

def gen_run_info(input_path, config, options, output_dir, max_steps):
    run_info = {
        "input-SHA-256": get_input_hash(input_path),
        "run_date": str(datetime.now()),
        "python_version": platform.python_version(),

        # I tried finding a way to go about having these updated automatically when a new import is used,
        # however did not find much about it. A library version might be subsequently left out due to this.
        # ChatGPT suggested an alternative using importlib.metadata.distributions, however this would 
        # write all packages in the conda environment, including those unused.  
        "library_versions": {
            # all libraries used which are not included in Standard library of python
            "ollama": version("ollama"),
            "httpx": version("httpx"),
            "pandas": version("pandas"),
            "jsonschema": version("jsonschema"),
            "numpy": version("numpy"),
            "matplotlib": version("matplotlib"),
            "seaborn": version("seaborn"),
            "scipy": version("scipy"),
            "scikit-learn": version("scikit-learn")
        },

        "specialization": "visualisation",
        "random_seed": options["seed"],
        "llm_provider": config["provider"],
        "llm_model_id": config["model"],
        "llm_parameters": options,
        "call_budget": max_steps,
        "request_timeout": config["req_timeout"],
        "wallclock_timeout": config["wallclock_timeout"]
    }
    
    log(os.path.join(output_dir, "run_info.json"), run_info)

# =============== specialisation_results.json =================
def gen_specialisation_results(context):
    log(os.path.join(context["output_dir"],"results","specialisation_results.json"),
        context["specialisation"])