import json
import time 
import os 
from pathlib import Path


def initialise_output(output_dir):
 # outputs/, and outputs/results for the specialization
    os.makedirs(output_dir, exist_ok=True)
    results_dir = os.path.join(output_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    # Initialise empty log files for the new run. Opening with w automatially clears it
    # ChatGPT caught this issue with the code as I had logs of previous runs
    file = open(os.path.join(output_dir, "llm_trace.jsonl"), "w")
    file.close()

    file = open(os.path.join(output_dir, "decision_log.jsonl"), "w")
    file.close()

    return output_dir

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