import argparse
from pathlib import Path
# create the CLI interface 
# (https://www.geeksforgeeks.org/python/command-line-arguments-in-python/ used for reference and ideas)
def parse_cli_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required = True)
    parser.add_argument("--schema", required = True)
    parser.add_argument("--output", required = True)
    
    return parser.parse_args()

# check for all input files (adapted from step 1 of the provided notebook)
def is_missing(input_file):
    if not Path(input_file).is_file():
        return True
    else:
        return False

def check_schema(schema, data):
    # check if the schema is unsupported (not a dict)
    if not isinstance(schema, dict):
        raise ValueError("Unsupported schema format")
    
    # check for missing mandatory fields
    mandatory_fields = [
        "dataset",
        "all_performance_and_platform_data_are_synthetic",
        "unit_of_observation",
        "primary_key",
        "territory_codes",
        "fictional_services",
        "data_date_note",
        "model_task",
        "column_roles",
        "columns",
        "known_synthetic_data_caveat"
    ]
    for field in mandatory_fields:
        if field not in schema:
            raise ValueError(f"Missing mandatory schema field:{field}")
        
    # check if the schema is incompatible with the csv
    for column in schema["columns"]:
        if column["name"] not in data.columns:# dont reject different value, categories, or column ordering, so use not in. 
            raise ValueError(f"The dataset is missing a column specified in the schema!: {column['name']}")
        
# for debugging purposes (gen almost entirely by chatGPT)
def print_llm_performance(replies, step=None):

    total_duration = 0
    load_duration = 0
    prompt_duration = 0
    generation_duration = 0
    input_tokens = 0
    output_tokens = 0

    for reply in replies:
        total_duration += reply.total_duration or 0
        load_duration += reply.load_duration or 0
        prompt_duration += reply.prompt_eval_duration or 0
        generation_duration += reply.eval_duration or 0
        input_tokens += reply.prompt_eval_count or 0
        output_tokens += reply.eval_count or 0

    if step is None:
        print("\n===== LLM PERFORMANCE SUMMARY (TOTAL RUN) =====")
        print(f"Completed LLM requests: {len(replies)}")
    else:
        print(f"\n===== LLM PERFORMANCE SUMMARY (STEP {step}) =====")

    print(f"Total: {total_duration / 1e9:.2f} s")
    print(f"Loading: {load_duration / 1e9:.2f} s")
    print(f"Prompt processing: {prompt_duration / 1e9:.2f} s")
    print(f"Generation: {generation_duration / 1e9:.2f} s")
    print(f"Input tokens: {input_tokens}")
    print(f"Output tokens: {output_tokens}")
    print("===============================================")