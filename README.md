# CPS3235 – Streaming Wars Agent

*Specialisation: Visualisation and Exploratory Analysis.* 

## Setup
Note: Requires Ubuntu 24.04 LTS and the CPS3235 conda environment from the VLE (It is also in this zip)

1. Extract the agent ZIP(which you have done if you're reading this) and open a terminal in the directory containing `run_agent.py`.

2. If not created already, create the conda environment: 
    ```bash
    conda env create -f cps3235.yml
    ```

3. Activate the course environment and install the additional Python dependency required:

   ```bash
   conda activate cps3235
   python -m pip install ollama==0.6.5
   ```

4. If the Ollama application is not installed, install it:

   ```bash
   curl -fsSL https://ollama.com/install.sh | sh
   ```

5. If the Ollama server is not running, start it in a separate terminal:

   ```bash
   ollama serve
   ```

6. Download the reference model if not already available:

   ```bash
   ollama pull qwen3:4b-instruct-2507-q4_K_M
   ```
## Execution
Download the dataset and `schema.json` from VLE. Replace the input and schema paths below with their actual locations:

   ```bash
   python run_agent.py --input /path/to/data.csv --schema /path/to/schema.json --output outputs
   ```
You can specify any directory name or path after --output. The agent will automatically create the directory if it does not exist and save all generated outputs there. The name outputs is simply an example.

### Practical notes: 
1) The agent typically takes the longest to produce the first message and final message (the summary)
    - For the first message, it takes anywhere from 45 to 90 seconds 
    - For the summary, the longest i've had it take was 250 seconds (3 min, 40 seconds)
    - In total, the full agent run takes around 8-12 minutes

2) Use a separate output directory for each run by writing a different folder name after --output if previous results need to be preserved!

## Configuration

Settings are configurable in `config.json`.

| Setting | Default |
|---|---|
| Provider | Ollama |
| Host | `http://localhost:11434` |
| Model | `qwen3:4b-instruct-2507-q4_K_M` |
| Temperature | 0.0 |
| Seed | 67 |
| Context size | 4096 |
| Request timeout | 350 seconds |
| Wall-clock timeout | 1200 seconds |

Maximum LLM requests per execution: 12 (This is built into the code and not editable in config.json)

## Outputs

The agent generates the following outputs:

- `cleaned_data.csv` — Cleaned dataset
- `data_audit.json` — Initial and final audits, cleaning
  history and remaining data quality limitations
- `decision_log.jsonl` — Proposed and executed actions,
  reasoning, tool outcomes and decision assessments
- `summary.md` — Findings, cleaning summary and numerical
  verification outcome
- `results/` — Generated visualisations and
  `specialisation_results.json`, containing EDA statistics
  and visualisation results
- `llm_trace.jsonl` — Runtime LLM prompts, responses,
  parsed actions and errors
- `run_info.json` — Input SHA-256 hash, runtime environment,
  model configuration and execution settings

## Dependencies
- Ubuntu 24.04 LTS (target operating system)
- Python 3.13
- CPS3235 Conda environment (`cps3235.yml`)
- Ollama Python client (`ollama==0.6.5`)
- Ollama application/server


