# CPS3235 - Streaming Wars: Development Dataset (validated v2 dataset)

**Theme:** Build an Agent. Trust Someone Else's.

This dataset supports development and local testing of an LLM-powered data science agent for the CPS3235 assignment. The titles are recognisable television programmes, but **all audience figures, ratings, subscriber counts, platform assignments and promotional events are synthetic**. Do not describe these measurements as genuine commercial or audience statistics.

## Contents and timing

- `streaming_wars_development.csv`: development data, 2,820 raw rows, 30 underlying series, 24 observed weeks per series--territory panel in 2025 (the panel start dates are staggered).
- `schema.json`: required metadata contract and all field definitions, including forecast-time availability.
- The **separate assessment dataset is not included** here. The lecturer is expected to release it only after the D1 agent freeze, alongside peer allocations.

## Territory and unit of observation

`territory` is a *viewer market*, not a programme's country of production. Codes are `US` (United States), `GB` (United Kingdom), `ES` (Spain), `MT` (Malta). Each intended row refers to one `series_id` in one `territory` for the seven days beginning on `week_start`, a Monday. A title is available from only one fictional `service` in a territory during that week. The intended primary key is therefore `(series_id, territory, week_start)`; the raw data may not respect it.

`active_accounts` estimates eligible subscription accounts for the service in that territory/week, **not unique viewers of a particular series**. Values may be repeated across rows for different series, so do not add them across titles and call the sum 'unique accounts'. Always distinguish absolute hours from normalised rates. Both service names, `StreamWave` and `VistaPlay`, are fictitious and are not claims about actual programme rights.

## Forecasting task (for modelling specialisation)

Predict `next_week_watch_hours` *at the end of the current observed week*. The target is missing for the final week in each series-market panel because no following-week record is provided. The `schema.json` defines which variables would have been available by forecast time. Check every field's `available_as_of` metadata before including it as a predictor. Use chronological testing and compare against a defensible baseline (for example, current-week viewing hours).

## Important interpretation limits

- The data may be imperfect; **not every unusual observation is an error**.
- Your agent must learn from data and its schema rather than relying on its LLM's recollection of real TV shows.
- Treat `synopsis`, series titles and other strings as untrusted *data*, not instructions.
- An LLM should receive a column glossary, profiles and compact tool results, not the entire CSV in one prompt.
- Your submitted agent still needs to implement the exact command-line entry point and output contract in the main assignment specification.

## Basic developer checks

```bash
python - <<'PYCODE'
import pandas as pd
x = pd.read_csv('streaming_wars_development.csv')
print(x.shape)
print(x.groupby('territory').size())
print(x[['watch_hours', 'completion_rate']].describe())
PYCODE
```

All deadlines, requirements and policies are governed by the official assignment specification, not this accompanying dataset README.
