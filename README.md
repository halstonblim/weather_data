[![CI Status](https://github.com/halstonblim/weather_data/actions/workflows/weather-sync.yml/badge.svg)](https://github.com/halstonblim/weather_data/actions/workflows/weather-sync.yml)
[![Hugging Face Space](https://img.shields.io/badge/Hugging%20Face–Space-orange?logo=huggingface&style=flat-square)](https://huggingface.co/datasets/hblim/weather_data)

# weather_data

This repo schedules a GitHub Actions job that scrapes each station listed in
`weather_urls.txt`, formats the rows to match your current tab-delimited sample
files, appends a trailing `Location` column, and uploads the merged dataset to
the Hugging Face dataset repo `hblim/weather_data`.

## What the pipeline does

- Runs every day at local noon in `America/Chicago`
- Also supports manual runs from GitHub Actions via `workflow_dispatch`
- Re-fetches the trailing 8 days each run for safety
- Validates that every rendered row has the same tab-delimited field count as
  the header
- Deduplicates observations before upload using hidden
  `.state/<STATION>.keys.txt` files in the dataset repo
- Writes a structured `weather_data.tsv` file that the Hugging Face dataset
  viewer can recognize as tabular data

## Local test run

1. Put your Hugging Face token in `.env` as `HF_API_KEY=...`
2. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Run a preview:

   ```bash
   python scripts/sync_weather_dataset.py --dry-run
   ```

4. Inspect the generated preview under `build/dataset_preview`

## GitHub setup for `HF_API_KEY`

1. Open your GitHub repo.
2. Go to `Settings`.
3. In the left sidebar, open `Secrets and variables` -> `Actions`.
4. Click `New repository secret`.
5. Set `Name` to `HF_API_KEY`.
6. Paste the same Hugging Face token value you use locally.
7. Save.

## Turning the workflow on

1. Push this repo to GitHub.
2. Open the `Actions` tab.
3. Select `Weather Dataset Sync`.
4. Click `Run workflow` once to seed the dataset immediately.
5. After that, the scheduled noon run will keep it updated daily.
