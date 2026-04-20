from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable
from urllib.parse import parse_qs, urlparse

import requests
from dotenv import load_dotenv
from huggingface_hub import HfApi, snapshot_download

WEATHER_GOV_URL = "https://www.weather.gov/wrh/timeseries"
SYNOPTIC_URL = "https://api.synopticdata.com/v2/stations/timeseries"
SYNOPTIC_TOKEN = "7c76618b66c74aee913bdbae4b448bdd"
DATASET_REPO_ID = "hblim/weather_data"
LOOKBACK_DAYS = 8
OUTPUT_DIRNAME = "dataset_preview"
STATE_DIRNAME = ".state"
DATA_FILE_NAME = "weather_data.tsv"
OUTPUT_COLUMNS = [
    "Date/Time (L)",
    "Temp. (\N{DEGREE SIGN}F)",
    "Dew Point (\N{DEGREE SIGN}F)",
    "Relative Humidity (%)",
    "Heat Index (\N{DEGREE SIGN}F)",
    "Wind Chill (\N{DEGREE SIGN}F)",
    "Wind Direction",
    "Wind Speed (mph)",
    "Visibility (miles)",
    "Weather",
    "Clouds (x100 ft)",
    "Sea Level Pressure (mb)",
    "Station Pressure (in Hg)",
    "Altimeter Setting (in Hg)",
    "1 Hour Precip (in)",
    "3 Hour Precip (in)",
    "6 Hour Precip (in)",
    "24 Hour Precip (in)",
    "6 Hr Max (\N{DEGREE SIGN}F)",
    "6 Hr Min (\N{DEGREE SIGN}F)",
    "24 Hr Max (\N{DEGREE SIGN}F)",
    "24 Hr Min (\N{DEGREE SIGN}F)",
    "Location",
]
DATASET_CARD = """---
pretty_name: Weather Data
license: mit
task_categories:
- time-series-forecasting
- tabular-classification
language:
- en
tags:
- weather
- tabular
- tsv
- time-series
---

# Weather Data

Daily weather observations scraped from the public `weather.gov` station
timeseries pages listed in `weather_urls.txt`.

- The main file is `weather_data.tsv`
- Fields are tab-delimited with a real header row
- `Location` stores the weather station identifier, such as `KMDW`
- Hidden `.state/*.keys.txt` files are used only for deduplication
"""


@dataclass(frozen=True)
class RenderedObservation:
    dedupe_key: str
    sort_key: str
    row: dict[str, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Scrape weather.gov station pages, validate the tabular output, "
            "and merge it into a Hugging Face dataset."
        )
    )
    parser.add_argument(
        "--urls-file",
        default="weather_urls.txt",
        help="Path to the weather.gov URL list.",
    )
    parser.add_argument(
        "--repo-id",
        default=DATASET_REPO_ID,
        help="Hugging Face dataset repo id.",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=LOOKBACK_DAYS,
        help="How many trailing days to refetch on each run.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write a local preview instead of uploading to Hugging Face.",
    )
    return parser.parse_args()


def extract_site_code(url: str) -> str:
    parsed = urlparse(url.strip())
    site = parse_qs(parsed.query).get("site", [""])[0].strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{2,10}", site):
        raise ValueError(f"Could not find a valid station code in URL: {url}")
    return site


def read_station_urls(urls_file: Path) -> list[tuple[str, str]]:
    urls: list[tuple[str, str]] = []
    for raw_line in urls_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        urls.append((extract_site_code(line), line))
    if not urls:
        raise ValueError(f"No station URLs found in {urls_file}")
    return urls


def load_hf_token() -> str:
    load_dotenv()
    token = os.getenv("HF_API_KEY", "").strip()
    if not token:
        raise RuntimeError(
            "HF_API_KEY is missing. Set it in your environment or in a .env "
            "file for local runs."
        )
    return token


def build_synoptic_headers(source_url: str) -> dict[str, str]:
    site = extract_site_code(source_url)
    return {
        "User-Agent": "weather-data-sync/2.0",
        "Referer": f"{WEATHER_GOV_URL}?site={site}",
        "Origin": "https://www.weather.gov",
        "Accept": "application/json",
    }


def fetch_station_payload(source_url: str, lookback_days: int) -> dict:
    minutes = lookback_days * 24 * 60
    site = extract_site_code(source_url)
    response = requests.get(
        SYNOPTIC_URL,
        params={
            "stid": site,
            "showemptystations": 1,
            "units": "temp|F,speed|mph,english",
            "recent": minutes,
            "complete": 1,
            "token": SYNOPTIC_TOKEN,
            "obtimezone": "local",
        },
        headers=build_synoptic_headers(source_url),
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    summary = payload.get("SUMMARY", {})
    if summary.get("RESPONSE_MESSAGE") != "OK":
        raise RuntimeError(
            f"Synoptic request for {site} failed: "
            f"{summary.get('RESPONSE_MESSAGE', 'unknown error')}"
        )
    stations = payload.get("STATION", [])
    if not stations:
        raise RuntimeError(f"No station payload returned for {site}")
    return stations[0]


def get_value(obs: dict, idx: int, *keys: str):
    for key in keys:
        values = obs.get(key)
        if values is None or idx >= len(values):
            continue
        value = values[idx]
        if value is not None:
            return value
    return None


def format_timestamp(raw_timestamp: str) -> str:
    dt = datetime.strptime(raw_timestamp, "%Y-%m-%dT%H:%M:%S%z")
    hour = dt.strftime("%I").lstrip("0") or "0"
    am_pm = dt.strftime("%p").lower()
    return f"{dt.strftime('%b')} {dt.day}, {hour}:{dt:%M} {am_pm}"


def format_int(value) -> str:
    if value is None:
        return ""
    return str(round(float(value)))


def format_decimal(value, digits: int = 2) -> str:
    if value is None:
        return ""
    return f"{float(value):.{digits}f}"


def format_direction(value) -> str:
    if value is None:
        return ""
    return str(value).strip()


def degrees_to_cardinal(value) -> str:
    if value is None:
        return ""
    directions = [
        "N",
        "NNE",
        "NE",
        "ENE",
        "E",
        "ESE",
        "SE",
        "SSE",
        "S",
        "SSW",
        "SW",
        "WSW",
        "W",
        "WNW",
        "NW",
        "NNW",
    ]
    degrees = float(value) % 360
    index = round(degrees / 22.5) % len(directions)
    return directions[index]


def format_wind_speed(obs: dict, idx: int) -> str:
    return format_int(get_value(obs, idx, "wind_speed_set_1"))


def format_weather(obs: dict, idx: int) -> str:
    value = get_value(obs, idx, "weather_condition_set_1d")
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def format_sky_condition(obs: dict, idx: int) -> str:
    layers: list[str] = []
    coverage_map = {
        "1": "CLR",
        "2": "SCT",
        "3": "BKN",
        "4": "OVC",
        "5": "VV",
        "6": "FEW",
    }

    for layer_num in (1, 2, 3):
        code = get_value(obs, idx, f"cloud_layer_{layer_num}_code_set_1")
        if code is None:
            continue
        code_text = str(code)
        coverage = coverage_map.get(code_text[-1], "")
        if not coverage:
            continue
        deck_text = code_text[:-1]
        try:
            deck = f"{int(deck_text):03d}" if deck_text else ""
        except ValueError:
            deck = ""
        layers.append(f"{coverage}{deck}")

    return " ".join(layers)


def calc_station_pressure(altimeter: float, elevation_ft: float | str | None) -> str:
    if elevation_ft is None:
        return ""
    elevation_m = float(elevation_ft) * 0.3048
    station_pressure = 288 - (0.0065 * elevation_m)
    station_pressure = station_pressure / 288
    station_pressure = station_pressure**5.2561
    station_pressure = float(altimeter) * station_pressure
    return f"{station_pressure:.2f}"


def format_station_pressure(value) -> str:
    if value is None:
        return ""
    numeric = float(value)
    if numeric < 50:
        return f"{numeric:.2f}"
    return f"{numeric / 33.684:.2f}"


def render_pressure_fields(station: dict, obs: dict, idx: int) -> dict[str, str]:
    station_pressure = format_station_pressure(get_value(obs, idx, "pressure_set_1"))
    altimeter_value = get_value(obs, idx, "altimeter_set_1")

    if not station_pressure and altimeter_value is not None:
        station_pressure = calc_station_pressure(
            float(altimeter_value),
            station.get("ELEVATION"),
        )

    return {
        "Sea Level Pressure (mb)": format_decimal(
            get_value(
                obs,
                idx,
                "sea_level_pressure_set_1",
                "sea_level_pressure_set_1d",
            )
        ),
        "Station Pressure (in Hg)": station_pressure,
        "Altimeter Setting (in Hg)": format_decimal(altimeter_value),
    }


def validate_row_width(row: dict[str, str]) -> None:
    missing = [column for column in OUTPUT_COLUMNS if column not in row]
    if missing:
        raise ValueError(f"Row is missing columns: {missing}")

    raw_fields = [row[column] for column in OUTPUT_COLUMNS]
    raw_line = "\t".join(raw_fields)
    field_count = len(raw_line.split("\t"))
    if field_count != len(OUTPUT_COLUMNS):
        raise ValueError(
            "Rendered row width does not match headers: "
            f"expected {len(OUTPUT_COLUMNS)}, got {field_count}"
        )


def render_observation_rows(station: dict, site: str) -> list[RenderedObservation]:
    obs = station.get("OBSERVATIONS", {})
    timestamps = obs.get("date_time", [])
    rows: list[RenderedObservation] = []

    for idx, raw_timestamp in enumerate(timestamps):
        wind_direction = get_value(obs, idx, "wind_cardinal_direction_set_1d")
        if wind_direction is None:
            wind_direction = degrees_to_cardinal(
                get_value(
                    obs,
                    idx,
                    "wind_direction_set_1",
                    "peak_wind_direction_set_1",
                )
            )

        row = {
            "Date/Time (L)": format_timestamp(raw_timestamp),
            "Temp. (\N{DEGREE SIGN}F)": format_int(
                get_value(obs, idx, "air_temp_set_1")
            ),
            "Dew Point (\N{DEGREE SIGN}F)": format_int(
                get_value(
                    obs,
                    idx,
                    "dew_point_temperature_set_1d",
                    "dew_point_temperature_set_1",
                )
            ),
            "Relative Humidity (%)": format_int(
                get_value(obs, idx, "relative_humidity_set_1")
            ),
            "Heat Index (\N{DEGREE SIGN}F)": format_int(
                get_value(obs, idx, "heat_index_set_1d")
            ),
            "Wind Chill (\N{DEGREE SIGN}F)": format_int(
                get_value(obs, idx, "wind_chill_set_1d")
            ),
            "Wind Direction": format_direction(wind_direction),
            "Wind Speed (mph)": format_wind_speed(obs, idx),
            "Visibility (miles)": format_decimal(
                get_value(obs, idx, "visibility_set_1")
            ),
            "Weather": format_weather(obs, idx),
            "Clouds (x100 ft)": format_sky_condition(obs, idx),
            "1 Hour Precip (in)": format_decimal(
                get_value(obs, idx, "precip_accum_one_hour_set_1")
            ),
            "3 Hour Precip (in)": format_decimal(
                get_value(obs, idx, "precip_accum_three_hour_set_1")
            ),
            "6 Hour Precip (in)": format_decimal(
                get_value(obs, idx, "precip_accum_six_hour_set_1")
            ),
            "24 Hour Precip (in)": format_decimal(
                get_value(obs, idx, "precip_accum_24_hour_set_1")
            ),
            "6 Hr Max (\N{DEGREE SIGN}F)": format_int(
                get_value(obs, idx, "air_temp_high_6_hour_set_1")
            ),
            "6 Hr Min (\N{DEGREE SIGN}F)": format_int(
                get_value(obs, idx, "air_temp_low_6_hour_set_1")
            ),
            "24 Hr Max (\N{DEGREE SIGN}F)": format_int(
                get_value(obs, idx, "air_temp_high_24_hour_set_1")
            ),
            "24 Hr Min (\N{DEGREE SIGN}F)": format_int(
                get_value(obs, idx, "air_temp_low_24_hour_set_1")
            ),
            "Location": site,
        }
        row.update(render_pressure_fields(station, obs, idx))
        validate_row_width(row)

        rows.append(
            RenderedObservation(
                dedupe_key=f"{site}|{raw_timestamp}",
                sort_key=raw_timestamp,
                row=row,
            )
        )

    rows.sort(key=lambda item: item.sort_key, reverse=True)
    return rows


def ensure_dataset_card(dataset_dir: Path) -> None:
    readme_path = dataset_dir / "README.md"
    readme_path.write_text(DATASET_CARD, encoding="utf-8")


def cleanup_dataset_workspace(dataset_dir: Path) -> None:
    cache_dir = dataset_dir / ".cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
    for legacy_file in dataset_dir.glob("*.txt"):
        legacy_file.unlink(missing_ok=True)


def load_existing_keys(state_dir: Path, site: str) -> set[str]:
    state_file = state_dir / f"{site}.keys.txt"
    if not state_file.exists():
        return set()
    return {
        line.strip()
        for line in state_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def write_state(state_dir: Path, site: str, keys: Iterable[str]) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    state_file = state_dir / f"{site}.keys.txt"
    lines = sorted(set(keys))
    state_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_existing_rows(dataset_dir: Path) -> list[dict[str, str]]:
    data_file = dataset_dir / DATA_FILE_NAME
    if not data_file.exists():
        return []

    with data_file.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        rows = [dict(row) for row in reader]

    for row in rows:
        validate_row_width(row)
    return rows


def write_dataset_rows(dataset_dir: Path, rows: list[dict[str, str]]) -> None:
    data_file = dataset_dir / DATA_FILE_NAME
    with data_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=OUTPUT_COLUMNS,
            delimiter="\t",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def merge_rows(
    dataset_dir: Path,
    observations_by_site: dict[str, list[RenderedObservation]],
) -> tuple[int, int]:
    state_dir = dataset_dir / STATE_DIRNAME
    existing_rows = load_existing_rows(dataset_dir)
    existing_row_keys = {
        f"{row['Location']}|{row['Date/Time (L)']}"
        for row in existing_rows
    }

    new_rows: list[dict[str, str]] = []
    added_total = 0

    for site, rendered_rows in observations_by_site.items():
        merged_keys = load_existing_keys(state_dir, site)
        for rendered in rendered_rows:
            if rendered.dedupe_key in merged_keys:
                continue
            viewer_key = (
                f"{rendered.row['Location']}|{rendered.row['Date/Time (L)']}"
            )
            if viewer_key in existing_row_keys:
                continue
            new_rows.append(rendered.row)
            merged_keys.add(rendered.dedupe_key)
            existing_row_keys.add(viewer_key)
            added_total += 1
        write_state(state_dir, site, merged_keys)

    merged_rows = new_rows + existing_rows
    write_dataset_rows(dataset_dir, merged_rows)
    return added_total, len(merged_rows)


def prepare_dataset_workspace(repo_id: str, token: str) -> Path:
    workspace = Path(tempfile.mkdtemp(prefix="weather-dataset-"))
    local_dir = workspace / "dataset"
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        token=token,
        local_dir=local_dir,
    )
    ensure_dataset_card(local_dir)
    return local_dir


def upload_dataset(dataset_dir: Path, repo_id: str, token: str) -> None:
    cleanup_dataset_workspace(dataset_dir)
    api = HfApi(token=token)
    api.upload_folder(
        folder_path=str(dataset_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Reseed weather dataset with structured TSV",
        delete_patterns=["*.txt", "*.tsv", ".state/*", "README.md"],
    )


def copy_preview(dataset_dir: Path) -> Path:
    cleanup_dataset_workspace(dataset_dir)
    preview_dir = Path.cwd() / "build" / OUTPUT_DIRNAME
    if preview_dir.exists():
        shutil.rmtree(preview_dir)
    shutil.copytree(dataset_dir, preview_dir)
    return preview_dir


def main() -> None:
    args = parse_args()
    token = load_hf_token()
    station_urls = read_station_urls(Path(args.urls_file))
    dataset_dir = prepare_dataset_workspace(args.repo_id, token)

    try:
        print(
            f"Loaded dataset workspace for {args.repo_id} and found "
            f"{len(station_urls)} stations."
        )
        observations_by_site: dict[str, list[RenderedObservation]] = {}
        validated_rows = 0

        for site, source_url in station_urls:
            station = fetch_station_payload(source_url, args.lookback_days)
            rendered_rows = render_observation_rows(station, site)
            observations_by_site[site] = rendered_rows
            validated_rows += len(rendered_rows)
            print(
                f"{site}: validated {len(rendered_rows)} rows with "
                f"{len(OUTPUT_COLUMNS)} tab-delimited columns."
            )

        added_total, total_rows = merge_rows(dataset_dir, observations_by_site)
        print(
            f"Merged {added_total} new rows. Dataset now has {total_rows} "
            f"rows after validating {validated_rows} rows."
        )

        if args.dry_run:
            preview_dir = copy_preview(dataset_dir)
            print(f"Dry run complete. Preview written to: {preview_dir}")
            return

        upload_dataset(dataset_dir, args.repo_id, token)
        print(f"Uploaded structured TSV dataset to {args.repo_id}.")
    finally:
        workspace_root = dataset_dir.parent
        if workspace_root.exists():
            shutil.rmtree(workspace_root, ignore_errors=True)


if __name__ == "__main__":
    main()
