from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.sync_weather_dataset import (
    OUTPUT_COLUMNS,
    RenderedObservation,
    extract_site_code,
    format_sky_condition,
    format_timestamp,
    merge_rows,
    validate_row_width,
    write_dataset_rows,
)


class SyncWeatherDatasetTests(unittest.TestCase):
    def make_row(self):
        row = {column: "" for column in OUTPUT_COLUMNS}
        row["Date/Time (L)"] = "Apr 19, 10:20 pm"
        row["Temp. (\N{DEGREE SIGN}F)"] = "61"
        row["Location"] = "KMDW"
        return row

    def test_extract_site_code(self):
        site = extract_site_code(
            "https://www.weather.gov/wrh/timeseries?site=KMDW"
        )
        self.assertEqual(site, "KMDW")

    def test_format_timestamp(self):
        rendered = format_timestamp("2026-04-19T15:40:00-0500")
        self.assertEqual(rendered, "Apr 19, 3:40 pm")

    def test_format_sky_condition(self):
        obs = {
            "cloud_layer_1_code_set_1": [452],
            "cloud_layer_2_code_set_1": [753],
        }
        rendered = format_sky_condition(obs, 0)
        self.assertEqual(rendered, "SCT045 BKN075")

    def test_validate_row_width(self):
        validate_row_width(self.make_row())

    def test_merge_rows_deduplicates_timestamp_keys(self):
        with TemporaryDirectory() as tmp_dir:
            dataset_dir = Path(tmp_dir)
            write_dataset_rows(dataset_dir, [])
            added, total = merge_rows(
                dataset_dir,
                {
                    "KMDW": [
                        RenderedObservation(
                            dedupe_key="KMDW|2026-04-19T15:40:00-0500",
                            sort_key="2026-04-19T15:40:00-0500",
                            row=self.make_row(),
                        ),
                        RenderedObservation(
                            dedupe_key="KMDW|2026-04-19T15:40:00-0500",
                            sort_key="2026-04-19T15:40:00-0500",
                            row=self.make_row(),
                        ),
                    ]
                },
            )

            self.assertEqual(added, 1)
            self.assertEqual(total, 1)


if __name__ == "__main__":
    unittest.main()
