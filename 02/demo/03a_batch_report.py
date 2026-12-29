"""Write an audited nightly sleep and HRV report from a YAML configuration."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import polars as pl
import yaml


def scan_eligible_diary(config: dict) -> pl.LazyFrame:
    start = date.fromisoformat(str(config["filters"]["start_date"]))
    return (
        pl.scan_parquet(config["inputs"]["sleep_parquet"])
        .select("user_id", "date", "sleep_efficiency")
        .filter(pl.col("date") >= start)
    )


def summarize_sensor_nights(config: dict, date_key: pl.Expr) -> pl.LazyFrame:
    """Group usable overnight segments by participant and the supplied date key."""
    filters = config["filters"]
    start = date.fromisoformat(str(filters["start_date"]))
    first_hour = int(filters["night_hours"]["start"])
    last_hour = int(filters["night_hours"]["end"])
    if not 0 <= last_hour < first_hour <= 23:
        raise ValueError("Provide an overnight window with start hour later than end hour.")

    timestamp = pl.col("ts_start")
    hour = timestamp.dt.hour()
    user_id = pl.concat_str(
        [pl.lit("USER-"), pl.col("device_id").str.split("-").list.get(1)]
    )
    return (
        pl.scan_parquet(config["inputs"]["sensor_parquet"])
        .filter(
            (pl.col("missingness_score") <= float(filters["missingness_max"]))
            & ((hour >= first_hour) | (hour <= last_hour))
        )
        .with_columns(user_id.alias("user_id"), date_key.alias("date"))
        .filter(pl.col("date") >= start)
        .group_by("user_id", "date")
        .agg(
            pl.len().alias("num_segments"),
            pl.mean("heart_rate").alias("night_mean_hr"),
            pl.mean("hrv_sdnn").alias("night_mean_sdnn"),
        )
    )


def build_night_roster(config: dict) -> pl.LazyFrame:
    """Preserve one eligible diary row per participant and bedtime date."""
    timestamp = pl.col("ts_start")
    last_hour = int(config["filters"]["night_hours"]["end"])
    bedtime_date = (
        pl.when(timestamp.dt.hour() <= last_hour)
        .then(timestamp.dt.offset_by("-1d").dt.date())
        .otherwise(timestamp.dt.date())
    )
    diary = scan_eligible_diary(config)
    nightly = summarize_sensor_nights(config, bedtime_date)
    profiles = pl.scan_parquet(config["inputs"]["users_parquet"]).select(
        "user_id", "occupation", "gender"
    )
    return (
        diary.join(nightly, on=["user_id", "date"], how="left", validate="1:1")
        .join(profiles, on="user_id", how="left", validate="m:1")
        .with_columns(pl.col("num_segments").fill_null(0))
    )


def summarize_roster(roster: pl.LazyFrame) -> pl.LazyFrame:
    paired = pl.col("sleep_efficiency").is_not_null() & pl.col("night_mean_sdnn").is_not_null()
    return (
        roster.group_by("occupation", "gender")
        .agg(
            pl.len().alias("n_nights"),
            (pl.col("num_segments") > 0).sum().alias("n_nights_with_sensor"),
            paired.sum().alias("n_pairs"),
            pl.mean("sleep_efficiency").alias("avg_sleep_efficiency"),
            pl.mean("night_mean_sdnn").alias("avg_night_sdnn"),
            pl.corr("sleep_efficiency", "night_mean_sdnn").fill_nan(None).alias("corr_sleep_sdnn"),
        )
        .sort("occupation", "gender")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("03a_config.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    report = summarize_roster(build_night_roster(config))
    print(report.explain())
    output = report.collect(engine="streaming")
    for name, write in {
        "report_parquet": output.write_parquet,
        "report_csv": output.write_csv,
    }.items():
        path = Path(config["outputs"][name])
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path)
        print(f"Wrote {output.height} rows to {path}")


if __name__ == "__main__":
    main()
