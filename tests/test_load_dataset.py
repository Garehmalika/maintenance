from datetime import datetime, timezone

import pandas as pd

from data.load_dataset import compute_shift, shift_dates


def test_last_measure_lands_on_current_hour() -> None:
    telemetry = pd.DataFrame(
        {"ts": pd.to_datetime(["2015-12-31 22:00", "2016-01-01 06:00"], utc=True)}
    )
    now = datetime(2026, 11, 29, 16, 42, tzinfo=timezone.utc)
    frames = {"telemetry": telemetry, "machines": pd.DataFrame({"machine_id": [1]})}

    shift_dates(frames, compute_shift(telemetry, now))

    assert telemetry["ts"].max() == pd.Timestamp("2026-11-29 16:00", tz="UTC")
    # L'écart entre mesures est conservé
    assert telemetry["ts"].diff().iloc[1] == pd.Timedelta(hours=8)
