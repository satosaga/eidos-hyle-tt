"""
Pinned regressions for core.fit_combiner.combine_fit_files.

combine_fit_files used to add each trial's *maximum* record.distance
into session.total_distance and leave those record distances un-remapped.
That is correct only for files whose odometer already starts at 0 and
is never concatenated with another such file. On Garmin-style absolute
odometer readings, two short rides were reported as a huge session
(e.g. 50060 m for two 30 m segments). Trainer-style zero-based trials
got a plausible session total (sum of maxima) but the combined record
stream reset to 0 at each trial boundary.

These tests pin the corrected contract: each trial contributes its
distance span (max - min among non-None distances), and record
distances are remapped onto one continuous activity starting at 0.
Timestamp-overlap shifting is unchanged and is pinned separately.
"""

from datetime import datetime, timezone
from pathlib import Path

from fit_tool.fit_file import FitFile
from fit_tool.fit_file_builder import FitFileBuilder
from fit_tool.profile.messages.file_id_message import FileIdMessage
from fit_tool.profile.messages.record_message import RecordMessage
from fit_tool.profile.messages.session_message import SessionMessage
from fit_tool.profile.profile_type import FileType

from core.fit_combiner import combine_fit_files


def _write_activity(path: Path, start_ms: int, distances: list[float], step_ms: int = 1000) -> None:
    builder = FitFileBuilder(auto_define=True, min_string_size=50)
    file_id = FileIdMessage()
    file_id.type = FileType.ACTIVITY
    file_id.time_created = start_ms
    file_id.manufacturer = 255
    file_id.product_name = "test"
    file_id.serial_number = 1
    builder.add(file_id)
    for i, distance in enumerate(distances):
        record = RecordMessage()
        record.timestamp = start_ms + i * step_ms
        record.distance = distance
        record.power = 200
        record.speed = 10.0
        builder.add(record)
    builder.build().to_file(str(path))


def _session_and_distances(path: Path) -> tuple[SessionMessage, list[float]]:
    fit = FitFile.from_file(str(path))
    records = [r.message for r in fit.records if isinstance(r.message, RecordMessage)]
    session = next(r.message for r in fit.records if isinstance(r.message, SessionMessage))
    return session, [r.distance for r in records]


def test_absolute_odometer_trials_use_span_and_remap(tmp_path: Path):
    """Two 30 m rides with large odometer origins combine to ~60 m, not a sum of maxima."""
    input_dir = tmp_path / "in"
    output_dir = tmp_path / "out"
    input_dir.mkdir()
    output_dir.mkdir()
    t0 = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    _write_activity(input_dir / "ride1.fit", t0, [20000, 20010, 20020, 20030])
    _write_activity(input_dir / "ride2.fit", t0 + 200_000, [30000, 30010, 30020, 30030])

    output = combine_fit_files(input_dir, output_dir)
    assert output is not None
    session, distances = _session_and_distances(output)

    assert session.total_distance == 60.0
    assert distances == [0.0, 10.0, 20.0, 30.0, 30.0, 40.0, 50.0, 60.0]


def test_trainer_style_zero_based_trials_are_concatenated(tmp_path: Path):
    """Trainer trials already start at 0; session total is still the sum of spans,
    but the second trial must continue the combined odometer rather than reset."""
    input_dir = tmp_path / "in"
    output_dir = tmp_path / "out"
    input_dir.mkdir()
    output_dir.mkdir()
    t0 = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    _write_activity(input_dir / "20260101_100000_courseA_try1.fit", t0, [0.0, 10.0, 20.0, 30.0, 40.0])
    _write_activity(input_dir / "20260101_100100_courseA_try2.fit", t0 + 100_000, [0.0, 10.0, 20.0, 30.0, 40.0])

    output = combine_fit_files(input_dir, output_dir)
    assert output is not None
    session, distances = _session_and_distances(output)

    assert session.total_distance == 80.0
    assert distances == [0.0, 10.0, 20.0, 30.0, 40.0, 40.0, 50.0, 60.0, 70.0, 80.0]


def test_overlapping_trials_still_shift_timestamps(tmp_path: Path):
    """Distance remapping must not drop the existing timestamp-overlap shift."""
    input_dir = tmp_path / "in"
    output_dir = tmp_path / "out"
    input_dir.mkdir()
    output_dir.mkdir()
    t0 = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    # Second trial starts during the first (3 s into a 4 s recording).
    _write_activity(input_dir / "a.fit", t0, [0.0, 10.0, 20.0, 30.0])
    _write_activity(input_dir / "b.fit", t0 + 3_000, [0.0, 10.0, 20.0])

    output = combine_fit_files(input_dir, output_dir)
    assert output is not None
    fit = FitFile.from_file(str(output))
    records = [r.message for r in fit.records if isinstance(r.message, RecordMessage)]
    timestamps = [r.timestamp for r in records]
    distances = [r.distance for r in records]

    assert distances == [0.0, 10.0, 20.0, 30.0, 30.0, 40.0, 50.0]
    assert timestamps == sorted(timestamps)
    # 1 s spacing between the last record of trial 1 and the first of trial 2.
    assert timestamps[4] - timestamps[3] == 1000
