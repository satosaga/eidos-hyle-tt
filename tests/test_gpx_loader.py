"""
Pinned regressions for core.data_manager GPX ingest.

_parse_gpx_to_ndarray previously searched only for GPX 1.1 namespaced
<trkpt> elements. A valid GPX 1.0 (or unnamespaced) track therefore
parsed as an empty array, and load_course crashed in _clean_and_project
with a NumPy AxisError instead of reporting that no points were found.

These tests pin the corrected contract: GPX 1.1, GPX 1.0, and
default-namespace tracks load; a file with no <trkpt> elements
(including a route-only file) is rejected with ValueError; a <trkpt>
with a missing or empty <ele> is rejected rather than defaulting to
0.0 m. load_course tests write into a temporary directory, not
resources/gpx/.
"""

import numpy as np
import pytest

import core.data_manager
from core.data_manager import _parse_gpx_to_ndarray, load_course
from core.schema import RunSettings

_NO_TRACK_POINTS_MSG = (
    "GPX file contains no track points (<trkpt>); "
    "route-only files (<rte>) are not accepted"
)

_TRKPTS = """
  <trk><name>t</name><trkseg>
    <trkpt lat="44.0" lon="141.0"><ele>10</ele></trkpt>
    <trkpt lat="44.001" lon="141.001"><ele>12</ele></trkpt>
  </trkseg></trk>
"""

_GPX_1_1 = (
    '<?xml version="1.0"?>'
    '<gpx xmlns="http://www.topografix.com/GPX/1/1" version="1.1">'
    f"{_TRKPTS}</gpx>"
)

_GPX_1_0 = (
    '<?xml version="1.0"?>'
    '<gpx xmlns="http://www.topografix.com/GPX/1/0" version="1.0">'
    f"{_TRKPTS}</gpx>"
)

_GPX_NO_NS = (
    '<?xml version="1.0"?>'
    f'<gpx version="1.1">{_TRKPTS}</gpx>'
)

_GPX_RTEPT = """<?xml version="1.0"?>
<gpx xmlns="http://www.topografix.com/GPX/1/1" version="1.1">
  <rte>
    <rtept lat="44.0" lon="141.0"><ele>10</ele></rtept>
    <rtept lat="44.001" lon="141.001"><ele>12</ele></rtept>
  </rte>
</gpx>
"""

_GPX_EMPTY = (
    '<?xml version="1.0"?>'
    '<gpx xmlns="http://www.topografix.com/GPX/1/1" version="1.1"></gpx>'
)

_GPX_MISSING_ELE = """<?xml version="1.0"?>
<gpx xmlns="http://www.topografix.com/GPX/1/1" version="1.1">
  <trk><trkseg>
    <trkpt lat="44.0" lon="141.0"><ele>10</ele></trkpt>
    <trkpt lat="44.001" lon="141.001"></trkpt>
  </trkseg></trk>
</gpx>
"""

_GPX_EMPTY_ELE = """<?xml version="1.0"?>
<gpx xmlns="http://www.topografix.com/GPX/1/1" version="1.1">
  <trk><trkseg>
    <trkpt lat="44.0" lon="141.0"><ele>10</ele></trkpt>
    <trkpt lat="44.001" lon="141.001"><ele></ele></trkpt>
  </trkseg></trk>
</gpx>
"""


def _assert_two_points(arr: np.ndarray) -> None:
    assert arr.shape == (2, 3)
    np.testing.assert_allclose(arr[0], [44.0, 141.0, 10.0])
    np.testing.assert_allclose(arr[1], [44.001, 141.001, 12.0])


def _run_settings() -> RunSettings:
    # n_seg_max * seg_length_min must stay below the ~140 m two-point track.
    # gpx_filename is validated against the real resources/gpx/ directory
    # (schema imports BASE_GPX_DIR from io_config); load_course itself
    # reads from core.data_manager.BASE_GPX_DIR, which tests monkeypatch.
    return RunSettings(
        gpx_filename="sample_course.gpx",
        n_seg_min=1,
        n_seg_max=1,
        initial_base_seed=42,
        seed_factor=1,
        time_step=0.1,
        seg_power_max=1000.0,
        seg_power_min=0.0,
        seg_length_min=1.0,
        distance_step=1.0,
    )


def test_parse_gpx_1_1_track():
    _assert_two_points(_parse_gpx_to_ndarray(_GPX_1_1))


def test_parse_gpx_1_0_track():
    _assert_two_points(_parse_gpx_to_ndarray(_GPX_1_0))


def test_parse_unnamespaced_track():
    _assert_two_points(_parse_gpx_to_ndarray(_GPX_NO_NS))


def test_parse_route_only_gpx_is_rejected():
    with pytest.raises(ValueError, match=r"no track points \(<trkpt>\); route-only files \(<rte>\) are not accepted"):
        _parse_gpx_to_ndarray(_GPX_RTEPT)


def test_parse_empty_gpx_raises_value_error():
    with pytest.raises(ValueError, match=r"no track points \(<trkpt>\); route-only files \(<rte>\) are not accepted"):
        _parse_gpx_to_ndarray(_GPX_EMPTY)


def test_parse_trkpt_missing_ele_raises_value_error():
    with pytest.raises(ValueError, match=r"missing or empty <ele>"):
        _parse_gpx_to_ndarray(_GPX_MISSING_ELE)


def test_parse_trkpt_empty_ele_raises_value_error():
    with pytest.raises(ValueError, match=r"missing or empty <ele>"):
        _parse_gpx_to_ndarray(_GPX_EMPTY_ELE)


def test_load_course_accepts_gpx_1_0(tmp_path, monkeypatch):
    monkeypatch.setattr(core.data_manager, "BASE_GPX_DIR", str(tmp_path))
    path = tmp_path / "course.gpx"
    path.write_text(_GPX_1_0, encoding="utf-8")
    points = load_course(path.name, _run_settings())
    assert len(points.x) == 2
    assert points.origin_lat == 44.0
    assert points.origin_lon == 141.0


def test_load_course_empty_gpx_raises_value_error_not_axiserror(tmp_path, monkeypatch):
    monkeypatch.setattr(core.data_manager, "BASE_GPX_DIR", str(tmp_path))
    path = tmp_path / "empty.gpx"
    path.write_text(_GPX_EMPTY, encoding="utf-8")
    with pytest.raises(ValueError, match=r"no track points \(<trkpt>\); route-only files \(<rte>\) are not accepted"):
        load_course(path.name, _run_settings())
