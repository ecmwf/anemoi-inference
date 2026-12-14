# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import numpy as np
import pytest
from earthkit.data.utils.dates import to_datetime, to_timedelta

from anemoi.inference.grib.encoding import check_encoding, encode_message, grib_keys, render_template
from anemoi.inference.testing.variables import tp, w_100, z


def _make_template(missing_value=9999):
    """Create a minimal GRIB2 template field from eccodes samples."""
    import earthkit.data as ekd
    import eccodes

    raw = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
    eccodes.codes_set(raw, "missingValue", missing_value)
    message = eccodes.codes_get_message(raw)
    eccodes.codes_release(raw)
    return ekd.from_source("memory", message).to_fieldlist()[0]


def _read_values(handle):
    """Return the full ndp values array from a CodesHandle (missing→missingValue fill)."""
    import eccodes

    return eccodes.codes_get_double_array(handle._handle, "values")


@pytest.mark.parametrize(
    "missing_value, expect_bitmap",
    [
        (9999, True),
        (-9999, True),
    ],
)
def test_encode_message_nan_becomes_bitmap(missing_value, expect_bitmap):
    """NaN values should be encoded as bitmap-missing, not as real data."""

    template = _make_template(missing_value=missing_value)
    ndp = template.get("metadata.numberOfDataPoints")

    values = np.full(ndp, 8500.0)
    values[0] = np.nan  # one NaN that should become bitmap-missing

    handle = encode_message(
        values=values,
        template=template,
        metadata={},
        check_nans=True,
        missing_value=missing_value,
    )

    nv = handle.get("numberOfValues")
    bitmap_missing = ndp - nv
    assert bitmap_missing == 1, f"Expected 1 bitmap-missing point, got {bitmap_missing}"

    out_vals = _read_values(handle)
    mv = handle.get("missingValue")
    present = out_vals[out_vals != mv]
    assert np.all(present == pytest.approx(8500.0)), "Non-NaN values should be unchanged"


def test_encode_message_default_missing_value_is_negative_sentinel():
    """Default missing_value (-9999) avoids collision with physically valid geophysical values."""

    template = _make_template(missing_value=-9999)
    ndp = template.get("metadata.numberOfDataPoints")

    values = np.full(ndp, 8500.0)
    values[0] = np.nan

    handle = encode_message(
        values=values,
        template=template,
        metadata={},
        check_nans=True,
        # missing_value not passed — should default to -9999
    )

    nv = handle.get("numberOfValues")
    assert ndp - nv == 1


def test_encode_message_missing_value_collision():
    """When a real value equals the missing_value sentinel, it appears as bitmap-missing.

    This documents the known collision bug: if missing_value=9999 and a grid point
    has a physically valid value that quantizes to exactly 9999, it will be incorrectly
    encoded as bitmap-missing.  Using a large sentinel (e.g. 9.999e20) avoids this.
    """

    template = _make_template(missing_value=9999)
    ndp = template.get("metadata.numberOfDataPoints")

    values = np.full(ndp, 8500.0)
    values[0] = np.nan  # intended missing
    values[1] = 9999.0  # real value equal to sentinel — will also become missing

    handle = encode_message(
        values=values,
        template=template,
        metadata={},
        check_nans=True,
        missing_value=9999,
    )

    nv = handle.get("numberOfValues")
    bitmap_missing = ndp - nv
    # Both the NaN and the 9999 real value are treated as missing
    assert bitmap_missing == 2, f"Expected 2 bitmap-missing (NaN + real 9999 collision), got {bitmap_missing}"


def test_encode_message_negative_sentinel_no_collision():
    """Using a negative sentinel (-9999) avoids collision with real geophysical values."""

    NEGATIVE_SENTINEL = -9999
    template = _make_template(missing_value=NEGATIVE_SENTINEL)
    ndp = template.get("metadata.numberOfDataPoints")

    values = np.full(ndp, 8500.0)
    values[0] = np.nan  # intended missing
    values[1] = 9999.0  # real value equal to old positive sentinel — should NOT become missing

    handle = encode_message(
        values=values,
        template=template,
        metadata={},
        check_nans=True,
        missing_value=NEGATIVE_SENTINEL,
    )

    nv = handle.get("numberOfValues")
    bitmap_missing = ndp - nv
    assert bitmap_missing == 1, f"Expected exactly 1 bitmap-missing (only the NaN), got {bitmap_missing}"


@pytest.mark.parametrize(
    "template, handle, expected",
    [
        (
            "{dateTime}_{step:03}.grib",
            {"dateTime": "202001011200", "step": 6},
            "202001011200_006.grib",
        ),
        (
            "{validityDate}{validityTime:04}.grib",
            {"validityDate": "20200101", "validityTime": 900},
            "202001010900.grib",
        ),
    ],
)
def test_render_template(template, handle, expected):
    """Test the render_template function.

    NOTE: we mock the handle with a dictionary.
    """
    result = render_template(template, handle)
    assert result == expected


@pytest.mark.parametrize(
    "variable, date, step, start_steps, expected_keys",
    [
        (
            tp,
            to_datetime("20250101T0000"),
            to_timedelta(0),
            {},
            {
                "date": 20241231,
                "time": 1800,
                "startStep": 0,
                "endStep": 6,
                "stepType": "accum",
                "shortName": "tp",
                "dataType": "fc",
            },
        ),
        (
            tp,
            to_datetime("20250101T0000"),
            to_timedelta(6),
            {},
            {
                "date": 20250101,
                "time": 0,
                "startStep": 0,
                "endStep": 6,
                "stepType": "accum",
                "shortName": "tp",
                "dataType": "fc",
            },
        ),
        (
            tp,
            to_datetime("20250101T0000"),
            to_timedelta(12),
            {},
            {
                "date": 20250101,
                "time": 0,
                "startStep": 6,
                "endStep": 12,
                "stepType": "accum",
                "shortName": "tp",
                "dataType": "fc",
            },
        ),
        (
            tp,
            to_datetime("20250101T0000"),
            to_timedelta(12),
            {"tp": to_timedelta(0)},
            {
                "date": 20250101,
                "time": 0,
                "startStep": 0,
                "endStep": 12,
                "stepType": "accum",
                "shortName": "tp",
                "dataType": "fc",
            },
        ),
        (
            z,
            to_datetime("20250101T0000"),
            to_timedelta(0),
            {},
            {
                "date": 20250101,
                "time": 0,
                "step": 0,
                "stepType": "instant",
                "shortName": "z",
                "dataType": "fc",
            },
        ),
        (
            z,
            to_datetime("20250101T0000"),
            to_timedelta(6),
            {},
            {
                "date": 20250101,
                "time": 0,
                "step": 6,
                "stepType": "instant",
                "shortName": "z",
                "dataType": "fc",
            },
        ),
        (
            w_100,
            to_datetime("20250101T0000"),
            to_timedelta(6),
            {},
            {
                "date": 20250101,
                "time": 0,
                "step": 6,
                "stepType": "instant",
                "shortName": "w",
                "dataType": "fc",
                "level": 100,
                "typeOfLevel": "isobaricInhPa",
            },
        ),
    ],
)
def test_grib_keys(variable, date, step, start_steps, expected_keys):
    encoding = grib_keys(
        values=None,
        template=None,
        variable=variable,
        ensemble=False,
        param=variable.param,
        date=date,
        step=step,
        previous_step=None,
        start_steps=start_steps,
        keys={},
    )

    for key, expected_value in expected_keys.items():
        assert encoding[key] == expected_value


def _grib_keys_for(variable, step, start_steps=None, keys=None):
    return grib_keys(
        values=None,
        template=None,
        variable=variable,
        ensemble=False,
        param=variable.param,
        date=to_datetime("20250101T0000"),
        step=step,
        previous_step=None,
        start_steps=start_steps or {},
        keys=keys or {},
    )


@pytest.mark.parametrize(
    "variable, step, start_steps, expected_keys",
    [
        (
            z,
            to_timedelta("10m"),
            {},
            {"stepUnits": "m", "step": 10, "stepType": "instant"},
        ),
        (
            z,
            to_timedelta(6),
            {},
            {"stepUnits": "m", "step": 360, "stepType": "instant"},
        ),
        # accumulation from the start of the forecast, as written by accumulate_from_start_of_forecast
        (
            tp,
            to_timedelta("370m"),
            {"tp": to_timedelta(0)},
            {"stepUnits": "m", "startStep": 0, "endStep": 370, "stepType": "accum"},
        ),
        # 6 h period of tp, in minutes
        (
            tp,
            to_timedelta(12),
            {},
            {"stepUnits": "m", "startStep": 360, "endStep": 720, "stepType": "accum"},
        ),
    ],
)
def test_grib_keys_step_units_minutes(variable, step, start_steps, expected_keys):
    """With stepUnits='m' in the output encoding, steps are encoded in minutes."""
    encoding = _grib_keys_for(variable, step, start_steps, keys={"stepUnits": "m"})

    for key, expected_value in expected_keys.items():
        assert encoding[key] == expected_value

    # stepUnits must be set before the steps, which ecCodes reads in that unit
    order = list(encoding)
    for key in ("step", "startStep", "endStep"):
        if key in encoding:
            assert order.index("stepUnits") < order.index(key)
    if "productDefinitionTemplateNumber" in encoding:
        assert order.index("productDefinitionTemplateNumber") < order.index("stepUnits")


def test_grib_keys_hourly_unchanged_without_step_units():
    """Without stepUnits, steps are encoded in hours as before."""
    encoding = _grib_keys_for(z, to_timedelta(6))
    assert encoding["step"] == 6
    assert "stepUnits" not in encoding


@pytest.mark.parametrize("keys", [{}, {"stepUnits": "h"}])
def test_grib_keys_subhourly_step_needs_finer_units(keys):
    """A sub-hourly step cannot be encoded in hours: a clear error asks for stepUnits."""
    with pytest.raises(ValueError, match="stepUnits"):
        _grib_keys_for(z, to_timedelta("10m"), keys=keys)


def test_grib_keys_unsupported_step_units():
    with pytest.raises(ValueError, match="Unsupported stepUnits"):
        _grib_keys_for(z, to_timedelta(6), keys={"stepUnits": "D"})


@pytest.mark.parametrize(
    "variable, step, start_steps, expected",
    [
        (z, to_timedelta("10m"), {}, {"step": 10, "endStep": 10}),
        (z, to_timedelta(6), {}, {"step": 360, "endStep": 360}),
        (
            tp,
            to_timedelta("370m"),
            {"tp": to_timedelta(0)},
            {"startStep": 0, "endStep": 370},
        ),
    ],
)
def test_encode_message_step_units_minutes_roundtrip(tmp_path, variable, step, start_steps, expected):
    """Minute steps survive GRIB2 encoding: ecCodes and earthkit read them back as such."""
    import earthkit.data as ekd

    template = _make_template()
    ndp = template.get("metadata.numberOfDataPoints")
    keys = _grib_keys_for(variable, step, start_steps, keys={"stepUnits": "m", "edition": 2})

    handle = encode_message(values=np.zeros(ndp), template=template, metadata=keys)

    assert handle.get_long("stepUnits") == 0  # code table 4.4: minute
    check_encoding(handle, keys)  # what the GRIB output checks after encoding (check_encoding=True)
    for key, value in expected.items():
        assert handle.get_long(key) == value
    assert render_template("{date}{time:04}_{step:03}.grib", handle) == f"202501010000_{expected['endStep']:03}.grib"

    path = tmp_path / "out.grib"
    with open(path, "wb") as f:
        handle.write(f)
    field = ekd.from_source("file", str(path)).to_fieldlist()[0]
    assert field.get("time.valid_datetime") == to_datetime("20250101T0000") + step
