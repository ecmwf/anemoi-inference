# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from datetime import datetime
from datetime import timedelta
from unittest.mock import MagicMock

import pytest

from anemoi.inference.inputs.ekd import FieldlistInput
from anemoi.inference.inputs.gribfile import GribFileInput

BASE_DATES = [datetime(2024, 1, 1, 0), datetime(2024, 1, 3, 0), datetime(2024, 1, 2, 0)]


class _FakeTime:
    def __init__(self, base: datetime, step: timedelta) -> None:
        self._base = base
        self._step = step

    def base_datetime(self) -> datetime:
        return self._base

    def valid_datetime(self) -> datetime:
        return self._base + self._step


class _FakeField:
    def __init__(self, base: datetime, step: timedelta) -> None:
        self.time = _FakeTime(base, step)


class _FakeFieldList:
    """Minimal stand-in for an earthkit FieldList supporting `order_by` and indexing."""

    def __init__(self, fields: list[_FakeField]) -> None:
        self._fields = fields

    def order_by(self, **kwargs: str) -> "_FakeFieldList":
        ((key, order),) = kwargs.items()
        assert order in ("ascending", "descending")
        method = {"time.base_datetime": "base_datetime", "time.valid_datetime": "valid_datetime"}[key]
        return _FakeFieldList(
            sorted(
                self._fields,
                key=lambda f: getattr(f.time, method)(),
                reverse=order == "descending",
            )
        )

    def __getitem__(self, index: int) -> _FakeField:
        return self._fields[index]


class _TestFieldlistInput(FieldlistInput):
    trace_name = "test-fieldlist"
    patterns = ("*.grib",)


def _make_input(cls: type[FieldlistInput] = _TestFieldlistInput, **kwargs) -> FieldlistInput:
    context = MagicMock()
    metadata = MagicMock()
    metadata.dataset_name = "test"
    metadata.default_namer.return_value = lambda field, original_metadata: "var"
    return cls(context, metadata, path="unused.grib", variables=["2t"], **kwargs)


def _set_fieldlist(input: FieldlistInput, fieldlist: _FakeFieldList) -> None:
    # `_fieldlist` is a cached_property, so inject the value into the instance dict
    input.__dict__["_fieldlist"] = fieldlist


@pytest.mark.parametrize("cls", [_TestFieldlistInput, GribFileInput])
def test_from_forecast_defaults_to_false(cls):
    assert _make_input(cls).from_forecast is False


@pytest.mark.parametrize("cls", [_TestFieldlistInput, GribFileInput])
def test_from_forecast_is_stored(cls):
    assert _make_input(cls, from_forecast=True).from_forecast is True


@pytest.mark.parametrize("from_forecast", [False, True])
def test_default_initial_date_is_most_recent(from_forecast):
    input = _make_input(from_forecast=from_forecast)
    # Fields from forecasts with different base dates and steps
    fields = [_FakeField(base, step) for base in BASE_DATES for step in (timedelta(0), timedelta(hours=6))]
    _set_fieldlist(input, _FakeFieldList(fields))

    if from_forecast:
        assert input.default_initial_date() == datetime(2024, 1, 3, 0)
    else:
        assert input.default_initial_date() == datetime(2024, 1, 3, 6)


@pytest.mark.parametrize("from_forecast", [False, True])
def test_load_forcings_state_passes_select_reference_date(from_forecast):
    input = _make_input(from_forecast=from_forecast)
    fieldlist = _FakeFieldList([])
    _set_fieldlist(input, fieldlist)
    input._load_forcings_state = MagicMock(return_value={"fields": {}})  # type: ignore[method-assign]

    dates = [datetime(2024, 1, 1, 6)]
    current_state = {"latitudes": None, "longitudes": None}
    input.load_forcings_state(dates=dates, current_state=current_state)

    input._load_forcings_state.assert_called_once_with(
        fieldlist,
        dates=dates,
        current_state=current_state,
        select_reference_date=from_forecast,
    )
