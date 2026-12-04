# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import itertools
from datetime import datetime
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from earthkit.data.core.field import Field
from earthkit.data.core.fieldlist import FieldList
from earthkit.data.utils.dates import to_datetime

from anemoi.inference.inputs import create_input
from anemoi.inference.inputs.ekd import RequestInput
from anemoi.inference.pre_processors import create_pre_processor
from anemoi.inference.pre_processors.deaccumulate import Deaccumulate

LATITUDES = np.array([10.0, 10.0, 0.0, 0.0])
LONGITUDES = np.array([0.0, 90.0, 0.0, 90.0])

ACCUMULATIONS = {"tp": 1.0, "ssrd": 1000.0}  # the scale of the accumulated value of each
INSTANTANEOUS = ["2t"]


def hours(n: int) -> timedelta:
    return timedelta(hours=n)


def cumulative(valid: datetime, t0: datetime) -> float:
    """What has fallen at `valid` since a time long before `t0`: always increasing, never linear."""
    return (100.0 + (valid - t0) / hours(1)) ** 2


class FakeInput(RequestInput):
    """A forecast input on a fake archive, where the accumulations follow `cumulative`.

    An accumulation at a step of a run is what has fallen since the run started (step 0 is 0),
    so the accumulation over (T - 6h, T] is the same whatever the run it is taken from.
    """

    def __init__(self, context, metadata, t0, **kwargs):
        super().__init__(context, metadata, variables=[*INSTANTANEOUS, *ACCUMULATIONS], from_forecast=True, **kwargs)
        self.t0 = t0
        self.requests: list[dict] = []

    def build_requests(self, variables, dates):
        dates = [to_datetime(d) for d in dates]
        requests = []
        # One request per day, as `Metadata.mars_requests` does not invent datetimes with a date x time product
        for day in sorted({d.date() for d in dates}):
            request = {
                "class": "od",
                "type": "fc",
                "param": variables,
                "date": [day.strftime("%Y-%m-%d")],
                "time": sorted({d.strftime("%H%M") for d in dates if d.date() == day}),
            }
            requests.extend(self.patch_data_request(request))
        return requests

    def _retrieve(self, requests, **kwargs):
        self.requests.extend(requests)
        fields = []
        for request in requests:
            runs = [to_datetime(f"{d}T{t}") for d, t in itertools.product(request["date"], request["time"])]
            params = request["param"] if isinstance(request["param"], list) else [request["param"]]
            for base, step, param in itertools.product(runs, request["step"], params):
                valid = base + hours(step)
                if param in ACCUMULATIONS:
                    value = ACCUMULATIONS[param] * (cumulative(valid, self.t0) - cumulative(base, self.t0))
                else:
                    value = 273.0 + (valid - self.t0) / hours(1)
                fields.append(
                    Field.from_components(
                        values=np.full(4, value),
                        time={"base_datetime": base, "step": hours(step)},
                        parameter={"variable": param},
                    )
                )
        return FieldList.from_fields(fields)


def make_metadata() -> MagicMock:
    metadata = MagicMock()
    metadata.dataset_name = "test"
    metadata.accumulations = list(ACCUMULATIONS)
    metadata.timestep = hours(6)
    metadata.typed_variables = {name: SimpleNamespace(param=name) for name in [*INSTANTANEOUS, *ACCUMULATIONS]}
    metadata.default_namer.return_value = lambda field, md: md["param"]
    return metadata


def make_input(t0: datetime, **config) -> FakeInput:
    context = SimpleNamespace(
        reference_date=t0,
        pre_processors={"test": []},
        tensor_handlers={"test": SimpleNamespace(trace=None)},
        use_grib_paramid=False,
    )
    return FakeInput(context, make_metadata(), t0, pre_processors=[{"deaccumulate": config}])


def expected(name: str, valid: datetime, t0: datetime) -> float:
    """The value the model is trained on at `valid`."""
    if name in ACCUMULATIONS:
        return ACCUMULATIONS[name] * (cumulative(valid, t0) - cumulative(valid - hours(6), t0))
    return 273.0 + (valid - t0) / hours(1)


def runs_and_steps(input: FakeInput, name: str) -> list[tuple[str, list[int]]]:
    """The (run, steps) of the requests of a parameter, as `datetime` and hours."""
    return sorted(
        (f"{r['date'][0]}T{r['time'][0]}", r["step"])
        for r in input.requests
        if name in (r["param"] if isinstance(r["param"], list) else [r["param"]])
    )


def check_state(state: dict, input: FakeInput, dates: list[datetime], t0: datetime) -> None:
    assert sorted(state["fields"]) == sorted([*INSTANTANEOUS, *ACCUMULATIONS])
    for name, values in state["fields"].items():
        assert values.shape == (len(dates), 4)
        for row, date in zip(values, dates):
            np.testing.assert_allclose(row, expected(name, date, t0), err_msg=f"{name} at {date}")


@pytest.mark.parametrize("t0", [datetime(2024, 6, 1, 12), datetime(2024, 6, 1, 0)], ids=["same-day", "midnight"])
def test_initial_dates(t0):
    input = make_input(t0)
    dates = [t0 - hours(6), t0]

    state = input.create_input_state(dates=dates)

    check_state(state, input, dates, t0)
    previous, start = (d.strftime("%Y-%m-%dT%H%M") for d in (t0 - hours(6), t0))
    # Instantaneous: step 0 of the run started at each date
    assert runs_and_steps(input, "2t") == [(previous, [0]), (start, [0])]
    # Accumulated: the window ending at t0 - 6h from the run started at t0 - 12h, the one ending at t0 from the run
    # started at t0 - 6h (not from the run at t0, whose step 0 is also valid at t0 but is zero)
    assert runs_and_steps(input, "tp") == [
        ((t0 - hours(12)).strftime("%Y-%m-%dT%H%M"), [0, 6]),
        (previous, [0, 6]),
    ]
    assert runs_and_steps(input, "ssrd") == runs_and_steps(input, "tp")


@pytest.mark.parametrize("select_reference_date", [False, True])
def test_initial_dates_with_and_without_selecting_the_runs(select_reference_date):
    t0 = datetime(2024, 6, 1, 12)
    input = make_input(t0)
    dates = [t0 - hours(6), t0]

    fields = input.retrieve(input.variables, dates)
    state = input._create_state(
        fields,
        dates=dates,
        latitudes=LATITUDES,
        longitudes=LONGITUDES,
        select_reference_date=select_reference_date,
    )

    check_state(state, input, dates, t0)


def test_rollout_steps():
    t0 = datetime(2024, 6, 1, 12)
    input = make_input(t0)
    run = t0.strftime("%Y-%m-%dT%H%M")

    # First rollout step: the window (t0, t0 + 6h] is steps 0 and 6 of the run at t0
    date = t0 + hours(6)
    state = input.load_forcings_state(dates=[date], current_state={"latitudes": LATITUDES, "longitudes": LONGITUDES})
    check_state(state, input, [date], t0)
    assert runs_and_steps(input, "tp") == [(run, [0, 6])]
    assert runs_and_steps(input, "2t") == [(run, [6])]

    # Second: steps 6 and 12 of the same run
    input.requests.clear()
    date = t0 + hours(12)
    state = input.load_forcings_state(dates=[date], current_state={"latitudes": LATITUDES, "longitudes": LONGITUDES})
    check_state(state, input, [date], t0)
    assert runs_and_steps(input, "tp") == [(run, [6, 12])]
    assert runs_and_steps(input, "2t") == [(run, [12])]


def test_rollout_window_across_midnight():
    t0 = datetime(2024, 6, 1, 18)
    input = make_input(t0)
    date = t0 + hours(12)  # 2024-06-02T06, the window (2024-06-02T00, 2024-06-02T06]

    state = input.load_forcings_state(dates=[date], current_state={"latitudes": LATITUDES, "longitudes": LONGITUDES})

    check_state(state, input, [date], t0)
    assert runs_and_steps(input, "tp") == [("2024-06-01T1800", [6, 12])]


def test_adjacent_windows_do_not_leave_helper_or_duplicate_fields_in_the_state():
    t0 = datetime(2024, 6, 1, 12)
    input = make_input(t0)
    dates = [t0 + hours(6), t0 + hours(12), t0 + hours(18)]

    state = input.load_forcings_state(dates=dates, current_state={"latitudes": LATITUDES, "longitudes": LONGITUDES})

    # The windows share their endpoints (steps 6 and 12), but there is one row per date and variable
    check_state(state, input, dates, t0)


def test_non_accumulated_variables_are_untouched():
    t0 = datetime(2024, 6, 1, 12)
    input = make_input(t0)
    dates = [t0 - hours(6), t0]

    input.create_input_state(dates=dates)

    # The request of the instantaneous variable is not a window, and has no helper date
    assert [r for r in input.requests if r["param"] in ("2t", ["2t"])] == [
        {"class": "od", "type": "fc", "param": ["2t"], "date": ["2024-06-01"], "time": ["0600"], "step": [0]},
        {"class": "od", "type": "fc", "param": ["2t"], "date": ["2024-06-01"], "time": ["1200"], "step": [0]},
    ]
    assert all(not any(k.startswith("_") for k in r) for r in input.requests)


def test_period_and_params_can_be_configured():
    t0 = datetime(2024, 6, 1, 12)
    input = make_input(t0, period="3h", params=["tp"])

    requests = input.build_requests(["2t", "tp", "ssrd"], [t0])

    # `ssrd` is not de-accumulated here, so it is retrieved as it is, with `2t`
    assert requests == [
        {
            "class": "od",
            "type": "fc",
            "param": ["2t", "ssrd"],
            "date": ["2024-06-01"],
            "time": ["1200"],
            "step": [0],
        },
        {"class": "od", "type": "fc", "param": ["tp"], "date": ["2024-06-01"], "time": ["0900"], "step": [0, 3]},
    ]


def test_defaults_come_from_the_metadata():
    processor = Deaccumulate(MagicMock(), make_metadata())

    assert processor.params == ["tp", "ssrd"]
    assert processor.period == hours(6)
    assert processor.clip_negative == {"tp", "sf", "ssrd", "strd"}


def test_registered():
    processor = create_pre_processor(MagicMock(), "deaccumulate", make_metadata())

    assert isinstance(processor, Deaccumulate)


@pytest.mark.parametrize(
    ("period", "expected_hours"),
    [(6, 6), ("6h", 6), ("1d", 24), (timedelta(hours=6), 6)],
)
def test_period_is_a_whole_number_of_hours(period, expected_hours):
    assert Deaccumulate(MagicMock(), make_metadata(), period=period).period == hours(expected_hours)


@pytest.mark.parametrize("period", [0, "90m", "abc", 1.5, True, timedelta(hours=-6)])
def test_invalid_period(period):
    with pytest.raises(ValueError, match="deaccumulate period"):
        Deaccumulate(MagicMock(), make_metadata(), period=period)


PARAM_IDS = {"2t": 167, "tp": 228, "ssrd": 169}  # ECMWF table 128


def test_deaccumulate_on_a_grib_file_with_one_forecast(tmp_path):
    """A file holds one forecast, whose fields are selected by valid date and differenced within it."""
    eccodes = pytest.importorskip("eccodes")
    t0 = datetime(2023, 6, 1, 0)
    base = t0 - hours(12)
    path = tmp_path / "forecast.grib"

    with open(path, "wb") as out:
        for step, name in itertools.product(range(0, 25, 6), PARAM_IDS):
            valid = base + hours(step)
            if name in ACCUMULATIONS:
                value = ACCUMULATIONS[name] * (cumulative(valid, t0) - cumulative(base, t0))
            else:
                value = 273.0 + (valid - t0) / hours(1)
            handle = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib1")
            for key, val in {
                "Ni": 2,
                "Nj": 2,
                "latitudeOfFirstGridPointInDegrees": 1,
                "latitudeOfLastGridPointInDegrees": 0,
                "longitudeOfFirstGridPointInDegrees": 0,
                "longitudeOfLastGridPointInDegrees": 1,
                "iDirectionIncrementInDegrees": 1,
                "jDirectionIncrementInDegrees": 1,
                "dataDate": int(base.strftime("%Y%m%d")),
                "dataTime": base.hour * 100,
                "stepUnits": 1,
                "stepRange": str(step),
                "paramId": PARAM_IDS[name],
                "bitsPerValue": 24,
            }.items():
                eccodes.codes_set(handle, key, val)
            eccodes.codes_set_values(handle, np.full(4, value))
            eccodes.codes_write(handle, out)
            eccodes.codes_release(handle)

    context = SimpleNamespace(
        reference_date=t0,
        pre_processors={"test": []},
        tensor_handlers={"test": SimpleNamespace(trace=None)},
        use_grib_paramid=False,
    )
    input = create_input(
        context,
        {
            "grib": {
                "path": str(path),
                "variables": [*INSTANTANEOUS, *ACCUMULATIONS],
                "from_forecast": True,
                "pre_processors": ["deaccumulate"],
            }
        },
        make_metadata(),
    )

    # The windows ending at t0 - 6h and t0 are steps 0..6 and 6..12 of the run
    dates = [t0 - hours(6), t0]
    check_state(input.create_input_state(dates=dates), input, dates, t0)

    # The windows ending at t0 + 6h and t0 + 12h are steps 12..18 and 18..24
    dates = [t0 + hours(6), t0 + hours(12)]
    state = input.load_forcings_state(dates=dates, current_state={"latitudes": LATITUDES, "longitudes": LONGITUDES})
    check_state(state, input, dates, t0)


class TestPatchDataRequests:
    def processor(self, **kwargs) -> Deaccumulate:
        return Deaccumulate(MagicMock(), make_metadata(), **kwargs)

    def test_request_without_accumulations_is_untouched(self):
        request = {"param": ["2t"], "date": ["2024-06-01"], "time": ["0600", "1200"]}

        assert self.processor().patch_data_requests(request) == [request]

    def test_split_in_other_params_then_one_window_per_date(self):
        request = {"param": ["2t", "tp", "ssrd"], "date": ["2024-06-01"], "time": ["0600", "1200"], "levtype": "sfc"}

        requests = self.processor().patch_data_requests(request)

        assert requests == [
            {"param": ["2t"], "date": ["2024-06-01"], "time": ["0600", "1200"], "levtype": "sfc"},
            {
                "param": ["tp", "ssrd"],
                "date": ["2024-06-01"],
                "time": ["0000", "0600"],
                "levtype": "sfc",
                "_datetimes": ["2024-06-01T00:00:00", "2024-06-01T06:00:00"],
                "_window_end": "2024-06-01T06:00:00",
            },
            {
                "param": ["tp", "ssrd"],
                "date": ["2024-06-01"],
                "time": ["0600", "1200"],
                "levtype": "sfc",
                "_datetimes": ["2024-06-01T06:00:00", "2024-06-01T12:00:00"],
                "_window_end": "2024-06-01T12:00:00",
            },
        ]

    def test_only_accumulations_gives_only_windows(self):
        request = {"param": "tp", "date": "2024-06-01", "time": "0000"}

        requests = self.processor().patch_data_requests(request)

        assert requests == [
            {
                "param": "tp",
                "date": ["2024-05-31", "2024-06-01"],
                "time": ["0000", "1800"],
                "_datetimes": ["2024-05-31T18:00:00", "2024-06-01T00:00:00"],
                "_window_end": "2024-06-01T00:00:00",
            }
        ]

    def test_dates_are_the_exact_datetimes_of_a_request_with_datetimes(self):
        request = {
            "param": ["tp"],
            "date": ["2024-05-31", "2024-06-01"],
            "time": ["0000", "1800"],
            "_datetimes": ["2024-05-31T18:00:00", "2024-06-01T00:00:00"],
        }

        requests = self.processor().patch_data_requests(request)

        assert [r["_window_end"] for r in requests] == ["2024-05-31T18:00:00", "2024-06-01T00:00:00"]


class TestProcess:
    """The fields themselves, with no input around them."""

    def fields(self, runs: list[tuple[str, datetime, int, float]]) -> FieldList:
        return FieldList.from_fields(
            [
                Field.from_components(
                    values=np.full(4, value),
                    time={"base_datetime": base, "step": hours(step)},
                    parameter={"variable": name},
                )
                for name, base, step, value in runs
            ]
        )

    def run(self, runs, **kwargs) -> list[tuple[str, datetime, float]]:
        processor = Deaccumulate(MagicMock(), make_metadata(), **kwargs)
        state = processor.process({"fields": self.fields(runs)})
        return [(f.get("parameter.variable"), f.get("time.valid_datetime"), f.to_numpy()[0]) for f in state["fields"]]

    def test_difference_keeps_the_metadata_of_the_later_field(self):
        base = datetime(2024, 6, 1, 0)

        out = self.run([("tp", base, 6, 2.0), ("tp", base, 12, 5.0)])

        assert out == [("tp", base + hours(12), 3.0)]

    def test_pairs_by_run(self):
        a, b = datetime(2024, 6, 1, 0), datetime(2024, 6, 1, 6)

        # step 6 of the run `a` has the same valid time as step 0 of the run `b`: they must not be differenced
        out = self.run([("tp", a, 6, 4.0), ("tp", b, 0, 0.0), ("tp", b, 6, 1.0), ("tp", a, 0, 0.0)])

        assert sorted(out) == [("tp", a + hours(6), 4.0), ("tp", b + hours(6), 1.0)]

    def test_duplicates_by_run_and_step_are_used_once(self):
        base = datetime(2024, 6, 1, 0)
        rows = [("tp", base, 0, 0.0), ("tp", base, 6, 1.0), ("tp", base, 6, 1.0), ("tp", base, 12, 3.0)]

        out = self.run(rows)

        assert sorted(out) == [("tp", base + hours(6), 1.0), ("tp", base + hours(12), 2.0)]

    def test_fields_without_a_field_a_period_earlier_are_dropped(self):
        base = datetime(2024, 6, 1, 0)

        assert self.run([("tp", base, 0, 0.0), ("tp", base, 12, 3.0)]) == []

    def test_small_negatives_are_clipped_for_the_configured_variables(self):
        base = datetime(2024, 6, 1, 0)
        rows = [(name, base, step, value) for name in ("tp", "ssrd") for step, value in ((6, 1.0), (12, 1.0 - 1e-9))]

        assert self.run(rows) == [("tp", base + hours(12), 0.0), ("ssrd", base + hours(12), 0.0)]
        assert self.run(rows, clip_negative=["tp"])[1][2] == pytest.approx(-1e-9)
        assert self.run(rows, clip_negative=[])[0][2] == pytest.approx(-1e-9)
