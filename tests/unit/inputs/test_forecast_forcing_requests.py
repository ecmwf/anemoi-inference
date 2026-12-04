# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The final MARS requests of forcings taken from IFS forecasts, for an ocean model with accumulated forcings.

The model has a time step of 6h and the input dates ``[t0 - 6h, t0]``. Its atmospheric forcings come from a
``mars`` dynamic forcings input with ``type: fc`` and the ``deaccumulate`` pre-processor. Nothing is retrieved:
the call to MARS is replaced by a capture of the requests, after all the overrides of the input.
"""

import json
from datetime import datetime
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import earthkit.data as ekd
import pytest

from anemoi.inference.config.run import RunConfiguration
from anemoi.inference.inputs.mars import MarsInput
from anemoi.inference.inputs.split import SplitInput
from anemoi.inference.runners import create_runner
from anemoi.inference.testing import fake_checkpoints

DATASET = "data"
T0 = datetime(2023, 6, 1, 0)
LEAD_TIME = 240
INSTANTANEOUS = ("10u", "10v", "2d", "2t", "msl")
ACCUMULATIONS = ("sf", "ssrd", "strd", "tp")


def hours(n: int) -> timedelta:
    return timedelta(hours=n)


def variable(param: str, **keys) -> dict:
    return {
        "mars": {"class": "ea", "levtype": "sfc", "param": param, "step": 0, "stream": "oper", "type": "an", **keys}
    }


def accumulation(param: str) -> dict:
    return {
        "mars": {"class": "ea", "levtype": "sfc", "param": param, "step": 6, "stream": "oper", "type": "fc"},
        "period": [0, 6],
        "process": "accumulation",
    }


def ocean_metadata() -> dict:
    """The metadata of a checkpoint like the DestinE surface ocean model: ocean fields forced by the atmosphere."""
    prognostics = ["avg_sos", "avg_tos"]
    computed = ["cos_latitude", "cos_julian_day"]
    forcings = [*computed, "lsm", *INSTANTANEOUS, *ACCUMULATIONS]
    variables = [*prognostics, *forcings]
    index = {name: i for i, name in enumerate(variables)}

    variables_metadata = {
        "cos_latitude": {"computed_forcing": True, "constant_in_time": True},
        "cos_julian_day": {"computed_forcing": True, "constant_in_time": False},
        "lsm": {"constant_in_time": True, **variable("lsm")},
        **{name: variable(name) for name in INSTANTANEOUS},
        **{name: accumulation(name) for name in ACCUMULATIONS},
        **{
            name: {
                "mars": {
                    "class": "o6",
                    "levtype": "o2d",
                    "number": 0,
                    "param": name,
                    "step": "0-1",
                    "stream": "ocda",
                    "type": "tpa",
                },
                "period": [0, 1],
                "process": "average",
            }
            for name in prognostics
        },
    }

    def indices(names: list[str]) -> list[int]:
        return [index[name] for name in names]

    data = {
        "input": {
            "full": indices(variables),
            "forcing": indices(forcings),
            "diagnostic": [],
            "prognostic": indices(prognostics),
        },
        "output": {"full": indices(prognostics), "diagnostic": [], "prognostic": indices(prognostics), "forcing": []},
    }
    return {
        "config": {
            "data": {"timestep": "6h", "forcing": forcings, "diagnostic": None},
            "training": {"multistep_input": 2, "precision": "16-mixed"},
        },
        "data_indices": {"data": data, "model": data},
        "dataset": {
            "shape": [100, len(variables), 1, 40320],
            "variables": variables,
            "variables_metadata": variables_metadata,
            "data_request": {"grid": "N320", "area": [90, 0, -90, 360]},
        },
    }


@pytest.fixture
def forcings_input(tmp_path: Path) -> MarsInput:
    """The dynamic forcings input of a runner configured as in `.ecmwf-multi-agents/notes/surface-ocean-forecast.yaml`."""
    checkpoint = tmp_path / "ocean.ckpt"
    (tmp_path / "ocean.json").write_text(json.dumps(ocean_metadata()))

    config = RunConfiguration(
        checkpoint=str(checkpoint),
        date=T0.isoformat(),
        lead_time=f"{LEAD_TIME}h",
        device="cpu",
        runner="forecaster",
        input="dummy",
        output="none",
        dynamic_forcings={
            "mars": {
                "class": "od",
                "type": "fc",
                "stream": "oper",
                "pre_processors": ["deaccumulate"],
            }
        },
    )

    @fake_checkpoints
    def create() -> MarsInput:
        return create_runner(config).dynamic_forcings_inputs[DATASET]

    return create()


@pytest.fixture
def captured() -> list[dict]:
    """The requests sent to MARS: the retrieval is replaced by a capture, and gives no fields."""
    requests: list[dict] = []
    from_source = ekd.from_source

    def capture(name: str, *args, **kwargs):
        if name == "mars":
            requests.append(json.loads(json.dumps(args[0])))
            return from_source("empty")
        return from_source(name, *args, **kwargs)

    with patch("earthkit.data.from_source", capture):
        yield requests


def as_list(value) -> list:
    return list(value) if isinstance(value, (list, tuple)) else [value]


def summary(requests: list[dict]) -> set[tuple]:
    """The runs and steps of the requests: (class, type, run date, run time, steps, params)."""
    result = set()
    for request in requests:
        dates, times = as_list(request["date"]), as_list(request["time"])
        assert len(dates) == len(times) == 1, request  # one run per request
        steps = tuple(sorted(as_list(request["step"])))
        params = tuple(sorted(as_list(request["param"])))
        result.add((request["class"], request["type"], dates[0], times[0], steps, params))
    return result


def expected(run: datetime, steps: tuple[int, ...], params: tuple[str, ...]) -> tuple:
    return ("od", "fc", run.strftime("%Y-%m-%d"), run.strftime("%H%M"), steps, tuple(sorted(params)))


def test_input_is_a_mars_forecast_input(forcings_input: MarsInput) -> None:
    assert isinstance(forcings_input, MarsInput)
    assert forcings_input.from_forecast
    assert sorted(forcings_input.variables) == sorted([*INSTANTANEOUS, *ACCUMULATIONS])
    assert [type(p).__name__ for p in forcings_input.pre_processors] == ["Deaccumulate"]


def test_initial_dates(forcings_input: MarsInput, captured: list[dict]) -> None:
    forcings_input.retrieve(forcings_input.variables, dates=[T0 - hours(6), T0])

    assert summary(captured) == {
        # Instantaneous: step 0 of the run started at each date
        expected(T0 - hours(6), (0,), INSTANTANEOUS),
        expected(T0, (0,), INSTANTANEOUS),
        # The window ending at t0 - 6h, from the run started at t0 - 12h, and the one ending at t0 from the run
        # started at t0 - 6h
        expected(T0 - hours(12), (0, 6), ACCUMULATIONS),
        expected(T0 - hours(6), (0, 6), ACCUMULATIONS),
    }
    assert len(captured) == 4


@pytest.mark.parametrize("rollout_step", [1, 40])
def test_rollout_dates(forcings_input: MarsInput, captured: list[dict], rollout_step: int) -> None:
    step = 6 * rollout_step

    forcings_input.retrieve(forcings_input.variables, dates=[T0 + hours(step)])

    assert summary(captured) == {
        expected(T0, (step,), INSTANTANEOUS),
        expected(T0, (step - 6, step), ACCUMULATIONS),
    }
    assert len(captured) == 2


def test_no_negative_steps_and_no_extra_datetimes(forcings_input: MarsInput, captured: list[dict]) -> None:
    forcings_input.retrieve(forcings_input.variables, dates=[T0 - hours(6), T0])
    forcings_input.retrieve(forcings_input.variables, dates=[T0 + hours(6)])
    forcings_input.retrieve(forcings_input.variables, dates=[T0 + hours(12)])

    runs = {
        (to_run(request), step)
        for request in captured
        for step in as_list(request["step"])
        if set(as_list(request["param"])) & set(ACCUMULATIONS)
    }
    assert all(step >= 0 for request in captured for step in as_list(request["step"]))
    assert not any(k.startswith("_") for request in captured for k in request)
    # Every field asked for is valid at a date that is needed: the dates, and the start of the windows
    valid = {run + hours(step) for run, step in runs}
    assert valid == {T0 - hours(h) for h in (12, 6, 0)} | {T0 + hours(h) for h in (0, 6, 12)}


def canonical(requests: list[dict]) -> list[str]:
    return sorted(json.dumps(r, sort_keys=True) for r in requests)


def sent_as(requests: list[dict]) -> list[dict]:
    """The requests as sent: the only difference from the listed ones is oper becoming scda at 06 and 18 UTC."""
    scda = {"stream": "scda"}
    return [{**r, **scda} if r["stream"] == "oper" and r["time"] in ("0600", "1800") else r for r in requests]


def test_listed_requests_are_the_requests_of_a_real_retrieval(forcings_input: MarsInput, captured: list[dict]) -> None:
    """What `retrieve` lists (the input patches its requests) is what a retrieval sends to MARS."""
    dates = forcings_input.context.data_request_dates(DATASET, "dynamic_forcings")
    metadata = forcings_input.metadata

    listed = metadata.mars_requests(
        dates=dates, variables=forcings_input.variables, patch_request=forcings_input.patch_data_request
    )
    forcings_input.retrieve(forcings_input.variables, dates=dates)

    # The settings of the input, not the class=ea of the checkpoint
    assert {(r["class"], r["type"], r["stream"], r["expver"]) for r in listed} == {("od", "fc", "oper", "0001")}
    assert {(r["grid"], tuple(r["area"])) for r in listed} == {("N320", (90, 0, -90, 360))}
    assert canonical(sent_as(listed)) == canonical(captured)


def test_runner_requests_have_the_settings_of_the_input(forcings_input: MarsInput, captured: list[dict]) -> None:
    runner = forcings_input.context
    dates = runner.data_request_dates(DATASET, "dynamic_forcings")

    forcings_input.retrieve(forcings_input.variables, dates=dates)
    requests = runner.data_requests(DATASET, include=["forcing"], exclude=["constant", "computed"])

    assert requests
    assert canonical(sent_as(requests)) == canonical(captured)


def to_run(request: dict) -> datetime:
    (date,), (time,) = as_list(request["date"]), as_list(request["time"])
    return datetime.strptime(f"{date}{time}", "%Y-%m-%d%H%M")


def steps_by_run(requests: list[dict]) -> dict[tuple, set[int]]:
    """The steps asked for each (run, params)."""
    result: dict[tuple, set[int]] = {}
    for request in requests:
        group = (to_run(request), tuple(sorted(as_list(request["param"]))))
        result.setdefault(group, set()).update(as_list(request["step"]))
    return result


def test_full_run(forcings_input: MarsInput, captured: list[dict]) -> None:
    """The dates a run needs, as `retrieve` lists them: initial dates, then every rollout step to the lead time."""
    runner = forcings_input.context
    dates = runner.data_request_dates(DATASET, "dynamic_forcings")
    assert dates == [T0 + hours(h) for h in range(-6, LEAD_TIME + 1, 6)]

    forcings_input.retrieve(forcings_input.variables, dates=dates)

    all_steps = set(range(0, LEAD_TIME + 1, 6))
    assert steps_by_run(captured) == {
        (T0 - hours(6), INSTANTANEOUS): {0},
        (T0 - hours(6), ACCUMULATIONS): {0, 6},
        (T0 - hours(12), ACCUMULATIONS): {0, 6},
        (T0, INSTANTANEOUS): all_steps,
        (T0, ACCUMULATIONS): all_steps,
    }
    assert all(r["class"] == "od" and r["type"] == "fc" for r in captured)
    # Nothing is asked twice
    assert len({json.dumps(r, sort_keys=True) for r in captured}) == len(captured)


def test_split_forcings_children_with_different_params(tmp_path: Path) -> None:
    """A split input whose children provide different params: each child only gets its own."""
    mars = {"class": "od", "type": "fc", "stream": "oper"}
    config = RunConfiguration(
        checkpoint=str(tmp_path / "ocean.ckpt"),
        date=T0.isoformat(),
        lead_time="12h",
        device="cpu",
        runner="forecaster",
        input="dummy",
        output="none",
        dynamic_forcings={
            "split": [
                {"source": {"mars": {**mars, "pre_processors": ["deaccumulate"]}}, "variables": list(ACCUMULATIONS)},
                {"default": True, "source": {"mars": mars}},
            ]
        },
    )
    (tmp_path / "ocean.json").write_text(json.dumps(ocean_metadata()))

    @fake_checkpoints
    def create():
        return create_runner(config)

    runner = create()
    forcings_input = runner.dynamic_forcings_inputs[DATASET]
    assert isinstance(forcings_input, SplitInput)

    requests = runner.data_requests(DATASET, include=["forcing"], exclude=["constant", "computed"])

    # The same fields as with the unsplit input: the accumulations are windows, the rest is instantaneous
    assert steps_by_run(requests) == {
        (T0 - hours(6), INSTANTANEOUS): {0},
        (T0 - hours(6), ACCUMULATIONS): {0, 6},
        (T0 - hours(12), ACCUMULATIONS): {0, 6},
        (T0, INSTANTANEOUS): {0, 6, 12},
        (T0, ACCUMULATIONS): {0, 6, 12},
    }
