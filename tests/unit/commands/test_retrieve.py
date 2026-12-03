# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Tests for the requests a full run needs, as returned by the `retrieve` command."""

import datetime
import json
from argparse import Namespace
from pathlib import Path

import pytest

from anemoi.inference.commands.retrieve import RetrieveCmd
from anemoi.inference.commands.retrieve import checkpoint_to_requests
from anemoi.inference.config.run import RunConfiguration
from anemoi.inference.inputs.ekd import RequestInput
from anemoi.inference.runner import Runner
from anemoi.inference.runners import create_runner
from anemoi.inference.testing import fake_checkpoints
from anemoi.inference.testing import files_for_tests

DATASET = "data"


class _RequestInput(RequestInput):
    """Minimal concrete request input, used to get the `from_forecast` request patching."""

    trace_name = "test-request"

    def _retrieve(self, requests, **kwargs):  # pragma: no cover - not used here
        raise NotImplementedError


def use_forecast_inputs(runner: Runner, **variables: list[str]) -> None:
    """Replace the inputs of a runner by `from_forecast` request inputs on the given variables."""
    metadata = runner.checkpoint.multi_dataset_metadata[DATASET]
    for kind, kind_variables in variables.items():
        getattr(runner, f"{kind}_inputs")[DATASET] = _RequestInput(
            runner, metadata, variables=kind_variables, from_forecast=True
        )


def requests_for(requests: list[dict], param: str) -> list[dict]:
    """The requests that include a given parameter."""
    return [r for r in requests if param in (r["param"] if isinstance(r["param"], list) else [r["param"]])]


def as_list(value) -> list:
    return value if isinstance(value, list) else [value]


def dates_of(requests: list[dict]) -> set[str]:
    """The date and time of all requests, as `YYYY-MM-DDTHHMM`."""
    return {f"{d}T{t}" for r in requests for d in as_list(r["date"]) for t in as_list(r["time"])}


def steps_of(requests: list[dict]) -> list[int]:
    return sorted({s for r in requests for s in as_list(r["step"])})


def make_atmos_runner(lead_time: str = "3d") -> Runner:
    """A forecaster with a prognostic, a constant and a dynamic forcings input (daily time step)."""
    config = RunConfiguration.load(
        files_for_tests("unit/configs/atmos.yaml"),
        overrides=dict(runner="forecaster", device="cpu", input="dummy", lead_time=lead_time),
    )
    return create_runner(config)


def make_downscaler_runner(lead_time: str) -> Runner:
    """A temporal downscaler with a window of 18 hours."""
    config = RunConfiguration(
        checkpoint="unit/checkpoints/multi-single.ckpt",
        date="2020-01-01T00",
        lead_time=lead_time,
        device="cpu",
        input="dummy",
        output="none",
        runner="temporal_downscaler",
        patch_metadata={
            "config": {"training": {"multistep_output": 2}},
            "metadata_inference": {
                "task": "temporal_downscaler",
                "data": {
                    "timesteps": {
                        "input_relative_date_indices": [0, 3],
                        "output_relative_date_indices": [1, 2],
                    }
                },
            },
        },
    )
    return create_runner(config)


@fake_checkpoints
def test_forecaster_dates_per_kind() -> None:
    runner = make_atmos_runner("3d")
    reference = datetime.datetime(2022, 1, 2)
    day = datetime.timedelta(days=1)

    assert runner.data_request_dates(DATASET, "prognostics") == [reference - day, reference]
    assert runner.data_request_dates(DATASET, "constant_forcings") == [reference]

    # The initial dates, then one date per rollout step up to the lead time
    expected = [reference + k * day for k in range(-1, 4)]
    assert runner.data_request_dates(DATASET, "dynamic_forcings") == expected
    assert runner.data_request_dates(DATASET, "boundary_forcings") == expected


@fake_checkpoints
def test_forecaster_requests_every_rollout_date_of_dynamic_forcings() -> None:
    runner = make_atmos_runner("3d")
    requests = runner.data_requests(DATASET)

    assert dates_of(requests_for(requests, "avg_tos")) == {
        f"2022-01-0{day}T0000"
        for day in range(1, 6)  # 1st (lagged), 2nd (start), then 3 rollout steps
    }
    # The prognostics are only needed at the initial dates, which is what the old output had
    assert dates_of(requests_for(requests, "2t")) == {"2022-01-01T0000", "2022-01-02T0000"}


@fake_checkpoints
def test_constants_are_requested_once() -> None:
    requests = make_atmos_runner("3d").data_requests(DATASET)

    constants = requests_for(requests, "lsm")
    assert len(constants) == 1
    assert dates_of(constants) == {"2022-01-02T0000"}
    # Constants are not repeated in the requests of the other kinds
    assert sum("lsm" in as_list(r["param"]) for r in requests) == 1


@fake_checkpoints
def test_each_input_patches_its_own_requests() -> None:
    runner = make_atmos_runner("3d")
    marks = {
        "prognostics": "2t",
        "constant_forcings": "lsm",
        "dynamic_forcings": "avg_tos",
    }
    for kind, param in marks.items():
        input = getattr(runner, f"{kind}_inputs")[DATASET]
        patch = input.patch_data_request
        input.patch_data_request = lambda request, patch=patch, kind=kind: [
            {**req, "patched_by": kind} for req in patch(request)
        ]

    requests = runner.data_requests(DATASET)

    for kind, param in marks.items():
        assert {r.get("patched_by") for r in requests_for(requests, param)} == {kind}


@fake_checkpoints
def test_include_exclude_select_variables() -> None:
    runner = make_atmos_runner("3d")

    requests = runner.data_requests(DATASET, exclude=["forcing"])
    assert requests_for(requests, "2t")
    assert not requests_for(requests, "avg_tos")
    assert not requests_for(requests, "lsm")


@fake_checkpoints
def test_inputs_without_requests_are_skipped() -> None:
    # The simple checkpoint has no dynamic forcings (an empty input), and the boundary input is not used
    config = RunConfiguration.load(
        files_for_tests("unit/configs/simple.yaml"),
        overrides=dict(runner="forecaster", device="cpu", input="dummy", lead_time="24h"),
    )
    requests = create_runner(config).data_requests(DATASET)

    assert {p for r in requests for p in as_list(r["param"])} == {"10u", "10v", "2t", "msl", "lsm", "z"}
    assert dates_of(requests_for(requests, "2t")) == {"2019-12-31T1800", "2020-01-01T0000"}


@fake_checkpoints
def test_no_reference_date_is_an_error() -> None:
    runner = make_atmos_runner()
    runner.reference_date = None

    with pytest.raises(ValueError, match="reference date"):
        runner.data_requests(DATASET)


@fake_checkpoints
def test_several_reference_dates_are_merged() -> None:
    runner = make_atmos_runner("1d")
    requests = runner.data_requests(DATASET, reference_dates=["2022-01-02", "2022-01-03"])

    assert dates_of(requests_for(requests, "avg_tos")) == {f"2022-01-0{day}T0000" for day in range(1, 5)}
    assert dates_of(requests_for(requests, "lsm")) == {"2022-01-02T0000", "2022-01-03T0000"}


@fake_checkpoints
def test_downscaler_dates() -> None:
    runner = make_downscaler_runner("54h")  # 3 windows of 18 hours
    reference = datetime.datetime(2020, 1, 1)
    window = datetime.timedelta(hours=18)

    # The lagged dates are only [0, window], but every window boundary up to the lead time is needed
    expected = [reference + k * window for k in range(4)]
    for kind in ("prognostics", "dynamic_forcings", "boundary_forcings"):
        assert runner.data_request_dates(DATASET, kind) == expected
    assert runner.data_request_dates(DATASET, "constant_forcings") == [reference]


@fake_checkpoints
def test_downscaler_requests_every_window_boundary() -> None:
    runner = make_downscaler_runner("54h")  # 3 windows of 18 hours
    use_forecast_inputs(
        runner,
        prognostics=["2t"],
        constant_forcings=["lsm"],
        dynamic_forcings=["tcw"],
    )

    requests = runner.data_requests(DATASET)

    for param in ("2t", "tcw"):
        matching = requests_for(requests, param)
        assert steps_of(matching) == [0, 18, 36, 54]
        # A single run: every step is relative to the reference date
        assert dates_of(matching) == {"2020-01-01T0000"}

    constants = requests_for(requests, "lsm")
    assert len(constants) == 1
    assert steps_of(constants) == [0]


@fake_checkpoints
def test_checkpoint_to_requests_uses_the_runner(tmp_path: Path) -> None:
    runner = make_atmos_runner("3d")

    with_runner = checkpoint_to_requests(
        runner.checkpoint, dataset_name=DATASET, date="2022-01-02", runner=runner, extra=["class=od"]
    )
    without_runner = checkpoint_to_requests(runner.checkpoint, dataset_name=DATASET, date="2022-01-02")

    assert all(r["class"] == "od" for r in with_runner)
    assert len(dates_of(requests_for(with_runner, "avg_tos"))) == 5

    # The `requests` command has no runner, and still only gives the requests of the checkpoint
    assert len(dates_of(requests_for(without_runner, "avg_tos"))) == 2

    staging = tmp_path / "dates.txt"
    staging.write_text("2022-01-02T00\n2022-01-03T00\n\n")
    staged = checkpoint_to_requests(
        runner.checkpoint, dataset_name=DATASET, date=None, staging_dates=str(staging), runner=runner
    )
    assert dates_of(requests_for(staged, "lsm")) == {"2022-01-02T0000", "2022-01-03T0000"}


def retrieve_args(output: Path, **kwargs) -> Namespace:
    args = dict(
        config=files_for_tests("unit/configs/atmos.yaml"),
        overrides=["runner=forecaster", "device=cpu", "input=dummy", "lead_time=3d"],
        defaults=None,
        date="2022-01-02",
        output=str(output),
        staging_dates=None,
        extra=None,
        use_scda=False,
        use_grib_paramid=False,
        dont_fail_for_missing_paramid=False,
        include=None,
        exclude=None,
        input_type="default-input",
        mars=False,
        target="input.grib",
        verb="retrieve",
        dataset_name=DATASET,
    )
    args.update(kwargs)
    return Namespace(**args)


@fake_checkpoints
def test_retrieve_date_option_and_config_date(tmp_path: Path) -> None:
    base = ["runner=forecaster", "device=cpu", "input=dummy", "lead_time=1d"]
    from_option = tmp_path / "option.json"
    from_config = tmp_path / "config.json"

    # `--date` goes into the config overrides, so it also wins over the date of the config
    RetrieveCmd().run(retrieve_args(from_option, date="2022-01-03", overrides=[*base, "date=2022-01-10"]))
    # Without `--date`, the date of the config is used
    RetrieveCmd().run(retrieve_args(from_config, date=None, overrides=[*base, "date=2022-01-03"]))

    requests = json.loads(from_config.read_text())
    assert requests == json.loads(from_option.read_text())
    assert dates_of(requests_for(requests, "avg_tos")) == {f"2022-01-0{day}T0000" for day in (2, 3, 4)}


@fake_checkpoints
def test_retrieve_needs_a_date_from_the_option_or_the_config(tmp_path: Path) -> None:
    args = retrieve_args(
        tmp_path / "requests.json",
        date=None,
        config={},
        overrides=["checkpoint=unit/checkpoints/atmos.ckpt", "runner=forecaster", "device=cpu", "input=dummy"],
    )
    with pytest.raises(ValueError, match="'date'"):
        RetrieveCmd().run(args)


@pytest.mark.parametrize("mars", [False, True])
@fake_checkpoints
def test_retrieve_command_output(tmp_path: Path, mars: bool) -> None:
    output = tmp_path / "requests.out"
    args = retrieve_args(output, mars=mars)

    RetrieveCmd().run(args)

    if mars:
        text = output.read_text()
        assert text.startswith("retrieve,\n")
        assert "target=input.grib" in text
        assert "param=avg_siconc/avg_tos" in text
        assert "date=2022-01-01/2022-01-02/2022-01-03/2022-01-04/2022-01-05" in text
    else:
        requests = json.loads(output.read_text())
        assert requests[0]["target"] == "input.grib"
        assert len(dates_of(requests_for(requests, "avg_tos"))) == 5
