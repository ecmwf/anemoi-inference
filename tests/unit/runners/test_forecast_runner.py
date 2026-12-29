# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime

import numpy as np
import pytest

from anemoi.inference.config.run import RunConfiguration
from anemoi.inference.output import Output
from anemoi.inference.runners import create_runner
from anemoi.inference.testing import fake_checkpoints, files_for_tests


@pytest.mark.parametrize("config_name", ["simple", "mwd", "atmos", "ocean"])
@fake_checkpoints
def test_forecaster_runner_execute_fake_checkpoint(config_name: str) -> None:
    config = RunConfiguration.load(
        files_for_tests(f"unit/configs/{config_name}.yaml"),
        overrides=dict(runner="forecaster", device="cpu", input="dummy"),
    )
    runner = create_runner(config)
    runner.execute()


def _snapshot(state):
    return {**state, "fields": {name: np.array(values) for name, values in state["fields"].items()}}


class _Recorder(Output):
    """Records the calls `execute` makes to an output."""

    def __init__(self, context, metadata, events):
        super().__init__(context, metadata)
        self.events = events

    def open(self, state):
        self.events.append(("open", None))

    def write_initial_state(self, state):
        self.events.append(("write", _snapshot(state)))

    def write_state(self, state):
        self.events.append(("write", _snapshot(state)))

    def write_step(self, state):
        pass

    def close(self):
        self.events.append(("close", None))


@pytest.mark.parametrize("config_name", ["simple", "mwd", "atmos", "ocean"])
@fake_checkpoints
def test_processed_states_yield_what_execute_writes(config_name: str) -> None:
    config = RunConfiguration.load(
        files_for_tests(f"unit/configs/{config_name}.yaml"),
        overrides=dict(runner="forecaster", device="cpu", input="dummy"),
    )

    runner = create_runner(config)
    events = []
    runner.outputs = {dataset: _Recorder(runner, output.metadata, events) for dataset, output in runner.outputs.items()}
    runner.input_states_hook = lambda states: events.append(("hook", None))
    runner.complete_forecast_hook = lambda: events.append(("complete", None))
    predict_step = runner.predict_step
    runner.predict_step = lambda *args, **kwargs: events.append(("model", None)) or predict_step(*args, **kwargs)
    runner.execute()

    kinds = [kind for kind, _ in events]
    assert kinds[:4] == ["hook", "open", "write", "model"]
    assert kinds[-2:] == ["complete", "close"]
    written = [state for kind, state in events if kind == "write"]
    assert written[0]["step"] == datetime.timedelta(0)

    runner = create_runner(config)
    input_states, initial_states = runner.create_input_states()
    states = runner.processed_states(
        input_states=input_states, initial_states=initial_states, lead_time=config.lead_time
    )
    yielded = [_snapshot(state) for step in states for state in step.values()]
    assert len(yielded) == len(written)
    for got, expected in zip(yielded, written):
        assert got.keys() == expected.keys()
        assert (got["date"], got["step"]) == (expected["date"], expected["step"])
        assert got["fields"].keys() == expected["fields"].keys()
        for name, values in got["fields"].items():
            np.testing.assert_array_equal(values, expected["fields"][name])

    runner = create_runner(config)
    completed = []
    runner.complete_forecast_hook = lambda: completed.append(True)
    input_states, initial_states = runner.create_input_states()
    states = runner.processed_states(
        input_states=input_states, initial_states=initial_states, lead_time=config.lead_time
    )
    next(states)
    next(states)
    states.close()
    assert completed == [True]


class _FailingRecorder(_Recorder):
    def write_state(self, state):
        raise RuntimeError("write_state failed")


@fake_checkpoints
def test_execute_completes_forecast_before_output_error_propagates() -> None:
    config = RunConfiguration.load(
        files_for_tests("unit/configs/simple.yaml"),
        overrides=dict(runner="forecaster", device="cpu", input="dummy"),
    )

    runner = create_runner(config)
    events = []
    runner.outputs = {
        dataset: _FailingRecorder(runner, output.metadata, events) for dataset, output in runner.outputs.items()
    }
    runner.complete_forecast_hook = lambda: events.append(("complete", None))
    try:
        runner.execute()
    except RuntimeError:
        events.append(("caught", None))

    assert [kind for kind, _ in events][-2:] == ["complete", "caught"]
