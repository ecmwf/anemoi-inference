# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from anemoi.inference.config.run import RunConfiguration
from anemoi.inference.inputs.dummy import DummyInput
from anemoi.inference.runners import create_runner
from anemoi.inference.runners.temporal_downscaler import TemporalDownscalerMultiOutRunner, WindowBoundaryOverlap
from anemoi.inference.testing import fake_checkpoints, float_hash
from anemoi.inference.testing.mock_model import SimpleMockModel, VariableOutputSetting
from anemoi.inference.types import State


@pytest.mark.parametrize(
    "target_explicit_times",
    [
        pytest.param([1, 2, 3, 4, 5, 6], id="right-boundary"),
        pytest.param([1, 2, 3, 4, 5], id="no-boundary"),
        pytest.param([0, 1, 2, 3, 4, 5], id="left-boundary"),
    ],
)
def test_temporal_downscaler_stepper_target_steps(target_explicit_times: list[int]) -> None:
    runner = object.__new__(TemporalDownscalerMultiOutRunner)
    runner._checkpoint = SimpleNamespace(input_explicit_times=[0, 6], target_explicit_times=target_explicit_times)
    runner.temporal_downscaling_window = datetime.timedelta(hours=6)
    start = datetime.datetime(2017, 1, 9, 6)

    expected_steps = [datetime.timedelta(hours=t) for t in target_explicit_times]
    assert list(runner.temporal_downscaler_stepper(start)) == [(step, start + step) for step in expected_steps]


@pytest.mark.parametrize(
    "write_initial_state, fill_timeline_with_input, expected_hours",
    [
        pytest.param(False, False, [6, 12, 24, 30], id="no-initial-state"),
        pytest.param(True, False, [0, 6, 12, 24, 30], id="initial-state"),
        pytest.param(False, True, [6, 12, 18, 24, 30], id="fill-no-initial-state"),
        pytest.param(True, True, [0, 6, 12, 18, 24, 30], id="fill-initial-state"),
    ],
)
@fake_checkpoints
def test_temporal_downscaler_execute_multiple_windows(
    monkeypatch: pytest.MonkeyPatch,
    write_initial_state: bool,
    fill_timeline_with_input: bool,
    expected_hours: list[int],
) -> None:
    # 18h window of 6h data with no boundary predicted, run over two windows
    config = RunConfiguration(
        checkpoint="unit/checkpoints/multi-single.ckpt",
        date="2020-01-01",
        lead_time="36h",
        device="cpu",
        input="dummy",
        output="none",
        write_initial_state=write_initial_state,
        runner={"temporal_downscaler": {"fill_timeline_with_input": fill_timeline_with_input}},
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
    # Dummy fields are analyses, so they cannot be selected as forecast steps from one reference date
    create_input_state = DummyInput.create_input_state

    def create_analysis_input_state(self: DummyInput, *, select_reference_date: bool = False, **kwargs) -> State:
        return create_input_state(self, **kwargs)

    monkeypatch.setattr(DummyInput, "create_input_state", create_analysis_input_state)

    runner = create_runner(config)
    # The fake checkpoint's model is built from the unpatched metadata, so has a single output step
    runner.model = SimpleMockModel(runner.checkpoint.multi_dataset_metadata, output_mode=VariableOutputSetting.ONES)

    written: list[datetime.timedelta] = []

    def record(state: State) -> None:
        written.append(state["step"])

    for output in runner.outputs.values():
        monkeypatch.setattr(output, "write_step", record)

    runner.execute()

    assert written == [datetime.timedelta(hours=h) for h in expected_hours]


@pytest.mark.parametrize(
    "config, expected",
    [
        pytest.param(None, {"2t": "prediction", "tp": "prediction"}, id="default"),
        pytest.param("input", {"2t": "input", "tp": "input"}, id="string"),
        pytest.param({"default": "input"}, {"2t": "input", "tp": "input"}, id="mapping"),
        pytest.param(
            {"default": "input", "overrides": {"tp": "prediction", "t_*": "prediction"}},
            {"2t": "input", "tp": "prediction", "t_500": "prediction"},
            id="overrides",
        ),
        pytest.param({"overrides": {"2t": "input"}}, {"2t": "input", "2d": "prediction"}, id="override-only"),
    ],
)
def test_window_boundary_overlap_source(config, expected: dict[str, str]) -> None:
    overlap = WindowBoundaryOverlap(config)
    assert {v: overlap.source(v) for v in expected} == expected


@pytest.mark.parametrize(
    "config",
    [
        pytest.param("forecaster", id="bad-string"),
        pytest.param({"default": "first"}, id="bad-default"),
        pytest.param({"default": "input", "overrides": {"tp": "last"}}, id="bad-override"),
        pytest.param({"default": "input", "override": {"tp": "prediction"}}, id="unknown-key"),
        pytest.param({"overrides": ["tp"]}, id="overrides-not-mapping"),
        pytest.param(["input"], id="not-mapping"),
    ],
)
def test_window_boundary_overlap_invalid(config) -> None:
    with pytest.raises(ValueError):
        WindowBoundaryOverlap(config)


def test_window_boundary_overlap_input_variables() -> None:
    outputs = ["2t", "t_500", "tp", "cp"]
    inputs = {"2t", "t_500", "lsm"}

    # Diagnostics (not model inputs) always keep the prediction
    assert WindowBoundaryOverlap("input").input_variables(outputs, inputs) == ["2t", "t_500"]
    assert WindowBoundaryOverlap("prediction").input_variables(outputs, inputs) == []
    overlap = WindowBoundaryOverlap({"default": "input", "overrides": {"t_*": "prediction"}})
    assert overlap.input_variables(outputs, inputs) == ["2t"]

    # Asking for the input value of a variable that is not an input is an error
    with pytest.raises(ValueError, match="not model inputs"):
        WindowBoundaryOverlap({"overrides": {"tp": "input"}}).input_variables(outputs, inputs)
    with pytest.raises(ValueError, match=r"overrides\.\*.*\['tp', 'cp'\]"):
        WindowBoundaryOverlap({"overrides": {"*": "input"}}).input_variables(outputs, inputs)

    # Only a variable's first matching override applies: diagnostics routed to `prediction` first
    # are not checked against a later catch-all `input` pattern
    overlap = WindowBoundaryOverlap({"overrides": {"tp": "prediction", "cp": "prediction", "*": "input"}})
    assert overlap.input_variables(outputs, inputs) == ["2t", "t_500"]
    with pytest.raises(ValueError, match=r"overrides\.\*.*\['cp'\]"):
        WindowBoundaryOverlap({"overrides": {"tp": "prediction", "*": "input"}}).input_variables(outputs, inputs)


HOUR = datetime.timedelta(hours=1)
REFERENCE_DATE = datetime.datetime(2020, 1, 1)
DIAGNOSTICS = {"tp", "cp"}


def _run_downscaler(
    monkeypatch: pytest.MonkeyPatch,
    output_relative_date_indices: list[int],
    runner_options: dict,
) -> dict[datetime.timedelta, dict[str, np.ndarray]]:
    """Run the downscaler over two 18h windows of 6h data (inputs at [0, 3]), recording the written fields."""
    config = RunConfiguration(
        checkpoint="unit/checkpoints/multi-single.ckpt",
        date=REFERENCE_DATE.isoformat(),
        lead_time="36h",
        device="cpu",
        input="dummy",
        output="none",
        write_initial_state=False,
        runner={"temporal_downscaler": runner_options},
        patch_metadata={
            "config": {"training": {"multistep_output": len(output_relative_date_indices)}},
            "metadata_inference": {
                "task": "temporal_downscaler",
                "data": {
                    "timesteps": {
                        "input_relative_date_indices": [0, 3],
                        "output_relative_date_indices": output_relative_date_indices,
                    }
                },
            },
        },
    )
    create_input_state = DummyInput.create_input_state

    def create_analysis_input_state(self: DummyInput, *, select_reference_date: bool = False, **kwargs) -> State:
        return create_input_state(self, **kwargs)

    monkeypatch.setattr(DummyInput, "create_input_state", create_analysis_input_state)

    runner = create_runner(config)
    runner.model = SimpleMockModel(runner.checkpoint.multi_dataset_metadata, output_mode=VariableOutputSetting.ONES)

    written: dict[datetime.timedelta, dict[str, np.ndarray]] = {}

    def record(state: State) -> None:
        written[state["step"]] = {name: np.array(values) for name, values in state["fields"].items()}

    for output in runner.outputs.values():
        monkeypatch.setattr(output, "write_step", record)

    runner.execute()
    return written


def _is_prediction(values: np.ndarray) -> bool:
    # The mock model predicts ones everywhere
    return bool(np.all(values == 1))


def _is_input(name: str, step: datetime.timedelta, values: np.ndarray) -> bool:
    # The dummy input is constant in space, with a value hashed from the variable name and valid date
    return bool(np.allclose(values, float_hash(name, REFERENCE_DATE + step)))


@pytest.mark.parametrize(
    "window_boundary_overlap, input_variable",
    [
        pytest.param(None, lambda name: False, id="default-prediction"),
        pytest.param("prediction", lambda name: False, id="prediction"),
        pytest.param("input", lambda name: name not in DIAGNOSTICS, id="input"),
        pytest.param(
            {"default": "input", "overrides": {"tp": "prediction", "t_*": "prediction"}},
            lambda name: name not in DIAGNOSTICS and not name.startswith("t_"),
            id="input-with-overrides",
        ),
        pytest.param(
            {"overrides": {"2t": "input", "msl": "input"}},
            lambda name: name in ("2t", "msl"),
            id="prediction-with-overrides",
        ),
    ],
)
@fake_checkpoints
def test_temporal_downscaler_window_boundary_overlap_right_boundary(
    monkeypatch: pytest.MonkeyPatch,
    window_boundary_overlap,
    input_variable,
) -> None:
    options = {} if window_boundary_overlap is None else {"window_boundary_overlap": window_boundary_overlap}
    written = _run_downscaler(monkeypatch, [1, 2, 3], options)

    assert list(written) == [h * HOUR for h in (6, 12, 18, 24, 30, 36)]
    for step, fields in written.items():
        boundary = step in (18 * HOUR, 36 * HOUR)
        assert DIAGNOSTICS <= set(fields)
        for name, values in fields.items():
            if boundary and input_variable(name):
                assert _is_input(name, step, values), (step, name)
            else:
                assert _is_prediction(values), (step, name)


@fake_checkpoints
def test_temporal_downscaler_window_boundary_overlap_left_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    written = _run_downscaler(monkeypatch, [0, 1, 2], {"window_boundary_overlap": "input"})

    assert list(written) == [h * HOUR for h in (0, 6, 12, 18, 24, 30)]
    for step, fields in written.items():
        boundary = step in (0 * HOUR, 18 * HOUR)
        for name, values in fields.items():
            if boundary and name not in DIAGNOSTICS:
                assert _is_input(name, step, values), (step, name)
            else:
                assert _is_prediction(values), (step, name)


@fake_checkpoints
def test_temporal_downscaler_window_boundary_overlap_no_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    # Without a predicted boundary there is no overlap, so the option has no effect
    written = _run_downscaler(monkeypatch, [1, 2], {"window_boundary_overlap": "input"})

    assert list(written) == [h * HOUR for h in (6, 12, 24, 30)]
    for fields in written.values():
        assert all(_is_prediction(values) for values in fields.values())


@fake_checkpoints
def test_temporal_downscaler_window_boundary_overlap_diagnostic_input_is_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="not model inputs"):
        _run_downscaler(monkeypatch, [1, 2, 3], {"window_boundary_overlap": {"overrides": {"tp": "input"}}})
