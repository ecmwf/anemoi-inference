# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime
from typing import Any

import numpy as np
import pytest

from anemoi.inference.config.run import RunConfiguration
from anemoi.inference.runners import create_runner
from anemoi.inference.runners.spatial_downscaler import SpatialDownscalerRunner
from anemoi.inference.runners.spatial_downscaler import resolve_window
from anemoi.inference.testing import fake_checkpoints
from anemoi.inference.testing.mock_model import SimpleMockModel
from anemoi.inference.testing.mock_model import VariableOutputSetting
from anemoi.inference.types import State

CHECKPOINT = "unit/checkpoints/spatial-downscaler.ckpt"
DATE = datetime.datetime(2020, 1, 1)
HRES_VARIABLES = {"2t", "10u", "10v", "tp"}
HRES_GRID_SIZE = 40320


class DecodedOnlyMockModel(SimpleMockModel):
    """Mock model that, like the model interface, decodes only the datasets in the target template.

    TODO: remove once ``SimpleMockModel`` does this itself.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.decoded: list[set[str]] = []

    def predict_step(self, input_payload: dict, target_template: dict | None = None, **kwargs: Any) -> dict:
        self.decoded.append(set(target_template))
        all_metadata = self.metadata
        self.metadata = {dataset: all_metadata[dataset] for dataset in target_template}
        try:
            return super().predict_step(input_payload, target_template=target_template, **kwargs)
        finally:
            self.metadata = all_metadata


def _config(runner: str | dict, lead_time: str = "6h") -> RunConfiguration:
    return RunConfiguration(
        checkpoint=CHECKPOINT,
        date=DATE.isoformat(),
        lead_time=lead_time,
        device="cpu",
        input="dummy",
        output="none",
        runner=runner,
        # Dummy fields carry no units, unlike the checkpoint's lres forcings
        check_variables_compatibility={"ignore_units": True},
        # TODO: remove once the mock model's output shape follows the output offsets of task-based checkpoints
        patch_metadata={"config": {"training": {"multistep_output": 2}}},
    )


def _execute(
    monkeypatch: pytest.MonkeyPatch, config: RunConfiguration, output_mode: VariableOutputSetting
) -> tuple[SpatialDownscalerRunner, DecodedOnlyMockModel, dict[str, list[State]]]:
    runner = create_runner(config)
    model = DecodedOnlyMockModel(runner.checkpoint.multi_dataset_metadata, output_mode=output_mode)
    runner.model = model

    written: dict[str, list[State]] = {dataset: [] for dataset in runner.outputs}
    initial: list[State] = []
    for dataset, output in runner.outputs.items():
        monkeypatch.setattr(output, "write_step", lambda state, dataset=dataset: written[dataset].append(state))
        monkeypatch.setattr(output, "write_initial_state", initial.append)

    runner.execute()

    # There is no initial state: the first offset is itself a prediction
    assert not initial
    return runner, model, written


@pytest.mark.parametrize("runner_name", ["auto", "spatial_downscaler"])
@fake_checkpoints
def test_spatial_downscaler_create_runner(runner_name: str) -> None:
    runner = create_runner(_config(runner_name))

    assert isinstance(runner, SpatialDownscalerRunner)
    assert runner.window == datetime.timedelta(hours=12)


@pytest.mark.parametrize(
    "runner_name, output_mode",
    [
        pytest.param("spatial_downscaler", VariableOutputSetting.ONES, id="explicit-ones"),
        pytest.param("spatial_downscaler", VariableOutputSetting.HASH, id="explicit-hash"),
        pytest.param("auto", VariableOutputSetting.ONES, id="auto-ones"),
    ],
)
@fake_checkpoints
def test_spatial_downscaler_execute_writes_hres(
    monkeypatch: pytest.MonkeyPatch,
    runner_name: str,
    output_mode: VariableOutputSetting,
) -> None:
    _, model, written = _execute(monkeypatch, _config(runner_name), output_mode)

    # Only the high-resolution dataset is decoded and written, at both output offsets of the window
    assert model.decoded == [{"hres"}]
    assert not written.get("lres")
    hres_states = written["hres"]
    assert [state["date"] for state in hres_states] == [DATE, DATE + datetime.timedelta(hours=6)]

    for state in hres_states:
        assert set(state["fields"]) == HRES_VARIABLES
        for name, values in state["fields"].items():
            assert values.shape == (HRES_GRID_SIZE,), name
            assert np.all(np.isfinite(values)), name
            if output_mode == VariableOutputSetting.ONES:
                assert np.all(values == 1.0), name

    if output_mode == VariableOutputSetting.HASH:
        first = {name: values[0] for name, values in hres_states[0]["fields"].items()}
        assert len(set(first.values())) == len(HRES_VARIABLES)


@pytest.mark.parametrize(
    "lead_time, window, expected_hours",
    [
        pytest.param("12h", None, [0, 6], id="valid-time-of-skipped-call"),
        pytest.param("24h", None, [0, 6, 12, 18], id="continuous"),
        pytest.param("48h", "24h", [0, 6, 24, 30], id="gaps"),
        pytest.param("30h", "24h", [0, 6, 24, 30], id="last-valid-time-at-lead-time"),
        pytest.param("27h", "24h", [0, 6, 24], id="drop-after-lead-time"),
    ],
)
@fake_checkpoints
def test_spatial_downscaler_execute_timeline(
    monkeypatch: pytest.MonkeyPatch, lead_time: str, window: str | None, expected_hours: list[int]
) -> None:
    runner_config = {"spatial_downscaler": {"window": window}} if window else "spatial_downscaler"
    runner, model, written = _execute(monkeypatch, _config(runner_config, lead_time), VariableOutputSetting.ONES)

    expected_dates = [DATE + datetime.timedelta(hours=h) for h in expected_hours]
    assert [state["date"] for state in written["hres"]] == expected_dates
    assert [state["step"] for state in written["hres"]] == [date - DATE for date in expected_dates]
    assert runner.valid_dates() == expected_dates
    assert len(model.decoded) == runner.number_of_calls()


@pytest.mark.parametrize(
    "offsets, configured, expected",
    [
        pytest.param([0, 6], None, 12, id="default-span"),
        pytest.param([0, 3], None, 6, id="default-span-3h"),
        pytest.param([0, 6, 12], "36h", 36, id="configured"),
        pytest.param([0], "5h", 5, id="single-offset"),
    ],
)
def test_resolve_window(offsets: list[int], configured: str | None, expected: int) -> None:
    offsets_td = [datetime.timedelta(hours=h) for h in offsets]

    assert resolve_window(offsets_td, configured) == datetime.timedelta(hours=expected)


@pytest.mark.parametrize(
    "offsets, configured",
    [
        pytest.param([0], None, id="single-offset-without-window"),
        pytest.param([0, 6], "0h", id="not-positive"),
        pytest.param([0, 6], "6h", id="shorter-than-span"),
        pytest.param([0, 6], "15h", id="not-multiple-of-spacing"),
        pytest.param([0, 6, 18], None, id="uneven-offsets"),
        pytest.param([6, 0], None, id="decreasing-offsets"),
    ],
)
def test_resolve_window_invalid(offsets: list[int], configured: str | None) -> None:
    with pytest.raises(ValueError):
        resolve_window([datetime.timedelta(hours=h) for h in offsets], configured)
