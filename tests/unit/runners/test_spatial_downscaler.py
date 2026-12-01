# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime
import logging
from typing import Any

import numpy as np
import pytest

from anemoi.inference.config.run import RunConfiguration
from anemoi.inference.outputs.none import NoneOutput
from anemoi.inference.runners import create_runner
from anemoi.inference.runners.spatial_downscaler import SpatialDownscalerRunner
from anemoi.inference.runners.spatial_downscaler import resolve_window
from anemoi.inference.testing import fake_checkpoints
from anemoi.inference.testing import float_hash
from anemoi.inference.testing.mock_model import SimpleMockModel
from anemoi.inference.testing.mock_model import VariableOutputSetting
from anemoi.inference.types import State

# `lres` (o48) is input only, `hres` (o96) reads forcings and writes diagnostics, at offsets [0h, 6h]
CHECKPOINT = "unit/checkpoints/spatial-downscaler.ckpt"
DATE = datetime.datetime(2020, 1, 1)


def hours(*values: float) -> list[datetime.timedelta]:
    return [datetime.timedelta(hours=value) for value in values]


def single_offset_patch() -> dict:
    timesteps = {
        "relative_date_indices_training": [0, 0],
        "input_relative_date_indices": [0],
        "output_relative_date_indices": [0],
        "input_offsets": ["0h"],
        "output_offsets": ["0h"],
    }
    return {"metadata_inference": {dataset: {"timesteps": timesteps} for dataset in ("lres", "hres")}}


def make_runner(**kwargs: Any) -> SpatialDownscalerRunner:
    config = RunConfiguration(
        checkpoint=CHECKPOINT,
        date=DATE,
        device="cpu",
        input="dummy",
        # dummy fields are dimensionless
        check_variables_compatibility={"ignore_units": True},
        **{"runner": "auto", "output": "printer", **kwargs},
    )
    runner = create_runner(config)
    # The fake checkpoint's model is built from the unpatched metadata
    runner.model = SimpleMockModel(runner.checkpoint.multi_dataset_metadata, output_mode=VariableOutputSetting.HASH)
    return runner


def record_written(runner: SpatialDownscalerRunner, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, State]]:
    written: list[tuple[str, State]] = []
    for dataset, output in runner.outputs.items():
        # The forecast loop updates the same state in place, so keep a copy
        monkeypatch.setattr(output, "write_step", lambda state, dataset=dataset: written.append((dataset, dict(state))))
    return written


@pytest.mark.parametrize(
    "offsets, configured, expected",
    [
        pytest.param(hours(0, 6), None, hours(12)[0], id="default-tiles-the-trained-span"),
        pytest.param(hours(0, 6), "24h", hours(24)[0], id="configured"),
        pytest.param(hours(0), "1h", hours(1)[0], id="single-snapshot-configured"),
    ],
)
def test_resolve_window(
    offsets: list[datetime.timedelta], configured: str | None, expected: datetime.timedelta
) -> None:
    assert resolve_window(offsets, configured) == expected


@pytest.mark.parametrize(
    "offsets, configured, match",
    [
        pytest.param(hours(0), None, "single snapshot", id="single-snapshot-needs-a-window"),
        pytest.param(hours(0, 6), "6h", "same valid time twice", id="overlapping-windows"),
        pytest.param(hours(0, 6), "0h", "must be positive", id="zero"),
        pytest.param(hours(0, 6, 18), None, "not evenly spaced", id="uneven-offsets"),
    ],
)
def test_resolve_window_rejects(offsets: list[datetime.timedelta], configured: str | None, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        resolve_window(offsets, configured)


def test_resolve_window_warns_when_not_a_multiple_of_the_spacing(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        assert resolve_window(hours(0, 6), "15h") == hours(15)[0]
    assert "not a multiple" in caplog.text


@fake_checkpoints
def test_auto_selects_the_spatial_downscaler() -> None:
    runner = make_runner()

    assert isinstance(runner, SpatialDownscalerRunner)
    assert runner.window == hours(12)[0]


@pytest.mark.parametrize(
    "kwargs, expected_hours",
    [
        pytest.param({"lead_time": "24h"}, [0, 6, 12, 18], id="two-snapshots"),
        pytest.param({"lead_time": "18h"}, [0, 6, 12, 18], id="lead-time-inside-the-last-window"),
        pytest.param({"lead_time": "12h"}, [0, 6], id="lead-time-at-the-end-of-a-window"),
        pytest.param(
            {"lead_time": "24h", "runner": {"spatial_downscaler": {"window": "24h"}}},
            [0, 6],
            id="configured-window",
        ),
        pytest.param(
            {
                "lead_time": "18h",
                "runner": {"spatial_downscaler": {"window": "6h"}},
                "patch_metadata": single_offset_patch(),
            },
            [0, 6, 12],
            id="single-snapshot",
        ),
    ],
)
@fake_checkpoints
def test_execute_writes_each_valid_time_once(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict, expected_hours: list[int]
) -> None:
    runner = make_runner(**kwargs)
    written = record_written(runner, monkeypatch)

    runner.execute()

    # Only the predicted dataset is written; nothing at step zero except the 0h prediction
    assert [dataset for dataset, _ in written] == ["hres"] * len(expected_hours)
    assert [state["step"] for _, state in written] == hours(*expected_hours)
    assert [state["date"] for _, state in written] == [DATE + step for step in hours(*expected_hours)]
    assert all(sorted(state["fields"]) == ["10u", "10v", "2t", "tp"] for _, state in written)


@fake_checkpoints
def test_input_only_datasets_get_no_output() -> None:
    runner = make_runner()

    assert isinstance(runner.outputs["lres"], NoneOutput)
    assert not isinstance(runner.outputs["hres"], NoneOutput)


@fake_checkpoints
def test_initial_state_is_never_written(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        runner = make_runner(lead_time="12h", write_initial_state=True)
    assert "write_initial_state" in caplog.text

    written = record_written(runner, monkeypatch)
    runner.execute()

    assert [state["step"] for _, state in written] == hours(0, 6)


@fake_checkpoints
def test_each_window_reads_the_inputs_at_its_own_dates(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = make_runner(lead_time="24h")
    record_written(runner, monkeypatch)

    lres_inputs: list[np.ndarray] = []
    predict_step = runner.predict_step

    def recording_predict_step(model, input_tensors_torch, **kwargs):
        lres_inputs.append(input_tensors_torch["lres"].cpu().numpy().copy())
        return predict_step(model, input_tensors_torch, **kwargs)

    monkeypatch.setattr(runner, "predict_step", recording_predict_step)

    runner.execute()

    variables = runner.checkpoint.multi_dataset_metadata["lres"].variable_to_input_tensor_index
    assert len(lres_inputs) == 2
    for window, tensor in enumerate(lres_inputs):  # (batch, time, grid, variables)
        for row, offset in enumerate(hours(0, 6)):
            date = DATE + window * hours(12)[0] + offset
            for variable, index in variables.items():
                np.testing.assert_allclose(tensor[0, row, :, index], float_hash(variable, date), rtol=1e-6)


@fake_checkpoints
def test_timestep_is_the_spacing_of_the_downscaled_times() -> None:
    assert make_runner().checkpoint.timestep == hours(6)[0]

    single = make_runner(runner={"spatial_downscaler": {"window": "3h"}}, patch_metadata=single_offset_patch())
    assert single.checkpoint.timestep == hours(3)[0]


@pytest.mark.parametrize(
    "patch, match",
    [
        pytest.param(
            {"data_indices": {"lres": {"model": {"input": {"prognostic": [0]}}}}},
            "prognostic",
            id="prognostic-variables",
        ),
        pytest.param(
            {"metadata_inference": {"hres": {"timesteps": {"input_offsets": ["0h", "3h"]}}}},
            "input offsets",
            id="inputs-at-other-times-than-outputs",
        ),
    ],
)
@fake_checkpoints
def test_checkpoints_that_are_not_downscalers_are_rejected(patch: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make_runner(runner="spatial_downscaler", patch_metadata=patch)
