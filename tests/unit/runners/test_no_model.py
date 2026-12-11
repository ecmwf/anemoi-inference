# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime
from collections.abc import Callable, Generator
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from netCDF4 import Dataset

from anemoi.inference.config.run import RunConfiguration
from anemoi.inference.runners import create_runner
from anemoi.inference.runners.testing import NoModelRunner
from anemoi.inference.testing import fake_checkpoints, float_hash
from anemoi.inference.testing.mock_model import VariableOutputSetting


@pytest.mark.parametrize(
    ("output_mode", "expected"),
    [
        (VariableOutputSetting.ONES, lambda name, date: 1.0),
        (VariableOutputSetting.HASH, float_hash),
    ],
)
@fake_checkpoints
def test_no_model_runner_execute_outputs(
    output_mode: VariableOutputSetting, expected: Callable[[str, datetime.datetime], float]
) -> None:
    config = RunConfiguration(
        checkpoint="unit/checkpoints/simple.ckpt",
        date=-1,
        runner="no-model",
        device="cpu",
        input="dummy",
        lead_time="12h",
    )
    runner = create_runner(config, output_mode=output_mode)
    assert isinstance(runner, NoModelRunner)

    forecast = runner.forecast
    steps = 0

    def check_forecast(*args: Any, **kwargs: Any) -> Generator[dict, None, None]:
        nonlocal steps
        for states in forecast(*args, **kwargs):
            for state in states.values():
                assert state["fields"]
                for name, field in state["fields"].items():
                    assert (field == expected(name, state["date"])).all(), name
            steps += 1
            yield states

    runner.forecast = check_forecast

    with patch("torch.load", side_effect=AssertionError("NoModelRunner must not load the checkpoint's model")):
        runner.execute()

    assert steps == 2


ACC = {"accumulate_from_start_of_forecast": {"accumulations": ["2t"]}}


@pytest.mark.parametrize(
    ("output", "write_initial_state", "written"),
    [
        pytest.param(
            lambda d: {"tee": {"outputs": [{"raw": {"dir": d}}], "post_processors": [ACC]}}, True, [0, 1, 2], id="tee"
        ),
        pytest.param(lambda d: {"raw": {"dir": d, "post_processors": [ACC]}}, False, [1, 2], id="no-initial-state"),
        pytest.param(
            lambda d: {"raw": {"dir": d, "post_processors": [ACC], "output_frequency": "12h"}},
            True,
            [0, 2],
            id="output-frequency",
        ),
    ],
)
@fake_checkpoints
def test_output_post_processors_see_every_step_once(tmp_path, output, write_initial_state, written) -> None:
    """Output-level post-processors give the same values as top-level ones, whatever is written."""

    def run(name, output, post_processors, write_initial_state):
        d = tmp_path / name
        config = RunConfiguration(
            checkpoint="unit/checkpoints/simple.ckpt",
            date="2020-01-01",
            runner="no-model",
            device="cpu",
            input="dummy",
            lead_time="12h",
            write_initial_state=write_initial_state,
            output=output(str(d)),
            post_processors=post_processors,
        )
        create_runner(config).execute()
        return [np.load(f)["field_2t"] for f in sorted(d.glob("*.npz"))]

    expected = run("top", lambda d: {"raw": {"dir": d}}, [ACC], True)
    actual = run("output", output, [], write_initial_state)

    np.testing.assert_array_equal(actual, [expected[i] for i in written])


@fake_checkpoints
def test_netcdf_grid_after_tee_post_processors(tmp_path) -> None:
    """A netcdf output takes its grid from the first written state, after a tee's post-processors."""
    path = tmp_path / "out.nc"
    tee = {"tee": {"outputs": [{"netcdf": {"path": str(path)}}], "post_processors": [{"extract_slice": [0, 10]}]}}
    config = RunConfiguration(
        checkpoint="unit/checkpoints/simple.ckpt",
        date="2020-01-01",
        runner="no-model",
        device="cpu",
        input="dummy",
        lead_time="12h",
        write_initial_state=False,
        output=tee,
    )
    create_runner(config).execute()

    with Dataset(path) as ds:
        assert len(ds.dimensions["values"]) == len(ds["latitude"]) == 10
