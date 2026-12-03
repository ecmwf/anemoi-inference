# (C) Copyright 2026- Anemoi contributors.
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
import torch

from anemoi.inference.config.run import RunConfiguration
from anemoi.inference.inputs.dummy import DummyInput
from anemoi.inference.runner import Runner
from anemoi.inference.runner import member_seed
from anemoi.inference.runners import create_runner
from anemoi.inference.testing import fake_checkpoints
from anemoi.inference.testing.mock_model import SimpleMockModel
from anemoi.inference.types import State

ONE_OUTPUT_STEP = {"data": {"timesteps": {"output_relative_date_indices": [2]}}}

# one checkpoint per branch of `Runner.predict_step`
CHECKPOINTS = {
    "single-dataset": ("unit/checkpoints/simple.ckpt", {}),
    "multi-dataset": ("unit/checkpoints/multi-single.ckpt", {"metadata_inference": ONE_OUTPUT_STEP}),
    "richer-batch": (
        "unit/checkpoints/multi-single.ckpt",
        {"version": "3.0", "metadata_inference": {"data": {**ONE_OUTPUT_STEP["data"], "data_type": "gridded"}}},
    ),
}


class NoisyModel(SimpleMockModel):
    """Mock model whose output draws from the global random number generator."""

    def predict_step(self, *args: Any, **kwargs: Any) -> Any:
        output = super().predict_step(*args, **kwargs)
        if isinstance(output, torch.Tensor):
            return output + torch.rand_like(output)
        for dataset, value in output.items():
            if isinstance(value, dict):
                value["values"] = value["values"] + torch.rand_like(value["values"])
            else:
                output[dataset] = value + torch.rand_like(value)
        return output


def _runner(checkpoint: str, patch_metadata: dict, **kwargs: Any) -> Runner:
    config = RunConfiguration(
        checkpoint=checkpoint,
        date="2020-01-01",
        device="cpu",
        input="dummy",
        output="none",
        seed=7,
        lead_time="18h",
        patch_metadata=patch_metadata,
        **kwargs,
    )
    runner = create_runner(config)
    runner.model = NoisyModel(runner.checkpoint.multi_dataset_metadata)
    return runner


def _input_states(runner: Runner, date: datetime.datetime) -> dict[str, State]:
    """The input states `execute()` builds for `date`."""
    captured = []
    run = runner.run

    def record(**kwargs: Any) -> Any:
        captured.append(kwargs["input_states"])
        return run(**kwargs)

    runner.reference_date = date
    runner.run = record
    try:
        runner.execute()
    finally:
        del runner.run
    return captured[0]


def _fields(states: dict[str, State]) -> list[dict[str, np.ndarray]]:
    """Copy of the fields, the runner reuses the states it yields."""
    return [{name: np.array(field) for name, field in state["fields"].items()} for state in states.values()]


def _equal(a: list, b: list) -> bool:
    return all(
        x.keys() == y.keys() and all(np.array_equal(x[k], y[k]) for k in x)
        for step_a, step_b in zip(a, b, strict=True)
        for x, y in zip(step_a, step_b, strict=True)
    )


@pytest.mark.parametrize("branch", CHECKPOINTS)
@fake_checkpoints
def test_members(branch: str) -> None:
    runner = _runner(*CHECKPOINTS[branch])
    init = datetime.datetime(2020, 1, 1)
    states = _input_states(runner, init)
    lead_time = "18h"  # three model calls

    def alone(member: int | None, input_states: dict[str, State] = states) -> list:
        return [_fields(s) for s in runner.run(input_states=input_states, lead_time=lead_time, member=member)]

    def ensemble(members: list[int]) -> dict[int, list]:
        result = {member: [] for member in members}
        for step in runner.run_members(input_states=states, lead_time=lead_time, members=members):
            assert [next(iter(s.values()))["member"] for s in step] == members
            for member, s in zip(members, step):
                result[member].append(_fields(s))
        return result

    # no member: no reseed, the random stream goes on from one forecast to the next
    default = runner.run(input_states=states, lead_time=lead_time)
    assert all("member" not in state for state in next(default).values())
    default.close()
    assert not _equal(alone(None), alone(None))

    # a member is the same alone, in ensembles of other sizes, as a subset and in any order
    member = alone(2)
    assert not _equal(member, alone(1))
    for members in ([0, 1, 2], [2, 0], [3, 2, 1]):
        assert _equal(ensemble(members)[2], member)

    # interleaved with a forecast without a member
    interleaved, default = [], runner.run(input_states=states, lead_time=lead_time)
    for s, _ in zip(runner.run(input_states=states, lead_time=lead_time, member=2), default):
        interleaved.append(_fields(s))
    assert _equal(interleaved, member)

    # the seed of every model call is `member_seed(seed, date, member, call)`
    expected, forecast = [], runner.run(input_states=states, lead_time=lead_time)
    for call in range(3):
        torch.manual_seed(member_seed(runner.seed, init, 2, call))
        expected.append(_fields(next(forecast)))
    assert _equal(expected, member)

    # two init times on one runner
    later = alone(2, _input_states(runner, init + datetime.timedelta(hours=6)))
    assert not _equal(later, member)
    assert _equal(alone(2), member)


@fake_checkpoints
def test_members_temporal_downscaler(monkeypatch: pytest.MonkeyPatch) -> None:
    # Dummy fields are analyses, so they cannot be selected as forecast steps from one reference date
    create_input_state = DummyInput.create_input_state

    def create_analysis_input_state(self: DummyInput, *, select_reference_date: bool = False, **kwargs) -> State:
        return create_input_state(self, **kwargs)

    monkeypatch.setattr(DummyInput, "create_input_state", create_analysis_input_state)

    runner = _runner(
        "unit/checkpoints/multi-single.ckpt",
        {
            "config": {"training": {"multistep_output": 2}},
            "metadata_inference": {
                "task": "temporal_downscaler",
                "data": {"timesteps": {"input_relative_date_indices": [0, 3], "output_relative_date_indices": [1, 2]}},
            },
        },
    )
    runner.model = NoisyModel(runner.checkpoint.multi_dataset_metadata, output_mode="ones")
    init = datetime.datetime(2020, 1, 1)
    states = _input_states(runner, init)
    window = runner.temporal_downscaling_window

    member = [_fields(s) for s in runner.run(input_states=states, lead_time=window, member=1)]
    assert len(member) == 3  # the left bound, an input, then the two outputs of the model call

    ensemble = [_fields(step[1]) for step in runner.run_members(input_states=states, lead_time=window, members=[0, 1])]
    assert _equal(ensemble, member)
    assert not _equal([_fields(s) for s in runner.run(input_states=states, lead_time=window, member=0)], member)

    # the model call is seeded with `member_seed(seed, date, member, 0)`, whenever the first `next()` happened
    forecast = runner.run(input_states=states, lead_time=window)
    expected = [_fields(next(forecast))]
    torch.manual_seed(member_seed(runner.seed, init, 1, 0))
    expected += [_fields(s) for s in forecast]
    assert _equal(expected, member)
