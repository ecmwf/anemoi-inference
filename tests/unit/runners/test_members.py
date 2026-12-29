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
from anemoi.inference.runner import Runner
from anemoi.inference.runner import member_seed
from anemoi.inference.runners import create_runner
from anemoi.inference.runners.parallel import ParallelRunnerMixin
from anemoi.inference.testing import fake_checkpoints
from anemoi.inference.testing.mock_model import SimpleMockModel
from anemoi.inference.types import State

SEED = 7
INIT = datetime.datetime(2020, 1, 1)
# two output steps per model call, so that model calls and output steps differ
TWO_OUTPUT_STEPS = {
    "config": {"training": {"multistep_output": 2}},
    "metadata_inference": {"data": {"timesteps": {"output_relative_date_indices": [2, 3]}}},
}


class NoisyModel(SimpleMockModel):
    """Mock model whose output draws from the global random number generator."""

    def predict_step(self, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        return {name: out + torch.rand_like(out) for name, out in super().predict_step(*args, **kwargs).items()}


def _fields(states: dict[str, State]) -> list[dict[str, bytes]]:
    """Copy of the fields, the runner reuses the states it yields."""
    return [{name: np.asarray(f).tobytes() for name, f in state["fields"].items()} for state in states.values()]


@fake_checkpoints
def test_members() -> None:
    runner = create_runner(
        RunConfiguration(
            checkpoint="unit/checkpoints/multi-single.ckpt",
            patch_metadata=TWO_OUTPUT_STEPS,
            date=INIT,
            lead_time="18h",  # two model calls
            device="cpu",
            input="dummy",
            output="none",
            seed=SEED,
        )
    )
    runner.model = NoisyModel(runner.checkpoint.multi_dataset_metadata)

    # the input states `execute()` builds
    states, run = {}, runner.run
    runner.run = lambda **kwargs: states.update(kwargs["input_states"]) or run(**kwargs)
    runner.execute()
    del runner.run

    def alone(member: int | None = None, input_states: dict[str, State] = states) -> list:
        if member is None:
            return [_fields(s) for s in runner.run(input_states=input_states, lead_time="18h")]
        return [_fields(s) for [s] in runner.run_ensemble(input_states=input_states, lead_time="18h", members=[member])]

    def together(members: list[int]) -> dict[int, list]:
        result = {member: [] for member in members}
        for step in runner.run_ensemble(input_states=states, lead_time="18h", members=members):
            assert [next(iter(s.values()))["member"] for s in step] == members
            for member, s in zip(members, step):
                result[member].append(_fields(s))
        assert not torch.is_inference_mode_enabled()
        return result

    # a member is the same alone, in ensembles of other sizes and in any order
    member = alone(2)
    assert member != alone(1)
    for members in ([0, 1, 2], [3, 2]):
        assert together(members)[2] == member
    aware = {name: {**s, "date": INIT.replace(tzinfo=datetime.timezone.utc)} for name, s in states.items()}
    assert alone(2, aware) == member

    # no member: no reseed and no `member` key, also while a member's forecast is suspended
    suspended = runner.run_ensemble(input_states=states, lead_time="18h", members=[1])
    next(suspended)
    assert alone() != alone()
    assert all("member" not in s for s in next(runner.run(input_states=states, lead_time="18h")).values())

    # the seed of every model call is `member_seed(seed, date, member, call)`
    expected = []
    torch.manual_seed(member_seed(SEED, INIT, 2, 0))
    for i, step in enumerate(runner.run(input_states=states, lead_time="18h")):
        expected.append(_fields(step))
        torch.manual_seed(member_seed(SEED, INIT, 2, (i + 1) // 2))  # before the `next()` that makes the call
    suspended.close()
    assert expected == member
    assert member_seed(SEED, INIT, 2, 0) == 6871788180497226906  # the formula is part of the interface


def test_parallel_runner_broadcasts_the_member_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A rank other than 0 seeds its members with the seed of rank 0."""
    runner = object.__new__(type("ParallelRunner", (ParallelRunnerMixin, Runner), {}))
    runner.is_master, runner._seed = False, 1
    monkeypatch.setattr("torch.distributed.broadcast_object_list", lambda seeds, **kwargs: seeds.__setitem__(0, SEED))
    with torch.random.fork_rng(devices=[]):
        runner.seed(None)
        assert runner._seed == SEED and torch.initial_seed() == SEED
