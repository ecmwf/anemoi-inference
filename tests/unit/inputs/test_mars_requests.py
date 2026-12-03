# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The settings of MARS and FDB inputs are applied once, in `patch_data_request`: a run sends what is listed.

Nothing is retrieved: the call to the source is replaced by a capture of the requests.
"""

import json
from datetime import datetime
from typing import Any
from unittest.mock import patch

import earthkit.data as ekd
import pytest

from anemoi.inference.config.run import RunConfiguration
from anemoi.inference.inputs.fdb import FDBInput
from anemoi.inference.inputs.mars import MarsInput
from anemoi.inference.runners import create_runner
from anemoi.inference.testing import fake_checkpoints
from anemoi.inference.testing import files_for_tests

DATASET = "data"
VARIABLES = ["2t", "10u"]
DATES = [datetime(2022, 1, 2, 0)]


@pytest.fixture
@fake_checkpoints
def runner():
    config = RunConfiguration.load(
        files_for_tests("unit/configs/atmos.yaml"),
        overrides=dict(runner="forecaster", device="cpu", input="dummy"),
    )
    return create_runner(config)


@pytest.fixture
def sent():
    """The requests sent to MARS or FDB: the retrieval is replaced by a capture, and gives no fields."""
    requests: list[dict] = []
    from_source = ekd.from_source

    def capture(name: str, *args: Any, **kwargs: Any):
        if name in ("mars", "fdb"):
            requests.append(json.loads(json.dumps(args[0])))
            return from_source("empty")
        return from_source(name, *args, **kwargs)

    with patch("earthkit.data.from_source", capture):
        yield requests


def checkpoint_requests(input: MarsInput | FDBInput, **keys: Any) -> None:
    """Make the requests built from the checkpoint have the given keys, as listed (e.g. class ``["ea"]``)."""
    mars_requests = input.metadata.mars_requests

    def with_keys(**kwargs: Any) -> list[dict]:
        return mars_requests(**{**kwargs, **keys})

    input.metadata.mars_requests = with_keys  # type: ignore[method-assign]


def listed(input: MarsInput | FDBInput) -> list[dict]:
    """The requests as `anemoi-inference retrieve` lists them."""
    return input.metadata.mars_requests(variables=VARIABLES, dates=DATES, patch_request=input.patch_data_request)


def canonical(requests: list[dict]) -> list[str]:
    return sorted(json.dumps(r, sort_keys=True) for r in requests)


def test_ordered_patches_apply_once(runner, sent) -> None:
    # Applied in a single pass in this order, oper becomes enfo. A second pass would turn enfo into wave.
    patches = [({"stream": "enfo"}, {"stream": "wave"}), ({"stream": "oper"}, {"stream": "enfo"})]
    input = MarsInput(runner, runner.checkpoint.multi_dataset_metadata[DATASET], variables=VARIABLES, patches=patches)

    requests = listed(input)
    input.retrieve(VARIABLES, DATES)

    assert {r["stream"] for r in requests} == {"enfo"}
    assert {r["stream"] for r in sent} == {"enfo"}
    assert canonical(requests) == canonical(sent)


def test_runner_requests_are_the_sent_requests(runner, sent) -> None:
    patches = [({"stream": "oper"}, {"stream": "enfo"})]
    input = MarsInput(runner, runner.checkpoint.multi_dataset_metadata[DATASET], variables=VARIABLES, patches=patches)
    runner.prognostics_inputs[DATASET] = input
    runner.constant_forcings_inputs.pop(DATASET, None)
    runner.dynamic_forcings_inputs.pop(DATASET, None)

    dates = runner.data_request_dates(DATASET, "prognostics")
    requests = runner.data_requests(DATASET)
    input.retrieve(VARIABLES, dates)

    assert requests
    assert {r["stream"] for r in requests} == {"enfo"}
    assert canonical(requests) == canonical(sent)


def test_class_is_normalised_as_listed_and_sent(runner, sent) -> None:
    # The request of the checkpoint lists its class: ["ea"]
    input = MarsInput(runner, runner.checkpoint.multi_dataset_metadata[DATASET], variables=VARIABLES)
    checkpoint_requests(input, **{"class": "ea"})

    requests = listed(input)
    input.retrieve(VARIABLES, DATES)

    assert {r["class"] for r in requests} == {"od"}
    assert {r["class"] for r in sent} == {"od"}
    assert canonical(requests) == canonical(sent)


@pytest.mark.parametrize(
    "grid, area, expected_area",
    [
        ("N320", [60, 0, 30, 20], (60, 0, 30, 20)),
        ([0.25, 0.25], [90, 0, -90, 360], (90, 0, -90, 360)),
    ],
)
def test_expver_grid_and_area_of_the_input_are_listed_as_sent(runner, sent, grid, area, expected_area) -> None:
    input = MarsInput(
        runner,
        runner.checkpoint.multi_dataset_metadata[DATASET],
        variables=VARIABLES,
        expver="abcd",
        grid=grid,
        area=area,
        **{"class": "rd"},
    )
    checkpoint_requests(input, **{"class": "ea"})

    requests = listed(input)
    input.retrieve(VARIABLES, DATES)

    assert {(r["class"], r["expver"], str(r["grid"]), tuple(r["area"])) for r in requests} == {
        ("rd", "abcd", str(grid), expected_area)
    }
    assert canonical(requests) == canonical(sent)


def test_scda_is_switched_at_send_time(runner, sent) -> None:
    input = MarsInput(runner, runner.checkpoint.multi_dataset_metadata[DATASET], variables=VARIABLES)
    checkpoint_requests(input, type="fc", stream="oper")
    dates = [datetime(2022, 1, 2, 6)]

    requests = input.metadata.mars_requests(variables=VARIABLES, dates=dates, patch_request=input.patch_data_request)
    input.retrieve(VARIABLES, dates)

    assert {r["stream"] for r in requests} == {"oper"}
    assert {r["stream"] for r in sent} == {"scda"}
    assert canonical([{**r, "stream": "scda"} for r in requests]) == canonical(sent)


def test_fdb_requests_are_listed_as_sent(runner, sent) -> None:
    input = FDBInput(runner, runner.checkpoint.multi_dataset_metadata[DATASET], variables=VARIABLES, stream="enfo")
    checkpoint_requests(input, stream="oper")

    requests = listed(input)
    input.retrieve(VARIABLES, DATES)

    assert sent
    assert {r["stream"] for r in requests} == {"enfo"}
    assert {r["stream"] for r in sent} == {"enfo"}
    assert canonical(requests) == canonical(sent)
