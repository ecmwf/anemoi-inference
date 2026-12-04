# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest

from anemoi.inference.config.run import RunConfiguration
from anemoi.inference.inputs.dummy import DummyInput
from anemoi.inference.processor import Processor
from anemoi.inference.runners import create_runner
from anemoi.inference.testing import fake_checkpoints
from anemoi.inference.testing import files_for_tests


class DummyProcessor(Processor):
    """Overrides only the singular `patch_data_request`, marking the request."""

    def __init__(self, context, metadata, mark: str, calls: list[str] | None = None):
        super().__init__(context, metadata)
        self.mark = mark
        self.calls = calls

    def process(self, data: dict) -> dict:  # type: ignore
        """A simple processor that returns the input data unchanged."""
        return data

    def patch_data_request(self, data: dict) -> dict:  # type: ignore
        """Mark the request and return it."""
        if self.calls is not None:
            self.calls.append(self.mark)
        data[self.mark] = True
        return data


class SplitProcessor(Processor):
    """Overrides `patch_data_requests`, fanning a request out into one request per value of `key`."""

    def __init__(self, context, metadata, key: str):
        super().__init__(context, metadata)
        self.key = key

    def process(self, data: dict) -> dict:  # type: ignore
        return data

    def patch_data_requests(self, data: dict) -> list[dict]:  # type: ignore
        # Each returned request is an independent dict
        return [{**data, self.key: value} for value in data[self.key]]


@pytest.fixture
@fake_checkpoints
def runner() -> None:
    config = RunConfiguration.load(
        files_for_tests("unit/configs/simple.yaml"),
        overrides=dict(runner="forecaster", device="cpu", input="dummy"),
    )
    return create_runner(config)


@fake_checkpoints
def test_patched_by_input_and_context(runner):
    metadata = runner.checkpoint._metadata
    runner.pre_processors["data"].append(DummyProcessor(runner, metadata, "context"))

    input = DummyInput(runner, metadata)
    input._inner_pre_processors.append(DummyProcessor(runner, metadata, "input"))

    patched_requests = input.patch_data_request({})

    assert patched_requests == [{"input": True, "context": True}]


@fake_checkpoints
def test_singular_override_still_works_in_runner(runner):
    metadata = runner.checkpoint._metadata
    runner.pre_processors["data"].append(DummyProcessor(runner, metadata, "first"))
    runner.pre_processors["data"].append(DummyProcessor(runner, metadata, "second"))

    patched_requests = runner.patch_data_request({"param": "2t"}, "data")

    assert patched_requests == [{"param": "2t", "first": True, "second": True}]


@fake_checkpoints
def test_default_plural_wraps_singular(runner):
    processor = DummyProcessor(runner, runner.checkpoint._metadata, "mark")
    assert processor.patch_data_requests({"param": "2t"}) == [{"param": "2t", "mark": True}]


@fake_checkpoints
def test_each_processor_patches_exactly_once_in_order(runner):
    metadata = runner.checkpoint._metadata
    calls: list[str] = []
    runner.pre_processors["data"].append(DummyProcessor(runner, metadata, "context_first", calls))
    runner.pre_processors["data"].append(DummyProcessor(runner, metadata, "context_second", calls))

    input = DummyInput(runner, metadata)
    input._inner_pre_processors.append(DummyProcessor(runner, metadata, "inner", calls))

    # `pre_processors` reuses the inner instances, followed by the context ones
    assert input.pre_processors[: len(input._inner_pre_processors)] == input._inner_pre_processors
    assert input.pre_processors[-1] is runner.pre_processors["data"][-1]

    patched_requests = input.patch_data_request({})

    assert calls == ["inner", "context_first", "context_second"]
    assert patched_requests == [{"inner": True, "context_first": True, "context_second": True}]


@fake_checkpoints
def test_each_processor_patches_once_per_request_when_fanning_out(runner):
    metadata = runner.checkpoint._metadata
    calls: list[str] = []
    runner.pre_processors["data"].append(DummyProcessor(runner, metadata, "context_pre", calls))

    input = DummyInput(runner, metadata)
    input._inner_pre_processors.append(SplitProcessor(runner, metadata, "param"))

    patched_requests = input.patch_data_request({"param": ["2t", "msl"]})

    # The context processor runs once for each request the inner processor produced
    assert calls == ["context_pre", "context_pre"]
    assert patched_requests == [
        {"param": "2t", "context_pre": True},
        {"param": "msl", "context_pre": True},
    ]


@fake_checkpoints
def test_multiple_requests_from_input_preprocessor_are_flattened(runner):
    metadata = runner.checkpoint._metadata
    runner.pre_processors["data"].append(DummyProcessor(runner, metadata, "context"))

    input = DummyInput(runner, metadata)
    input._inner_pre_processors.append(SplitProcessor(runner, metadata, "param"))

    patched_requests = input.patch_data_request({"param": ["2t", "msl", "10u"]})

    assert patched_requests == [
        {"param": "2t", "context": True},
        {"param": "msl", "context": True},
        {"param": "10u", "context": True},
    ]


@fake_checkpoints
def test_multiple_requests_from_context_preprocessor_are_flattened(runner):
    metadata = runner.checkpoint._metadata
    runner.pre_processors["data"].append(SplitProcessor(runner, metadata, "param"))
    runner.pre_processors["data"].append(DummyProcessor(runner, metadata, "second"))

    expected = [
        {"param": "2t", "second": True},
        {"param": "msl", "second": True},
    ]
    assert runner.patch_data_request({"param": ["2t", "msl"]}, "data") == expected

    # The same through an input, which does not patch the context processors a second time
    input = DummyInput(runner, metadata)
    assert input.patch_data_request({"param": ["2t", "msl"]}) == expected


@fake_checkpoints
def test_chained_fan_out_gives_cross_product_in_order(runner):
    metadata = runner.checkpoint._metadata
    runner.pre_processors["data"].append(SplitProcessor(runner, metadata, "param"))

    input = DummyInput(runner, metadata)
    input._inner_pre_processors.append(SplitProcessor(runner, metadata, "levelist"))

    patched_requests = input.patch_data_request({"param": ["t", "q"], "levelist": [500, 850]})

    # The inner processor runs first (levelist), then the context one (param) expands each of its requests in place
    assert patched_requests == [
        {"param": "t", "levelist": 500},
        {"param": "q", "levelist": 500},
        {"param": "t", "levelist": 850},
        {"param": "q", "levelist": 850},
    ]


@fake_checkpoints
def test_chained_fan_out_in_context_processors(runner):
    metadata = runner.checkpoint._metadata
    runner.pre_processors["data"].append(SplitProcessor(runner, metadata, "param"))
    runner.pre_processors["data"].append(SplitProcessor(runner, metadata, "levelist"))

    patched_requests = runner.patch_data_request({"param": ["t", "q"], "levelist": [500, 850]}, "data")

    assert patched_requests == [
        {"param": "t", "levelist": 500},
        {"param": "t", "levelist": 850},
        {"param": "q", "levelist": 500},
        {"param": "q", "levelist": 850},
    ]


@fake_checkpoints
def test_post_processors_do_not_patch_requests(runner):
    metadata = runner.checkpoint._metadata
    calls: list[str] = []

    class RecordingPostProcessor(DummyProcessor):
        def patch_data_requests(self, data):  # type: ignore
            self.calls.append("plural")
            return super().patch_data_requests(data)

    runner.pre_processors["data"].append(DummyProcessor(runner, metadata, "pre", calls))
    runner.post_processors["data"].append(RecordingPostProcessor(runner, metadata, "post", calls))

    expected = [{"pre": True}]
    assert runner.patch_data_request({}, "data") == expected
    assert DummyInput(runner, metadata).patch_data_request({}) == expected
    assert calls == ["pre", "pre"]
