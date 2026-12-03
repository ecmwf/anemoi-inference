# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from datetime import datetime
from datetime import timedelta
from unittest.mock import MagicMock

import numpy as np
import pytest
from earthkit.data.core.field import Field
from earthkit.data.core.fieldlist import FieldList

from anemoi.inference.config.run import RunConfiguration
from anemoi.inference.inputs.dummy import DummyInput
from anemoi.inference.inputs.ekd import RequestInput
from anemoi.inference.inputs.repeated_dates import RepeatedDatesInput
from anemoi.inference.inputs.split import SplitInput
from anemoi.inference.processor import Processor
from anemoi.inference.runners import create_runner
from anemoi.inference.testing import fake_checkpoints, files_for_tests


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


class _RequestInput(RequestInput):
    """Minimal concrete RequestInput for exercising request patching."""

    trace_name = "test-request"

    def _retrieve(self, requests, **kwargs):  # pragma: no cover - not used here
        raise NotImplementedError


def make_request_input(*, from_forecast, reference_date, context_requests=None, **kwargs):
    """Build a `RequestInput` with a mocked context/metadata.

    The context is mocked so that `patch_data_request` only exercises the
    `from_forecast` logic. By default the context passes the request through
    unchanged; `context_requests` makes it fan the request out into several.
    """
    context = MagicMock()
    context.reference_date = reference_date

    if context_requests is None:
        context.patch_data_request.side_effect = lambda request, dataset_name: [request]
    else:
        context.patch_data_request.side_effect = lambda request, dataset_name: [
            {**request, **extra} for extra in context_requests
        ]

    metadata = MagicMock()
    metadata.dataset_name = "test"
    metadata.default_namer.return_value = lambda field, original_metadata: "var"

    return _RequestInput(
        context,
        metadata,
        variables=["2t"],
        from_forecast=from_forecast,
        **kwargs,
    )


def test_from_forecast_false_leaves_dates_untouched():
    input = make_request_input(from_forecast=False, reference_date=datetime(2024, 6, 1, 0))

    request = {"date": ["2024-06-01"], "time": ["0600"], "param": ["2t"]}
    patched = input.patch_data_request(dict(request))

    assert patched == [request]


def test_from_forecast_converts_dates_to_steps():
    base_date = datetime(2024, 6, 1, 0)
    input = make_request_input(from_forecast=True, reference_date=base_date)

    request = {"date": ["2024-06-01"], "time": ["0000", "0600"], "param": ["2t"]}
    patched = input.patch_data_request(dict(request))

    assert patched == [{"date": ["2024-06-01"], "time": ["0000"], "step": [0, 6], "param": ["2t"]}]


def test_from_forecast_uses_reference_date_not_request_date():
    base_date = datetime(2024, 6, 1, 6)
    input = make_request_input(from_forecast=True, reference_date=base_date)

    # Requested valid dates span two days; steps are relative to the base date.
    request = {"date": ["2024-06-01", "2024-06-02"], "time": ["1200"], "param": ["2t"]}
    patched = input.patch_data_request(dict(request))

    assert patched == [{"date": ["2024-06-01"], "time": ["0600"], "step": [6, 30], "param": ["2t"]}]


def test_from_forecast_applied_to_each_request_of_a_multi_request_result():
    base_date = datetime(2024, 6, 1, 0)
    input = make_request_input(
        from_forecast=True,
        reference_date=base_date,
        context_requests=[
            {"param": ["2t"], "time": ["0000", "0600"]},
            {"param": ["msl"], "time": ["1200"]},
        ],
    )

    patched = input.patch_data_request({"date": ["2024-06-01", "2024-06-02"], "time": ["0000"]})

    assert patched == [
        {"date": ["2024-06-01"], "time": ["0000"], "step": [0, 6, 24, 30], "param": ["2t"]},
        {"date": ["2024-06-01"], "time": ["0000"], "step": [12, 36], "param": ["msl"]},
    ]


def test_from_forecast_false_keeps_multi_request_result_untouched():
    input = make_request_input(
        from_forecast=False,
        reference_date=datetime(2024, 6, 1, 0),
        context_requests=[{"param": ["2t"]}, {"param": ["msl"]}],
    )

    patched = input.patch_data_request({"date": ["2024-06-01"], "time": ["0600"]})

    assert patched == [
        {"date": ["2024-06-01"], "time": ["0600"], "param": ["2t"]},
        {"date": ["2024-06-01"], "time": ["0600"], "param": ["msl"]},
    ]


def test_from_forecast_requires_reference_date():
    input = make_request_input(from_forecast=True, reference_date=None)

    request = {"date": ["2024-06-01"], "time": ["0000"], "param": ["2t"]}
    with pytest.raises(ValueError, match="Reference date is not set"):
        input.patch_data_request(dict(request))


T0 = datetime(2024, 6, 1, 12)


def hours(n: int) -> timedelta:
    return timedelta(hours=n)


def window_request(start: datetime, end: datetime, **extra) -> dict:
    """A request for the two endpoints of a window, as a pre-processor that needs a window makes it."""
    return {
        "date": sorted({d.strftime("%Y-%m-%d") for d in (start, end)}),
        "time": sorted({d.strftime("%H%M") for d in (start, end)}),
        "param": ["tp"],
        "_window_end": end.isoformat(),
        "_datetimes": [start.isoformat(), end.isoformat()],
        **extra,
    }


def run_and_steps(patched: list[dict]) -> list[tuple[str, str, list[int]]]:
    return [(r["date"][0], r["time"][0], r["step"]) for r in patched]


def test_dates_before_the_reference_date_are_step_0_of_the_run_started_then():
    input = make_request_input(from_forecast=True, reference_date=T0)

    patched = input.patch_data_request({"date": ["2024-06-01"], "time": ["0600", "1200"], "param": ["2t"]})

    # t0 - 6h is step 0 of the run at t0 - 6h (no negative step), t0 is step 0 of the run at t0
    assert patched == [
        {"date": ["2024-06-01"], "time": ["0600"], "step": [0], "param": ["2t"]},
        {"date": ["2024-06-01"], "time": ["1200"], "step": [0], "param": ["2t"]},
    ]


def test_window_end_key_is_removed_without_from_forecast():
    input = make_request_input(from_forecast=False, reference_date=T0)

    patched = input.patch_data_request(window_request(T0, T0 + hours(6)))

    assert patched == [{"date": ["2024-06-01"], "time": ["1200", "1800"], "param": ["tp"]}]


def test_exact_datetimes_across_midnight_are_not_multiplied():
    t0 = datetime(2024, 6, 1, 0)
    input = make_request_input(from_forecast=True, reference_date=t0)

    # date x time would also give 2024-05-31T00 and 2024-06-01T18, which are not wanted
    request = {
        "date": ["2024-05-31", "2024-06-01"],
        "time": ["0000", "1800"],
        "param": ["2t"],
        "_datetimes": ["2024-05-31T18:00:00", "2024-06-01T00:00:00"],
    }
    patched = input.patch_data_request(request)

    assert patched == [
        {"date": ["2024-05-31"], "time": ["1800"], "step": [0], "param": ["2t"]},
        {"date": ["2024-06-01"], "time": ["0000"], "step": [0], "param": ["2t"]},
    ]


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        # window ending before t0: the run starting at the window start, steps 0, 6
        (T0 - hours(12), T0 - hours(6), [("2024-06-01", "0000", [0, 6])]),
        # window ending at t0: the run starting at t0 - 6h, steps 0, 6 (not step 0 of the run at t0)
        (T0 - hours(6), T0, [("2024-06-01", "0600", [0, 6])]),
        # windows ending after t0: the run at t0
        (T0, T0 + hours(6), [("2024-06-01", "1200", [0, 6])]),
        (T0 + hours(6), T0 + hours(12), [("2024-06-01", "1200", [6, 12])]),
    ],
)
def test_a_window_is_routed_whole_to_one_run(start, end, expected):
    input = make_request_input(from_forecast=True, reference_date=T0)

    patched = input.patch_data_request(window_request(start, end))

    assert run_and_steps(patched) == expected
    assert all("_window_end" not in r and "_datetimes" not in r for r in patched)
    assert all(r["param"] == ["tp"] for r in patched)


def test_a_window_across_midnight_uses_exact_steps():
    t0 = datetime(2024, 6, 1, 0)
    input = make_request_input(from_forecast=True, reference_date=t0)

    # window ending at t0: the run starting at t0 - 6h, the previous day
    patched = input.patch_data_request(window_request(t0 - hours(6), t0))
    assert patched == [{"date": ["2024-05-31"], "time": ["1800"], "step": [0, 6], "param": ["tp"]}]

    # window ending before t0: the run starting at t0 - 12h
    patched = input.patch_data_request(window_request(t0 - hours(12), t0 - hours(6)))
    assert patched == [{"date": ["2024-05-31"], "time": ["1200"], "step": [0, 6], "param": ["tp"]}]

    # window across midnight after t0
    patched = input.patch_data_request(window_request(t0 + hours(18), t0 + hours(24)))
    assert patched == [{"date": ["2024-06-01"], "time": ["0000"], "step": [18, 24], "param": ["tp"]}]


def test_a_window_starting_before_the_reference_date_and_ending_after_it_raises():
    input = make_request_input(from_forecast=True, reference_date=T0)

    with pytest.raises(ValueError, match="negative steps"):
        input.patch_data_request(window_request(T0 - hours(3), T0 + hours(3)))


def _fields(*runs: tuple[datetime, int]) -> FieldList:
    """Fields of `2t` for each (base datetime, step in hours)."""
    return FieldList.from_fields(
        [
            Field.from_components(
                values=np.zeros(4),
                time={"base_datetime": base, "step": hours(step)},
                parameter={"variable": "2t"},
            )
            for base, step in runs
        ]
    )


def test_filter_by_time_accepts_the_runs_started_at_the_dates_before_the_reference_date():
    input = make_request_input(from_forecast=True, reference_date=T0)
    dates = [T0 - hours(12), T0 - hours(6), T0]  # the requested dates and the start of the first window
    fields = _fields(
        (T0 - hours(6), 0),  # valid t0 - 6h, the run started then
        (T0, 0),  # valid t0, the run at t0
        (T0 - hours(12), 6),  # valid t0 - 6h, the run started at the start of a window
        (T0 - hours(6), 6),  # valid t0, the run started at the start of a window
        (T0 - hours(24), 18),  # valid t0 - 6h, but a run that was not asked for
        (T0, 6),  # not a requested date
    )

    selected = input._filter_by_time(fields, dates=dates, select_reference_date=True)

    assert [(f.get("time.base_datetime"), f.get("time.valid_datetime")) for f in selected] == [
        (T0 - hours(6), T0 - hours(6)),
        (T0, T0),
        (T0 - hours(12), T0 - hours(6)),
        (T0 - hours(6), T0),
    ]


def test_filter_by_time_without_reference_date_selection_only_uses_valid_dates():
    input = make_request_input(from_forecast=True, reference_date=T0)
    fields = _fields((T0 - hours(6), 0), (T0 - hours(24), 18), (T0, 6))

    selected = input._filter_by_time(fields, dates=[T0 - hours(6)])

    assert len(selected) == 2


class _StubSource:
    """A stand-in input that patches requests by splitting them on `key` and marking them."""

    def __init__(self, variables: list[str], mark: str, key: str | None = None):
        self.variables = variables
        self.mark = mark
        self.key = key

    def patch_data_request(self, request: dict) -> list[dict]:
        values = request[self.key] if self.key else [None]
        out = []
        for value in values:
            req = {**request, self.mark: True}
            if self.key:
                req[self.key] = value
            out.append(req)
        return out


def make_split_input(*splits) -> SplitInput:
    input = SplitInput.__new__(SplitInput)
    input.splits = list(splits)
    return input


def test_split_input_returns_list_and_flattens_fan_out():
    input = make_split_input(
        _StubSource(["2t", "msl"], "a", key="levtype"),
        _StubSource(["10u"], "b"),
    )

    patched = input.patch_data_request({"param": ["2t", "10u"], "levtype": ["sfc", "pl"]})

    # Split `a` fans its own params out in two, split `b` patches its own, and the lists are flattened
    assert patched == [
        {"param": ["2t"], "levtype": "sfc", "a": True},
        {"param": ["2t"], "levtype": "pl", "a": True},
        {"param": ["10u"], "levtype": ["sfc", "pl"], "b": True},
    ]


def test_split_input_only_patches_with_matching_splits():
    input = make_split_input(
        _StubSource(["2t"], "a"),
        _StubSource(["10u"], "b"),
    )

    assert input.patch_data_request({"param": ["10u"]}) == [{"param": ["10u"], "b": True}]
    assert input.patch_data_request({"param": ["q"]}) == [{"param": ["q"]}]
    assert input.patch_data_request({"param": "10u"}) == [{"param": "10u", "b": True}]


def test_split_input_keeps_params_of_no_split_unpatched():
    input = make_split_input(
        _StubSource(["2t"], "a"),
        _StubSource(["10u"], "b"),
    )

    request = {"param": ["q", "2t", "msl", "10u"], "levtype": "sfc"}

    patched = input.patch_data_request(request)

    assert request == {"param": ["q", "2t", "msl", "10u"], "levtype": "sfc"}  # not modified
    assert patched == [
        {"param": ["2t"], "levtype": "sfc", "a": True},
        {"param": ["10u"], "levtype": "sfc", "b": True},
        {"param": ["q", "msl"], "levtype": "sfc"},
    ]


def test_split_input_matches_params_through_the_mars_metadata():
    class _Source(_StubSource):
        metadata = MagicMock(
            variables_metadata={
                "q_500": {"mars": {"param": "q", "levelist": 500}},
                "2t": {"mars": {"param": "2t"}},
                "no_mars": {},
            }
        )

    input = make_split_input(_Source(["q_500", "no_mars"], "a"), _StubSource(["2t"], "b"))

    patched = input.patch_data_request({"param": ["q", "2t", "no_mars"]})

    # The variable `q_500` is the MARS param `q`, a variable without MARS metadata is matched by name
    assert patched == [
        {"param": ["q", "no_mars"], "a": True},
        {"param": ["2t"], "b": True},
    ]


class _StreamInput(_RequestInput):
    """A `RequestInput` setting its stream on the requests, as MARS or FDB inputs do."""

    def __init__(self, *args, stream: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.stream = stream

    def patch_data_request(self, request):
        return [{**req, "stream": self.stream} for req in super().patch_data_request(request)]


def make_stream_input(variable: str, *, stream: str, from_forecast: bool) -> _StreamInput:
    context = MagicMock()
    context.reference_date = T0
    context.patch_data_request.side_effect = lambda request, dataset_name: [request]

    metadata = MagicMock()
    metadata.dataset_name = "test"
    metadata.default_namer.return_value = lambda field, original_metadata: "var"
    metadata.variables_metadata = {variable: {"mars": {"param": variable}}}

    return _StreamInput(context, metadata, variables=[variable], from_forecast=from_forecast, stream=stream)


def test_split_input_patches_each_child_with_its_own_params_only():
    # `2t` is read as is, `tcw` from a forecast: the 18h step is converted once, for `tcw` only
    input = make_split_input(
        make_stream_input("2t", stream="oper", from_forecast=False),
        make_stream_input("tcw", stream="enfo", from_forecast=True),
    )

    patched = input.patch_data_request({"date": ["2024-06-02"], "time": ["0600"], "param": ["2t", "tcw"]})

    assert patched == [
        {"date": ["2024-06-02"], "time": ["0600"], "param": ["2t"], "stream": "oper"},
        {"date": ["2024-06-01"], "time": ["1200"], "step": [18], "param": ["tcw"], "stream": "enfo"},
    ]


def test_split_input_flattens_several_requests_from_a_child():
    # A forecast child splits dates before the reference date into one request each
    input = make_split_input(
        make_stream_input("tcw", stream="enfo", from_forecast=True),
        make_stream_input("2t", stream="oper", from_forecast=False),
    )

    patched = input.patch_data_request(
        {"date": ["2024-06-01"], "time": ["0600", "1200", "1800"], "param": ["tcw", "2t"]}
    )

    assert patched == [
        {"date": ["2024-06-01"], "time": ["0600"], "step": [0], "param": ["tcw"], "stream": "enfo"},
        {"date": ["2024-06-01"], "time": ["1200"], "step": [0, 6], "param": ["tcw"], "stream": "enfo"},
        {"date": ["2024-06-01"], "time": ["0600", "1200", "1800"], "param": ["2t"], "stream": "oper"},
    ]


def test_repeated_dates_input_forwards_the_list_from_its_source():
    input = RepeatedDatesInput.__new__(RepeatedDatesInput)
    input.source = _StubSource(["2t"], "a", key="levtype")

    patched = input.patch_data_request({"param": ["2t"], "levtype": ["sfc", "pl"]})

    assert patched == [
        {"param": ["2t"], "levtype": "sfc", "a": True},
        {"param": ["2t"], "levtype": "pl", "a": True},
    ]
