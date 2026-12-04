# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from types import SimpleNamespace

import pytest


class FakeFilter:
    """A stand-in for an anemoi-transform filter, whatever its installed version."""

    def __init__(self, result):
        self.result = result

    def patch_data_request(self, data_request):
        return self.result


def _make_processor(monkeypatch, result):
    # imported lazily: importing anemoi-transform at collection time made later runner tests segfault
    from anemoi.inference.pre_processors import forward_transform_filter
    from anemoi.inference.pre_processors.forward_transform_filter import ForwardTransformFilter

    monkeypatch.setattr(
        forward_transform_filter.filter_registry,
        "from_config",
        lambda *args, **kwargs: FakeFilter(result),
    )
    metadata = SimpleNamespace(dataset_name="data")
    return ForwardTransformFilter(SimpleNamespace(), metadata, filter="fake")


@pytest.mark.parametrize(
    "result, expected",
    [
        ({"param": "2t"}, [{"param": "2t"}]),
        ([{"param": "2t"}, {"param": "msl"}], [{"param": "2t"}, {"param": "msl"}]),
        (({"param": "2t"}, {"param": "msl"}), [{"param": "2t"}, {"param": "msl"}]),
    ],
)
def test_patch_data_requests_returns_list(monkeypatch, result, expected):
    processor = _make_processor(monkeypatch, result)
    patched = processor.patch_data_requests({"param": "t"})
    assert isinstance(patched, list)
    assert patched == expected


def test_patch_data_requests_respects_subclass_singular_override(monkeypatch):
    from anemoi.inference.pre_processors import forward_transform_filter
    from anemoi.inference.pre_processors.forward_transform_filter import ForwardTransformFilter

    class Marking(ForwardTransformFilter):
        def patch_data_request(self, data_request):
            return {**super().patch_data_request(data_request), "marker": True}

    monkeypatch.setattr(
        forward_transform_filter.filter_registry,
        "from_config",
        lambda *args, **kwargs: FakeFilter({"param": "2t"}),
    )
    processor = Marking(SimpleNamespace(), SimpleNamespace(dataset_name="data"), filter="fake")
    assert processor.patch_data_requests({"param": "t"}) == [{"param": "2t", "marker": True}]
