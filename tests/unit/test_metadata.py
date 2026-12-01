# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import pytest
from anemoi.utils.config import DotDict

from anemoi.inference.metadata import Metadata, MetadataFactory, MultiDatasetMetadata, SingleDatasetMetadata
from anemoi.inference.testing.mock_checkpoint import mock_load_metadata
from anemoi.inference.testing.variables import w_100, z, z_100_renamed, z_renamed


@pytest.mark.parametrize(
    "initial, patch, expected",
    [
        (
            {"config": {"dataloader": {"dataset": "abc"}}},
            {"config": {"dataloader": {"something": {"else": "123"}}}},
            {"dataset": "abc", "something": {"else": "123"}},
        ),
        (
            {"config": {"dataloader": [{"dataset": "abc"}, {"dataset": "xyz"}]}},
            {"config": {"dataloader": {"cutout": [{"dataset": "123"}, {"dataset": "456"}]}}},
            {"cutout": [{"dataset": "123"}, {"dataset": "456"}]},
        ),
        (
            {"config": {"dataloader": "abc"}},
            {"config": {"dataloader": "xyz"}},
            "xyz",
        ),
    ],
)
def test_patch(initial, patch, expected):
    metadata = MetadataFactory(initial)
    assert metadata._metadata == initial

    metadata.patch(patch)
    assert metadata._metadata["config"]["dataloader"] == expected


@pytest.mark.parametrize(
    "initial, patch, expected_new_keys",
    [
        # updating an existing leaf does not create any new key
        (
            {"config": {"dataloader": {"dataset": "abc"}}},
            {"config": {"dataloader": {"dataset": "xyz"}}},
            [],
        ),
        # a new nested subtree is reported by its top-most new key only
        (
            {"config": {"dataloader": {"dataset": "abc"}}},
            {"config": {"dataloader": {"something": {"else": "123"}}}},
            ["config.dataloader.something"],
        ),
        # a new leaf alongside an existing one is reported on its own
        (
            {"a": {"b": 1, "c": 2}},
            {"a": {"c": 3, "d": 4}},
            ["a.d"],
        ),
        # a brand-new top-level key is reported
        (
            {"a": 1},
            {"b": 2},
            ["b"],
        ),
    ],
)
def test_patch_returns_new_keys(initial, patch, expected_new_keys):
    metadata = MetadataFactory(initial)
    new_keys = metadata.patch(patch)
    assert new_keys == expected_new_keys


def test_constant_fields_patch():
    model_metadata = mock_load_metadata("unit/checkpoints/atmos.json", supporting_arrays=False)
    metadata = MetadataFactory(model_metadata)

    fields = ["z", "sdor", "slor", "lsm"]
    metadata.patch({"dataset": {"constant_fields": fields}})
    assert metadata._metadata["dataset"]["constant_fields"] == fields

    # check that the rest of the metadata is still the same after patching
    metadata._metadata["dataset"].pop("constant_fields")
    assert model_metadata == metadata._metadata


def test_metadata_factory():
    single_metadata = mock_load_metadata("unit/checkpoints/atmos.json", supporting_arrays=False)
    multi_metadata = mock_load_metadata("unit/checkpoints/multi-single.json", supporting_arrays=False)

    assert isinstance(MetadataFactory(single_metadata), SingleDatasetMetadata)
    assert isinstance(MetadataFactory(multi_metadata), MultiDatasetMetadata)


def test_multi_metadata():
    multi_metadata = mock_load_metadata("unit/checkpoints/multi-single.json", supporting_arrays=False)
    metadata = MultiDatasetMetadata(multi_metadata)
    base_metadata = super(MultiDatasetMetadata, MultiDatasetMetadata(multi_metadata))

    assert metadata.dataset_names == ["data"]

    # check that multi-dataset metadata derived from the new `metadata_inference` matches the legacy metadata
    for property in [
        "timestep",
        "variable_to_input_tensor_index",
        "variable_to_output_tensor_index",
        "input_tensor_index_to_variable",
        "output_tensor_index_to_variable",
    ]:
        assert getattr(metadata, property) == getattr(base_metadata, property)

    for function in ["variable_categories"]:
        assert getattr(metadata, function)() == getattr(base_metadata, function)()


def test_open_dataset_args_kwargs_removes_unsupported_keys():
    """Test that trajectory key is removed from kwargs but frequency and drop are kept."""
    # Load a real checkpoint and patch it with the trajectory key
    model_metadata = mock_load_metadata("unit/checkpoints/atmos.json", supporting_arrays=False)

    # Add dataloader config with trajectory key that should be removed
    model_metadata["config"]["dataloader"] = {
        "training": {
            "dataset": "test_dataset",
            "start": 2021,
            "end": 2021,
            "frequency": "6h",
            "drop": [],
            "trajectory": None,
        }
    }

    metadata = MetadataFactory(model_metadata)

    # Get the args and kwargs
    args, kwargs = metadata.open_dataset_args_kwargs(use_original_paths=True, from_dataloader="training")

    # Verify that trajectory is removed
    assert "trajectory" not in kwargs

    # Verify that frequency and drop are kept (they are valid parameters)
    assert kwargs.get("frequency") == "6h"
    assert kwargs.get("drop") == []

    # Verify that other keys are still present
    assert kwargs.get("dataset") == "test_dataset"
    assert kwargs.get("start") == 2021
    assert kwargs.get("end") == 2021


def test_open_dataset_args_kwargs_removes_unsupported_keys_multi_dataset():
    """Test that trajectory key is removed from kwargs but frequency and drop are kept for multi-dataset."""
    # Load a multi-dataset checkpoint and patch it with the trajectory key
    model_metadata = mock_load_metadata("unit/checkpoints/multi-single.json", supporting_arrays=False)

    # Add dataloader config with trajectory key that should be removed for multi-dataset structure
    model_metadata["config"]["dataloader"] = {
        "training": {
            "datasets": {
                "data": {
                    "dataset": "test_dataset_multi",
                    "start": 2022,
                    "end": 2022,
                    "frequency": "12h",
                    "drop": ["var1"],
                    "trajectory": None,
                }
            }
        }
    }

    metadata = MetadataFactory(model_metadata)

    # Get the args and kwargs
    args, kwargs = metadata.open_dataset_args_kwargs(use_original_paths=True, from_dataloader="training")

    # Verify that trajectory is removed
    assert "trajectory" not in kwargs

    # Verify that frequency and drop are kept (they are valid parameters)
    assert kwargs.get("frequency") == "12h"
    assert kwargs.get("drop") == ["var1"]

    # Verify that other keys are still present
    assert kwargs.get("dataset") == "test_dataset_multi"
    assert kwargs.get("start") == 2022
    assert kwargs.get("end") == 2022


def test_open_dataset_args_kwargs_keeps_dots_in_names():
    """Test that only dataset paths are reduced to their names when not using the original paths."""
    model_metadata = mock_load_metadata("unit/checkpoints/atmos.json", supporting_arrays=False)
    model_metadata["config"]["dataloader"] = {
        "training": {
            "dataset": {
                "cutout": [
                    {"dataset": "/data/lam-v1.0.zarr"},
                    {"dataset": "global-v1.0", "select": ["2t", "tp_0.5"]},
                ]
            }
        }
    }

    metadata = MetadataFactory(model_metadata)
    args, kwargs = metadata.open_dataset_args_kwargs(use_original_paths=False, from_dataloader="training")

    assert kwargs["dataset"] == {
        "cutout": [
            {"dataset": "lam-v1.0"},
            {"dataset": "global-v1.0", "select": ["2t", "tp_0.5"]},
        ]
    }


@pytest.mark.parametrize(
    "typed_variables, field_metadata, expected_name",
    [
        # regular case: the GRIB `param` already matches the checkpoint variable name
        pytest.param(
            {"z": z},
            {"param": "z", "levelist": None, "levtype": "sfc"},
            "z",
            id="regular-surface",
        ),
        pytest.param(
            {"w_100": w_100},
            {"param": "w", "levelist": 100, "levtype": "pl"},
            "w_100",
            id="regular-pressure",
        ),
        # renamed case: the GRIB `param` differs from the checkpoint variable name
        pytest.param(
            {"z": z_renamed},
            {"param": "FIS", "levelist": None, "levtype": "sfc"},
            "z",
            id="renamed-surface",
        ),
        pytest.param(
            {"z_100": z_100_renamed},
            {"param": "FI", "levelist": 100, "levtype": "pl"},
            "z_100",
            id="renamed-pressure",
        ),
        # ambiguous case: two different variable names share the same (param, level)
        # key, so the override map must drop that key and fall back to the plain
        # param name instead of arbitrarily picking one of the ambiguous names
        pytest.param(
            {"z": z, "z_alias": z},
            {"param": "z", "levelist": None, "levtype": "sfc"},
            "z",
            id="ambiguous-collision-falls-back-to-param",
        ),
    ],
)
def test_default_namer(typed_variables, field_metadata, expected_name):
    # Bypass Metadata.__init__ (which expects a real checkpoint) and set
    # `typed_variables` directly: it's a cached_property, so assigning it on
    # the instance overrides the cache.
    metadata = Metadata.__new__(Metadata)
    metadata.typed_variables = typed_variables
    # No `variable_naming`/`remapping` in the dataset: exercise the legacy fallback namer
    metadata._metadata = DotDict({"dataset": {}})

    namer = metadata.default_namer()

    assert namer(None, field_metadata) == expected_name
