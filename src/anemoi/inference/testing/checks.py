# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from . import testing_registry

if TYPE_CHECKING:
    from anemoi.transform.variables import Variable

    from anemoi.inference.metadata import InferenceMetadata

LOG = logging.getLogger(__name__)

# checks here are used in the integration tests and can be reused in other test suites
# checks must use keyword arguments only and must have a **kwargs


@testing_registry.register("check_grib")
def check_grib(
    *,
    file: Path,
    expected_variables: list["Variable"],
    grib_keys: dict = {},
    check_accum: str | None = None,
    check_nans=False,
    reference_date: str = None,
    **kwargs,
) -> None:
    LOG.info(f"Checking GRIB file: {file}")
    import earthkit.data as ekd
    import numpy as np
    from earthkit.data.utils.dates import to_datetime

    ds = ekd.from_source("file", file).to_fieldlist()

    assert len(ds) > 0, "No fields found in the GRIB file."

    params = set(ds.metadata("param"))
    expected_params = [var.param for var in expected_variables]
    assert set(expected_params) == params, (
        f"Expected parameters {set(expected_params)} do not match found parameters {params}."
    )

    for field in ds:
        for key, value in grib_keys.items():
            assert field.metadata(key) == value, f"Key {key} does not match expected value {value}."
        assert not np.all(field.to_numpy(flatten=True) == 0), f"Field {field} is zero."

        if check_nans:
            assert not any(np.isnan(field.to_numpy(flatten=True))), f"Field {field} contains NaN values."

    # check time continuity
    if reference_date:
        reference_date = to_datetime(reference_date)
        LOG.info(f"Using reference date: {reference_date}")

    fields = ds.sel(**{"parameter.variable": expected_params[0]})
    previous_field = fields[0]
    for field in fields[1:]:
        if reference_date:
            assert field.time.base_datetime().isoformat() == reference_date.isoformat()
            assert int(field.metadata("date")) == int(reference_date.strftime("%Y%m%d"))
            assert field.metadata("time") == reference_date.hour * 100
        assert (
            field.metadata("step") > previous_field.metadata("step")
            and field.time.valid_datetime() > previous_field.time.valid_datetime()
        ), (
            f"Field step {field.metadata('step')} (valid_time {field.time.valid_datetime()}) is not greater than previous field "
            f"step {previous_field.metadata('step')} (valid_time {previous_field.time.valid_datetime()})."
        )
        previous_field = field

    if not check_accum:
        return

    # check that the accumulation field is accumulating
    fields = list(ds.sel(**{"parameter.variable": check_accum}))
    if len(fields) < 2:
        raise ValueError(f"No fields found for accumulation check: {check_accum}")

    averages = [np.average(field.to_numpy(flatten=True)) for field in fields]
    assert all(curr > prev for prev, curr in zip(averages, averages[1:])), f"{check_accum} is not accumulating"


@testing_registry.register("check_grib_cutout")
def check_grib_cutout(
    *,
    file: Path,
    metadata: "InferenceMetadata",
    reference_grib: str,
    reference_datetime: str | None = None,
    mask="lam_0",
    **kwargs,
):
    """check shape and values of inner region against a reference GRIB"""

    LOG.info(f"Checking cutout: {file}")
    import earthkit.data as ekd
    import numpy as np

    ds = ekd.from_source("file", file).to_fieldlist()
    ref_ds = ekd.from_source("file", reference_grib).to_fieldlist()

    if not reference_datetime:
        reference_datetime = (
            ref_ds.order_by(**{"time.valid_datetime": "ascending"})[-1].time.valid_datetime().isoformat()
        )

    assert len(ds) > 0, "No fields found in the output GRIB file."
    assert len(ref_ds) > 0, "No fields found in the reference GRIB file."

    mask_name = f"{mask}/cutout_mask"
    mask = metadata.dataset_view.arrays.get(mask_name)
    assert mask is not None, f"No supporting array `{mask_name}` in the checkpoint."
    prognostic_variables = metadata.select_variables(include=["prognostic"])
    prognostic_params = [
        var.param for var in metadata.dataset_view.data.typed_variables().values() if var.name in prognostic_variables
    ]

    for param in prognostic_params:
        fields = ds.sel(**{"parameter.variable": param})
        ref_fields = ref_ds.sel(**{"parameter.variable": param, "time.valid_datetime": reference_datetime})

        assert len(fields) > 0, f"No fields found for variable {param} in output file."
        assert len(ref_fields) > 0, f"No fields found for variable {param} in reference file at {reference_datetime}."

        for field in fields:
            assert field.to_numpy(flatten=True).shape[-1] == np.sum(mask), (
                f"Variable {param} shape {field.shape[-1]} does not match mask size {np.sum(mask)}."
            )
            assert np.allclose(
                field.to_numpy(flatten=True),
                ref_fields.sel(**{"vertical.level": field.vertical.level()})[0].to_numpy(flatten=True),
            ), f"Variable {param} in LAM does not match reference data at {reference_datetime}."


@testing_registry.register("check_with_xarray")
def check_with_xarray(
    *,
    file: Path,
    expected_variables: list["Variable"],
    check_accum: str | None = None,
    check_nans=False,
    expected_time: int | None = None,
    expected_grid_points: int | None = None,
    **kwargs,
) -> None:
    LOG.info(f"Checking file: {file}")
    import numpy as np
    import xarray as xr

    ds = xr.open_dataset(file)

    assert len(ds.data_vars) > 0, "No data found in the xarray compatible file."
    assert len(ds.time) > 0, "No time steps found in the xarray compatible file."
    assert len(ds.time.where(ds.time.notnull(), drop=True)) > 0, "All time steps are NaN in the xarray compatible file."

    if expected_time is not None:
        assert len(ds.time) == expected_time, f"Expected {expected_time} time steps, but found {len(ds.time)}."

    if expected_grid_points is not None:
        assert len(ds.latitude) == len(ds.longitude) == expected_grid_points, (
            f"Expected {expected_grid_points} grid points, but found {len(ds.latitude)}."
        )

    # lat and lon are variables in the file, but they are not variables of the model so skip them
    skip = {"latitude", "longitude"}
    params = set(ds.data_vars) - skip
    expected_params = [var.name for var in expected_variables]
    assert set(expected_params) == params, (
        f"Expected parameters {set(expected_params)} do not match found parameters {params}."
    )

    for var in ds.data_vars:
        if var in skip:
            continue
        assert not np.all(ds[var].values == 0), f"Variable {var} is zero."

        if check_nans:
            assert not np.isnan(ds[var].values).any(), f"Variable {var} contains NaN values."

    if not check_accum:
        return

    data_vars = list(ds.data_vars[check_accum])
    if len(data_vars) < 2:
        raise ValueError(f"No variables found for accumulation check: {check_accum}")

    averages = [np.average(data.values) for data in data_vars]
    assert all(curr > prev for prev, curr in zip(averages, averages[1:])), f"{check_accum} is not accumulating"


@testing_registry.register("check_cutout_with_xarray")
def check_cutout_with_xarray(
    *,
    file: Path,
    metadata: "InferenceMetadata",
    mask="lam_0",
    reference_date: str = None,
    reference_dataset={},
    reference_file=None,
    **kwargs,
) -> None:
    LOG.info(f"Checking cutout: {file}")
    import numpy as np
    import xarray as xr

    ds = xr.open_dataset(file)

    # check shape of inner region against the mask in the checkpoint
    mask_name = f"{mask}/cutout_mask"
    mask = metadata.dataset_view.arrays.get(mask_name)
    assert mask is not None, f"No supporting array `{mask_name}` in the checkpoint."
    for var in ds.data_vars:
        assert ds[var].shape[-1] == np.sum(mask), (
            f"Variable {var} shape {ds[var].shape[-1]} does not match mask size {np.sum(mask)}."
        )

    # check that the extracted inner region matches the reference input dataset
    # the mock model passes input to output, values in the output file should match the input dataset at the reference date
    if reference_dataset:
        from anemoi.datasets import open_dataset

        ref_ds = open_dataset(**reference_dataset, start=reference_date, end=reference_date)

        for var in metadata.select_variables(include=["prognostic"]):
            assert var in ds.data_vars, f"Variable {var} not found in output file."
            ref_idx = ref_ds.name_to_index[var]
            # loop through time dimension
            for data in ds[var]:
                assert np.allclose(data.values, ref_ds[0, ref_idx, 0, :]), (
                    f"Variable {var} in output does not match reference data at {reference_date}."
                )
    elif reference_file:
        # check against a reference file, implement when needed
        raise NotImplementedError("Reference file check is not implemented yet.")


@testing_registry.register("check_boundary_forcings_with_xarray")
def check_boundary_forcings_with_xarray(
    *,
    file: Path,
    metadata: "InferenceMetadata",
    reference_dataset={},
    reference_file=None,
    **kwargs,
) -> None:
    LOG.info(f"Checking boundary forcings: {file}")

    # get boundary mask from checkpoint
    arrays = metadata.dataset_view.arrays
    LOG.info(f"Supporting arrays in checkpoint: {arrays.names}")
    if arrays.output_mask is None:
        LOG.warning("Boundary forcings check is trivial. Consider removing from test config.")
        return
    else:
        boundary_mask = ~arrays.output_mask

    import numpy as np
    import xarray as xr

    ds = xr.open_dataset(file)

    # check if boundary mask compatible with output
    n_grid = len(ds["latitude"].values)
    n_mask = len(boundary_mask)
    assert n_grid == n_mask, (
        f"Number of grid points ({n_grid}) does not match size of output mask in checkpoint ({n_mask})."
    )
    dates = ds["time"].astype("datetime64[s]").values
    freq = dates[1] - dates[0]
    if reference_dataset:
        from anemoi.datasets import open_dataset

        ref_ds = open_dataset(**reference_dataset, start=dates[0])
        ref_freq = np.timedelta64(ref_ds.frequency)
        ref_dates = ref_ds.dates.astype("datetime64[s]")
        step = freq // ref_freq

        # make sure all dates needed are present and we will step through them consistently
        assert set(dates[:-1]).issubset(ref_dates), f"Reference dataset is missing dates {set(dates) - set(ref_dates)}"
        assert step == freq / ref_freq, f"Frequency mismatch between output ({freq}) and reference ({ref_freq})"
        LOG.info(f"Inference output has a timestep that is {step} times that of the reference dataset.")

        if ref_ds.shape[2] != 1:
            raise NotImplementedError("Support for ensembles is not implemented yet.")
        ref_values = ref_ds[:, :, 0, :]

        # make sure we have the reference dataset on the output grid
        lats = ref_ds.latitudes
        lons = ref_ds.longitudes
        grid_indices = arrays.grid_indices
        if grid_indices is not None:
            LOG.info("Using grid indices for boundary forcings check.")
            ref_values = ref_values[:, :, grid_indices]
            lats = lats[grid_indices]
            lons = lons[grid_indices]
        assert np.allclose(lats, ds.latitude.values), "Latitudes don't match between output and reference."
        assert np.allclose(lons, ds.longitude.values), "Longitudes don't match between output and reference."

        # check boundary forcings
        # each inference step takes us from input i to output i
        # boundary forcings are applied to output i in the creation of input i+1
        # the current mock inference model simply passes the input, so output i+1 == input i+1
        # the boundary forcing applied on output i (ref dataset at i) appear thus directly in output i+1
        for var in metadata.select_variables(include=["prognostic"]):
            assert var in ds.data_vars, f"Variable {var} not found in output file."
            ref_idx = ref_ds.name_to_index[var]
            for i in range(len(dates) - 1):
                out = ds[var].isel(time=i + 1).values
                forcing = ref_values[i * step, ref_idx]
                assert np.allclose(out[boundary_mask], forcing[boundary_mask]), (
                    f"Boundary forcing for variable {var} does not match reference data at {ref_dates[i * step]}."
                )

    elif reference_file:
        # check against a reference file, implement when needed
        raise NotImplementedError("Reference file check is not implemented yet.")


@testing_registry.register("check_file_exist")
def check_file_exist(*, file: Path, **kwargs) -> None:
    LOG.info(f"Checking file exists: {file}")
    assert file.exists(), f"File {file} does not exist."
    assert file.stat().st_size > 0, f"File {file} is empty."


@testing_registry.register("check_files_in_directory")
def check_files_in_directory(*, file: Path, expected_files: int | None = None, **kwargs) -> None:
    LOG.info(f"Checking directory: {file}")
    assert file.exists() and file.is_dir(), f"Directory {file} does not exist or is not a directory."
    if expected_files is not None:
        actual_files = [f for f in file.iterdir() if f.is_file()]
        if expected_files < 0:
            assert len(actual_files) > 0, "Expected at least one file, but found none."
        else:
            assert len(actual_files) == expected_files, (
                f"Expected {expected_files} files, but found {len(actual_files)}."
            )
