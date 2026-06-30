# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


"""Code to wrap and unwrap state dictionaries into earthkit.data field lists. So that we can pass them through anemoi-transorm filters."""

import datetime
import logging
from collections.abc import Callable
from typing import Any

from anemoi.transform import Field
from anemoi.transform import FieldList

from anemoi.inference.fields import LABEL_TYPES
from anemoi.inference.fields import field_from_grib_keys
from anemoi.inference.fields import get_metadata_dict
from anemoi.inference.types import State

LOG = logging.getLogger(__name__)


def _create_state_field(name: str, values: FloatArray, state: State) -> Field:
    """Create an earthkit Field from a state field.

    Parameters
    ----------
    name : str
        The name of the field.
    values : FloatArray
        The values of the field.
    state : State
        The state information associated with the field.

    Returns
    -------
    Field
        The created field.
    """
    labels = {"name": name}
    # Add serialisable state entries as labels
    for k, v in state.items():
        if isinstance(v, (str, int, float, bool)):
            labels[k] = v

    return Field.from_components(
        values=values,
        parameter={"variable": name},
        labels=labels,
    )


# Keep StateField as a marker so unwrap_state can detect pass-through fields
class _StateFieldMarker:
    """Marker to identify fields created from state dictionaries."""

    pass


def wrap_state(state: State) -> FieldList:
    """Transform a state dictionary into an earthkit.data field list.

    Parameters
    ----------
    state : Dict[str, Any]
        The state dictionary to be transformed.
    typed_variables : dict[str, Variable]
        Metadata for the variables in the state.

    Returns
    -------
    FieldList
        The transformed field list.
    """
    assert isinstance(state["date"], datetime.datetime)  # Only works on single dates for now

    # Scalar state entries travel with every field, as they did when the state was
    # wrapped in a flat metadata dictionary.
    state_labels = {k: v for k, v in state.items() if isinstance(v, LABEL_TYPES)}

    # The grid of the state, so grid-dependent anemoi-transform filters (e.g. night_mask) work on the fields.
    # earthkit-data checks it against the values, so it is only given to fields holding one value per grid
    # point (not to fields holding several input steps).
    latitudes, longitudes = state.get("latitudes"), state.get("longitudes")

    def geography(values: Any) -> dict[str, Any] | None:
        if latitudes is None or longitudes is None or np.size(values) != np.size(latitudes):
            return None
        return {"latitudes": latitudes, "longitudes": longitudes}

    fields = [
        field_from_grib_keys(
            values,
            typed_variables[name].grib_keys,
            name=name,
            valid_datetime=state["date"],
            geography=geography(values),
            labels=state_labels,
        )
        for name, values in state["fields"].items()
    ]
    return ekd.create_fieldlist(fields)


def unwrap_state(fields: FieldList, state: State, namer: Callable) -> State:
    """Transform a earthkit.data field list into a state dictionary.

    Parameters
    ----------
    fields : FieldList
        The field list to be transformed.
    state : State
        The original state dictionary.
    namer : Callable
        A function to generate new field names.
    flatten : bool, optional
        Whether to flatten the field values. Defaults to True.

    Returns
    -------
    Dict[str, Any]
        The transformed state dictionary.
    """
    new_fields = {}

    # namer(field: Field, metadata: Dict[str, Any]) -> str:

    for n in fields:
        name = namer(n, get_metadata_dict(n))
        new_fields[name] = n.to_numpy(flatten=flatten)

    state = state.copy()
    state["fields"] = new_fields

    return state
