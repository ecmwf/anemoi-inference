# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from datetime import datetime
from datetime import timedelta
from typing import Any

import numpy as np
from anemoi.transform.fields import new_field_from_numpy
from anemoi.transform.fields import new_fieldlist_from_list
from anemoi.utils.dates import as_timedelta
from earthkit.data.utils.dates import to_datetime

from anemoi.inference.context import Context
from anemoi.inference.fields import get_metadata_dict
from anemoi.inference.inputs.utils import request_datetimes
from anemoi.inference.metadata import Metadata
from anemoi.inference.types import DataRequest
from anemoi.inference.types import State

from ..processor import Processor
from . import pre_processor_registry

LOG = logging.getLogger(__name__)

DEFAULT_CLIP_NEGATIVE = ("tp", "sf", "ssrd", "strd")


@pre_processor_registry.register("deaccumulate")
class Deaccumulate(Processor):
    """Turn accumulations from the start of a forecast into accumulations over a period.

    Each accumulated field valid at ``T`` becomes ``field(T) - field(T - period)``, both from the same run.
    """

    def __init__(
        self,
        context: Context,
        metadata: Metadata,
        *,
        params: list[str] | str | None = None,
        period: str | int | timedelta | None = None,
        clip_negative: list[str] | str | None = None,
    ) -> None:
        """Initialise the Deaccumulate processor.

        Parameters
        ----------
        context : Context
            The context in which the processor operates.
        metadata : Metadata
            Metadata corresponding to the dataset this processor is handling.
        params : list[str] | str | None
            The accumulated variables, by default those of the checkpoint.
        period : str | int | timedelta | None
            The accumulation period, a whole number of hours (e.g. ``"6h"``), by default the model time step.
        clip_negative : list[str] | str | None
            The variables whose negative differences are set to zero, by default ``tp``, ``sf``, ``ssrd``, ``strd``.
        """
        super().__init__(context, metadata)

        if isinstance(params, str):
            params = [params]
        if isinstance(clip_negative, str):
            clip_negative = [clip_negative]
        self.params = list(metadata.accumulations if params is None else params)
        self.clip_negative = set(DEFAULT_CLIP_NEGATIVE if clip_negative is None else clip_negative)

        period = metadata.timestep if period is None else period
        error = f"deaccumulate period must be a number of hours or a duration such as '12h', got {period!r}."
        if isinstance(period, bool) or not isinstance(period, (int, str, timedelta)):
            raise ValueError(error)
        try:
            delta = period if isinstance(period, timedelta) else as_timedelta(period)
        except (ValueError, AssertionError) as e:
            raise ValueError(error) from e
        seconds = delta.total_seconds()
        if seconds <= 0 or seconds % 3600 != 0:
            raise ValueError(f"deaccumulate period must be a positive whole number of hours, got {period!r}.")
        self.period = timedelta(hours=int(seconds // 3600))

    def __repr__(self) -> str:
        return f"Deaccumulate(params={self.params}, period={self.period})"

    def extra_valid_dates(self, dates: list[datetime]) -> list[datetime]:
        """Return the dates ``period`` before ``dates``, needed to difference the accumulations."""
        return [to_datetime(date) - self.period for date in dates]

    def patch_data_requests(self, data_request: DataRequest) -> list[DataRequest]:
        """Split the request into one for the other parameters, then one per accumulation window.

        Parameters
        ----------
        data_request : DataRequest
            The data request to be patched.

        Returns
        -------
        list[DataRequest]
            The requests, the accumulation windows carrying ``_datetimes`` and ``_window_end``.
        """
        if "param" not in data_request:
            return [data_request]

        # The accumulated variables as named in the requests
        variables = self.metadata.typed_variables
        mars_params = {str(getattr(variables.get(name), "param", None) or name) for name in self.params}

        params = data_request["param"]
        as_list = isinstance(params, (list, tuple, set))
        accumulated = [p for p in (params if as_list else [params]) if str(p) in mars_params]

        if not accumulated:
            return [data_request]

        others = [p for p in (params if as_list else [params]) if str(p) not in mars_params]

        requests: list[DataRequest] = []
        if others:
            requests.append({**data_request, "param": others if as_list else others[0]})

        for end in request_datetimes(data_request):
            start = end - self.period
            window = [start, end]
            requests.append(
                {
                    **data_request,
                    "param": accumulated if as_list else accumulated[0],
                    "date": sorted({d.strftime("%Y-%m-%d") for d in window}),
                    "time": sorted({d.strftime("%H%M") for d in window}),
                    "_datetimes": [d.isoformat() for d in window],
                    "_window_end": end.isoformat(),
                }
            )

        return requests

    def process(self, state: State) -> State:
        """Replace each accumulated field at ``T`` by ``field(T) - field(T - period)`` of the same run.

        Accumulated fields with no field ``period`` earlier in the same run are dropped.

        Parameters
        ----------
        state : State
            The state, with ``state["fields"]`` a FieldList.

        Returns
        -------
        State
            The state, with the de-accumulated fields.
        """
        namer = getattr(state.get("_input"), "_namer", None) or self.metadata.default_namer()
        accumulated = set(self.params)

        others = []
        index: dict[tuple[str, datetime, datetime], Any] = {}

        for field in state["fields"]:
            name = namer(field, get_metadata_dict(field))
            if name not in accumulated:
                others.append(field)
                continue
            key = (name, to_datetime(field.get("time.base_datetime")), to_datetime(field.get("time.valid_datetime")))
            index.setdefault(key, field)

        result = list(others)
        for (name, base, valid), field in index.items():
            earlier = index.get((name, base, valid - self.period))
            if earlier is None:
                continue

            data = field.to_numpy() - earlier.to_numpy()
            if name in self.clip_negative:
                data = np.maximum(data, 0.0)
            result.append(new_field_from_numpy(data, template=field))

        state = state.copy()
        state["fields"] = new_fieldlist_from_list(result)
        return state
