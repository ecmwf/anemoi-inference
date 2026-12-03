# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
from typing import Any

from anemoi.utils.dates import as_datetime

from anemoi.inference.context import Context
from anemoi.inference.metadata import Metadata
from anemoi.inference.state import concat_states
from anemoi.inference.types import DataRequest
from anemoi.inference.types import Date
from anemoi.inference.types import State

from ..input import Input
from . import create_input, input_registry

LOG = logging.getLogger(__name__)


@input_registry.register("repeated-dates")
class RepeatedDatesInput(Input):
    """This class is identical to the one used to in anemoi-datasets/create
    It uses a source of constants (e.g. a source containing the bathymetry)
    available only for a given date and returns its content whever date
    is requested by the runner
    """

    trace_name = "repeated dates"

    def __init__(
        self, context: Context, metadata: Metadata, *, source: str, mode: str = "constant", **kwargs: Any
    ) -> None:

        self.date = kwargs.pop("date", None)
        assert self.date is not None, "date must be provided for repeated-dates input"

        self.date = as_datetime(self.date)

        self.mode = mode

        assert self.mode in ["constant"], f"Unknown mode {self.mode}"

        super().__init__(context, metadata, **kwargs)
        self.source = create_input(context, source, self.metadata, variables=self.variables, purpose=self.purpose)

    def create_input_state(self, *, dates: list[Date], ref_date_index=-1, **kwargs) -> State:
        """Create the input state for the repeated-dates input.

        Parameters
        ----------
        dates : list[Date]
            The dates for the input state.
        ref_date_index : int = -1
            The index in `dates` to use as reference date for the state.
        **kwargs : Any
            Additional keyword arguments.

        Returns
        -------
        State
            The created input state.
        """

        state = None

        for date in dates:
            s = self.source.create_input_state(dates=[self.date], **kwargs)

            s["_input"] = self
            s["date"] = date

            if state is None:
                state = s
            else:
                state = concat_states([state, s])

        state["_input"] = self
        state["date"] = dates[ref_date_index]

        return state

    def load_forcings_state(self, *, dates: list[Date], current_state: State) -> State:
        """Load the forcings state for repeated dates input.

        Parameters
        ----------
        dates : list[Date]
            The list of dates for which to repeat the fields.
        current_state : State
            The current state to use for loading.

        Returns
        -------
        State
            The loaded and repeated forcings state.
        """
        assert len(dates) > 0, "dates must not be empty for repeated dates input"

        state = None

        for date in dates:
            s = self.source.load_forcings_state(
                dates=[self.date],
                current_state=current_state,
            )
            s["_input"] = self
            s["date"] = date

            if state is None:
                state = s
            else:
                state = concat_states([state, s])

        state["date"] = dates[-1]
        state["_input"] = self

        return state

    def patch_data_request(self, request: DataRequest) -> list[DataRequest]:
        """Patch the data request for the repeated-dates input.

        Parameters
        ----------
        request : DataRequest
            The data request to patch.

        Returns
        -------
        list[DataRequest]
            The patched data requests, as given by the wrapped source.
        """
        return self.source.patch_data_request(request)
