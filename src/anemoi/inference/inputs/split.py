# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import copy
import logging
from typing import Any

from anemoi.inference.context import Context
from anemoi.inference.metadata import Metadata
from anemoi.inference.state import combine_states
from anemoi.inference.types import DataRequest
from anemoi.inference.types import Date
from anemoi.inference.types import State

from ..input import Input
from . import create_input, input_registry

LOG = logging.getLogger(__name__)


@input_registry.register("split")
# @main_argument("splits")
class SplitInput(Input):
    trace_name = "split input"

    def __init__(self, context: Context, metadata: Metadata, *splits, **kwargs: Any) -> None:

        all_variables = set(kwargs.get("variables"))
        assert all_variables is not None, "variables must be provided for split input"

        self.splits = {}

        default = None
        seen = set()

        for s in splits:
            assert isinstance(s, dict), "each split must be a dictionary"

            if "default" in s:
                default = s["source"]
                continue

            assert "source" in s, "each split must have a 'source' key"
            assert "variables" in s, "each split must have a 'variables' key"

            vars = s["variables"]

            if not isinstance(vars, list):
                vars = [vars]

            vars = set(vars)

            if not set(vars) <= all_variables:
                LOG.warning(f"Variables {vars} in split {s} are not in the requested variables {all_variables}")
                vars = all_variables & vars

            if not vars:
                LOG.warning(f"No valid variables in split {s}, skipping")
                continue

            self.splits[tuple(sorted(vars))] = create_input(
                context,
                s["source"],
                metadata,
                variables=list(vars),
                purpose=s.get("purpose"),
            )

            seen |= vars

        all_variables -= seen

        for i, vars1 in enumerate(splits):
            vars1 = set(vars1.get("variables", []))
            for j, vars2 in enumerate(splits):
                vars2 = set(vars2.get("variables", []))
                if i == j:
                    continue
                if not vars1.isdisjoint(vars2):
                    raise ValueError(f"Splits {vars1} and {vars2} overlap in variables {vars1 & vars2}")

        if all_variables:
            if default is None:
                raise ValueError(f"Variables {all_variables} not covered by any split and no default provided")

            LOG.debug(f"Variables {all_variables} not covered by any split, using default {default}")

            self.splits[tuple(sorted(all_variables))] = create_input(
                context,
                default,
                metadata,
                variables=sorted(all_variables),
                purpose=kwargs.get("purpose"),
            )

        self.splits = list(self.splits.values())

        super().__init__(context, metadata, **kwargs)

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

        # TODO: Consider caching the result
        states = [split.create_input_state(dates=dates, **kwargs) for split in self.splits]

        if len(states) == 1:
            state = states[0]
        else:
            state = combine_states(*states)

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

        states = [split.load_forcings_state(dates=dates, current_state=current_state) for split in self.splits]
        if len(states) == 1:
            state = states[0]
        else:
            state = combine_states(*states)

        state["date"] = dates[-1]
        state["_input"] = self

        return state

    def patch_data_request(self, request: DataRequest) -> list[DataRequest]:
        """Patch the data request, partitioning its params between the splits.

        Params that no split retrieves are kept in an unpatched request.

        Parameters
        ----------
        request : DataRequest
            The data request to patch.

        Returns
        -------
        list[DataRequest]
            The patched data requests.
        """
        param = request.get("param")
        params = [param] if isinstance(param, str) else list(param or [])
        if not params:
            return [request]

        patched: list[DataRequest] = []
        claimed: set[str] = set()

        for split in self.splits:
            # The request has MARS params, the variables of a split are model names (e.g. ``q_500``)
            variables_metadata = getattr(getattr(split, "metadata", None), "variables_metadata", None) or {}
            own = set()
            for variable in split.variables:
                mars_param = (variables_metadata.get(variable) or {}).get("mars", {}).get("param")
                own.add(variable if mars_param is None else mars_param)

            subset = [p for p in params if p in own]
            if not subset:
                continue

            claimed.update(subset)
            child_request = copy.deepcopy(request)
            child_request["param"] = subset[0] if isinstance(param, str) else subset
            patched.extend(split.patch_data_request(child_request))

        unclaimed = [p for p in params if p not in claimed]
        if unclaimed:
            rest = copy.deepcopy(request)
            rest["param"] = unclaimed[0] if isinstance(param, str) else unclaimed
            patched.append(rest)

        return patched
