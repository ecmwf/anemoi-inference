# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#
import logging
from abc import ABC
from abc import abstractmethod
from functools import cached_property
from typing import TYPE_CHECKING
from typing import Any

from anemoi.inference.pre_processors import create_pre_processor
from anemoi.inference.processor import Processor
from anemoi.inference.types import DataRequest
from anemoi.inference.types import Date
from anemoi.inference.types import ProcessorConfig
from anemoi.inference.types import State
from anemoi.inference.variables import Variables

if TYPE_CHECKING:
    from datetime import datetime

    from anemoi.inference.context import Context
    from anemoi.inference.metadata import Metadata

LOG = logging.getLogger(__name__)


class Input(ABC):
    """Abstract base class for input handling."""

    trace_name = "????"  # Override in subclass

    def __init__(
        self,
        context: "Context",
        metadata: "Metadata",
        *,
        variables: list[str] | None = None,
        pre_processors: list[ProcessorConfig] | None = None,
        purpose: str | None = None,
    ) -> None:
        """Initialise the Input object.

        Parameters
        ----------
        context : Context
            The context for the input.
        metadata : Metadata
            Metadata corresponding to the dataset this input is handling.
        variables : list of str or None
            List of variable names to be handled by the input, or None for all available variables.
        pre_processors : list of ProcessorConfig or None, optional
            List of pre-processors to apply to the input. If None, no pre-processing is performed.
        purpose : str or None, optional
            The purpose of the input (e.g., 'forcings', 'constants'). Used for debugging and logging.
        """
        self.context = context
        self.metadata = metadata
        self.dataset_name = metadata.dataset_name
        self.reference_date = context.reference_date
        self._pre_processor_confs = pre_processors or []

        if variables is None:
            variables = Variables(metadata).default_input_variables()

        assert isinstance(variables, list), "variables must be a list of strings"
        self.variables = variables
        self.purpose = purpose

    @cached_property
    def _inner_pre_processors(self) -> list[Processor]:
        """Return the inner-level pre-processors, configured on this input."""
        return [create_pre_processor(self.context, processor, self.metadata) for processor in self._pre_processor_confs]

    @cached_property
    def pre_processors(self) -> list[Processor]:
        """Return pre-processors."""

        # inner-level pre-processors
        processors = list(self._inner_pre_processors)

        # top-level pre-processors
        if hasattr(self.context, "pre_processors"):
            processors.extend(self.context.pre_processors[self.dataset_name])

        LOG.info(f"[{self.dataset_name}] Inner pre-processors: {processors}")
        return processors

    def pre_process(self, x: Any) -> Any:
        """Run pre-processors.

        Parameters
        ----------
        x : Any
            Input to pre-process.

        Return
        ------
        Any
            Pre-processed input
        """
        for processor in self.pre_processors:
            LOG.info("Processing with %s", processor)
            x = processor.process(x)
        return x

    def __repr__(self) -> str:
        """Return a string representation of the Input object.

        Returns
        -------
        str
            The string representation of the Input object.
        """
        if self.purpose is None:
            return f"{self.__class__.__name__}(variables={self.variables})"
        else:
            return f"{self.__class__.__name__}({self.purpose})"

    @abstractmethod
    def create_input_state(self, *, dates: list[Date], **kwargs) -> State:
        """Create the input state dictionary.

        Parameters
        ----------
        dates : list[Date]
            The list of dates for which to create the input state.
        **kwargs : Any
            Additional keyword arguments.

        Returns
        -------
        State
            The input state dictionary.
        """
        pass

    @abstractmethod
    def load_forcings_state(self, *, dates: list[Date], current_state: State) -> State:
        """Load forcings (constant and dynamic).

        Parameters
        ----------
        dates : List[Date]
            The list of dates for which to load the forcings.
        current_state : State
            The current state of the model.

        Returns
        -------
        State
            The updated state with the loaded forcings.
        """
        pass

    def input_variables(self) -> list[str]:
        """Return the list of input variables.

        Returns
        -------
        List[str]
            The list of input variables.
        """
        return list(self.metadata.variable_to_input_tensor_index.keys())

    def patch_data_request(self, request: DataRequest) -> list[DataRequest]:
        """Patch the data request.

        Applies the inner pre-processors, then the context pre-processors. Each processor is applied once.

        Parameters
        ----------
        request : DataRequest
            The data request.

        Returns
        -------
        list[DataRequest]
            The patched data requests, as a list since a processor may split a request into several.
        """
        requests = [request]

        # Inner pre-processors first, as in `pre_process`
        for processor in self._inner_pre_processors:
            requests = [out for req in requests for out in processor.patch_data_requests(req)]

        # The context applies its own pre-processors, so they are not applied again here
        if hasattr(self.context, "patch_data_request"):
            requests = [out for req in requests for out in self.context.patch_data_request(req, self.dataset_name)]

        return requests

    def set_private_attributes(self, state: State, value: Any) -> None:
        """Provide a way to a subclass to set private attributes in the state
        dictionary, that may be needed by the output object.

        Parameters
        ----------
        state : State
            The state dictionary.
        value : Any
            The value to set.
        """
        pass

    def default_initial_date(self) -> "datetime":
        """Return the initial date to use when none is given in the config
        (assuming a forecasting context).

        The runner calls this when `date` isn't set in the config or on the CLI.
        Each input decides how to pick the date: some read it from the data
        (e.g. the latest valid time in a file), others use a fixed rule
        (e.g. yesterday at 00:00), and some don't implement this method at all.
        """

        raise NotImplementedError(
            f"{self.__class__.__name__} can't automatically set the initial date. You must set the initialisation date explicitly in the config or CLI."
        )
