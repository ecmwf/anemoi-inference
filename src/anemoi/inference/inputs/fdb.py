# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging
from typing import Any

import earthkit.data as ekd

from anemoi.inference.context import Context
from anemoi.inference.metadata import Metadata
from anemoi.inference.types import DataRequest
from anemoi.inference.types import Date
from anemoi.inference.types import ProcessorConfig

from . import input_registry
from .ekd import RequestInput
from .grib import GribInput

LOG = logging.getLogger(__name__)


def retrieve(requests: list[dict[str, Any]], configs: dict | None = None) -> Any:
    """Send the requests to FDB.

    Parameters
    ----------
    requests : List[dict[str, Any]]
        The list of requests to be retrieved.
    configs : dict, optional
        The FDB configs to use.

    Returns
    -------
    Any
        The retrieved data.
    """

    sources: list = []
    for r in requests:
        LOG.debug("%s", r)
        sources.append(ekd.from_source("fdb", r, **configs or {}))
    return ekd.from_source("multi", sources).to_fieldlist()


@input_registry.register("fdb")
class FDBInput(GribInput, RequestInput):
    """Get input fields from FDB."""

    trace_name = "fdb"

    def __init__(
        self,
        context: Context,
        metadata: Metadata,
        *,
        fdb_config: dict | None = None,
        fdb_userconfig: dict | None = None,
        variables: list[str] | None = None,
        pre_processors: list[ProcessorConfig] | None = None,
        namer: Any | None = None,
        purpose: str | None = None,
        from_forecast: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialise the FDB input.

        Parameters
        ----------
        context : Context
            The context for the input.
        metadata : Metadata
            Metadata corresponding to the dataset this input is handling.
        fdb_config : dict, optional
            The FDB config to use.
        fdb_userconfig : dict, optional
            The FDB userconfig to use.
        variables : list[str] | None
            List of variables to be handled by the input, or None for a sensible default variables.
        pre_processors : list[ProcessorConfig], optional
            Pre-processors to apply to the retrieved data.
        namer : Optional[Any]
            Optional namer for the input.
        purpose : str, optional
            The purpose of the input.
        from_forecast: bool
            Whether to get data from a forecast, i.e. selecting from step.
        kwargs : dict, optional
            Additional keyword arguments for the request to FDB.
        """
        super().__init__(
            context,
            metadata,
            variables=variables,
            pre_processors=pre_processors,
            purpose=purpose,
            namer=namer,
            from_forecast=from_forecast or kwargs.get("type", None) == "fc",
        )
        self.kwargs = kwargs
        self.configs = {
            "config": fdb_config,
            "userconfig": fdb_userconfig,
            "stream": False,
        }
        # NOTE: this is a temporary workaround for #191 thus not documented
        self.param_id_map = kwargs.pop("param_id_map", {})

    def build_requests(self, variables: list[str], dates: list[Date]) -> list[DataRequest]:
        """Build the FDB requests, remapping param ids if configured.

        Parameters
        ----------
        variables : List[str]
            The list of variables to retrieve.
        dates : List[Date]
            The list of dates for which to retrieve the data.

        Returns
        -------
        list[DataRequest]
            The list of requests.
        """
        requests = self.metadata.mars_requests(
            variables=variables,
            dates=dates,
            use_grib_paramid=self.context.use_grib_paramid,
            patch_request=self.patch_data_request,
        )

        # NOTE: this is a temporary workaround for #191
        for request in requests:
            request["param"] = [self.param_id_map.get(p, p) for p in request["param"]]

        return requests

    def patch_data_request(self, request: DataRequest) -> list[DataRequest]:
        """Apply the keywords of the input to the expanded requests.

        Parameters
        ----------
        request : DataRequest
            The data request.

        Returns
        -------
        list[DataRequest]
            The patched data requests.
        """
        return [{**r, **self.kwargs} for r in super().patch_data_request(request)]

    def _retrieve(self, requests: list[DataRequest], **kwargs: Any) -> Any:
        """Retrieve data from FDB for the given requests.

        Parameters
        ----------
        requests : list[DataRequest]
            The list of requests to retrieve.
        **kwargs : Any
            Additional keyword arguments to pass to the retrieval function.

        Returns
        -------
        Any
            The retrieved data.
        """
        LOG.debug("FDB requests: %s", requests)

        return retrieve(requests=requests, configs=self.configs)
