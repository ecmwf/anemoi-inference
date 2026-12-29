# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path

from anemoi.utils.checkpoints import load_metadata
from anemoi.utils.timer import Timer

from anemoi.inference.lazy import torch

LOG = logging.getLogger(__name__)


class BaseModelSource(ABC):
    """Abstract base class for model sources."""

    @property
    @abstractmethod
    def path(self) -> Path:
        """Return the path to the model source."""
        raise NotImplementedError()

    def load(self, device: "torch.device | None" = None):
        """Load the model from the source."""
        from anemoi.utils.humanize import bytes_to_human

        size = os.path.getsize(self.path)

        with Timer(f"Loading {self!r}") as t:
            LOG.info("Device is '%s'", device)
            LOG.info("Loading model from %s", self.path)

            model = torch.load(self.path, map_location=device, weights_only=False).to(device)

            LOG.info("Loading checkpoint: %s/s", bytes_to_human(size / t.elapsed))
            return model

    def load_metadata(self, supporting_arrays: bool = False) -> tuple[dict, dict]:
        """Load the metadata from the model source."""
        return load_metadata(str(self.path), supporting_arrays=supporting_arrays)  # type: ignore[reportReturnType]

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.path})"
