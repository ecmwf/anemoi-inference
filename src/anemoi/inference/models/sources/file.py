# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


from pathlib import Path

from . import ModelSource, model_source_registry


@model_source_registry.register("file")
class FileModelSource(ModelSource):
    def __init__(self, path: str):
        self._path = Path(path)

    @property
    def path(self) -> Path:
        if not self._path.exists():
            raise FileNotFoundError(f"Path does not exist: {self._path}")
        return self._path

    def __repr__(self):
        return f"FileModelSource(path={self._path})"
