# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from functools import cached_property
from pathlib import Path
from typing import Any

from . import ModelSource, model_source_registry

HUGGINGFACE_HUB_AVAILABLE = False
try:
    from huggingface_hub import hf_hub_download, snapshot_download  # type: ignore[reportMissingImports]

    HUGGINGFACE_HUB_AVAILABLE = True
except ImportError:
    HUGGINGFACE_HUB_AVAILABLE = False


@model_source_registry.register("huggingface")
class HuggingFaceModelSource(ModelSource):
    """A model source downloaded from the Hugging Face Hub."""

    def __init__(self, repo: str, filename: str | None = None, **kwargs: Any):
        """Initialise the source.

        Parameters
        ----------
        repo : str
            Repository ID on the hub, e.g. ``ecmwf/aifs-single-1.1``.
        filename : str, optional
            Specific file to download from the repository. If not given, the whole repository
            is downloaded and must contain exactly one ``.ckpt`` file.
        **kwargs : Any
            Further options forwarded to `huggingface_hub.hf_hub_download` (with ``filename``)
            or `huggingface_hub.snapshot_download`, e.g. ``revision``, ``cache_dir``,
            ``local_files_only`` or ``token``.
        """
        if not HUGGINGFACE_HUB_AVAILABLE:
            raise ImportError("Could not import `huggingface_hub`, please run `pip install huggingface_hub`.")

        if "repo_id" in kwargs:
            raise TypeError("The huggingface model source does not accept `repo_id`, use `repo` instead.")

        self.repo = repo
        self.filename = filename
        self._kwargs = kwargs

    @cached_property
    def path(self) -> Path:
        """Local path of the model, downloaded on first access."""
        return self._download_model()

    def __repr__(self):
        return f"HuggingFaceModelSource(repo={self.repo}, filename={self.filename})"

    def _download_model(self) -> Path:
        """Download the model from the Hugging Face Hub.

        Returns
        -------
        Path
            Path to the downloaded model.
        """
        huggingface_config: dict[str, Any] = {"repo_id": self.repo, **self._kwargs}

        if self.filename is not None:
            return Path(hf_hub_download(filename=self.filename, **huggingface_config))  # type: ignore[reportPossiblyUnboundVariable]

        repo_path = Path(snapshot_download(**huggingface_config))  # type: ignore[reportPossiblyUnboundVariable]
        ckpt_files = list(repo_path.glob("*.ckpt"))

        if len(ckpt_files) == 1:
            return ckpt_files[0]

        raise ValueError(
            f"None or multiple ckpt files found in repo, {ckpt_files}.\n"
            "Cannot pick one to load, please specify `filename`."
        )
