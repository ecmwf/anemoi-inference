# (C) Copyright 2026- Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime
import logging
import math
from collections.abc import Generator

import numpy as np
from anemoi.utils.dates import frequency_to_timedelta as to_timedelta
from anemoi.utils.timer import Timer

from anemoi.inference.config.run import RunConfiguration
from anemoi.inference.lazy import torch
from anemoi.inference.profiler import ProfilingLabel
from anemoi.inference.runner import Runner
from anemoi.inference.types import FloatArray
from anemoi.inference.types import State

from . import runner_registry

LOG = logging.getLogger(__name__)


def snapshot_spacing(offsets: list[datetime.timedelta]) -> datetime.timedelta | None:
    """Return the gap between the valid times of one model call.

    Parameters
    ----------
    offsets : list[datetime.timedelta]
        The output offsets of one model call, as set in training.

    Returns
    -------
    datetime.timedelta | None
        The gap between successive offsets, or ``None`` for a single offset.

    Raises
    ------
    ValueError
        If the offsets are not increasing and evenly spaced.
    """
    if len(offsets) < 2:
        return None

    spacings = {later - earlier for earlier, later in zip(offsets, offsets[1:])}
    spacing = spacings.pop()
    if spacings or spacing <= datetime.timedelta(0):
        raise ValueError(
            f"The output offsets {[str(offset) for offset in offsets]} are not increasing and evenly spaced, "
            "so the spatial downscaler runner cannot step through them."
        )

    return spacing


def resolve_window(offsets: list[datetime.timedelta], configured: str | None) -> datetime.timedelta:
    """Return how far to advance between two successive model calls.

    By default the windows tile the span of one call, ``len(offsets) * spacing``, giving a continuous timeline.
    A configured window must be at least that span and a multiple of the spacing, so that every input date
    falls on the training data's time grid.

    Parameters
    ----------
    offsets : list[datetime.timedelta]
        The output offsets of one model call, as set in training.
    configured : str | None
        The configured window, e.g. ``"24h"``, or ``None`` to use the span of one call.

    Returns
    -------
    datetime.timedelta
        The window.

    Raises
    ------
    ValueError
        If the window is missing for a single offset, is not positive, is shorter than the span of one call,
        or is not a multiple of the spacing.
    """
    spacing = snapshot_spacing(offsets)
    span = None if spacing is None else len(offsets) * spacing

    if configured is None:
        if span is None:
            raise ValueError(
                "The spatial downscaler runner cannot derive how far to advance between model calls: the model "
                "was trained on a single offset. Set e.g. `runner: {spatial_downscaler: {window: 6h}}`."
            )
        return span

    window = to_timedelta(configured)
    if window <= datetime.timedelta(0):
        raise ValueError(f"The spatial downscaling window must be positive, got {configured!r}.")

    if span is None:
        return window

    if window < span:
        raise ValueError(
            f"A window of {window} is shorter than the {span} covered by one model call ({len(offsets)} offsets "
            f"at {spacing}), so successive calls would write the same valid time twice."
        )
    if window % spacing:
        raise ValueError(
            f"A window of {window} is not a multiple of the {spacing} spacing of the output offsets, so the "
            "inputs would be requested at times the input data is unlikely to have."
        )

    return window


@runner_registry.register("spatial_downscaler")
class SpatialDownscalerRunner(Runner):
    """Runner for a trained spatial downscaler, which predicts its output datasets at the valid times of its inputs.

    Each model call reads its inputs afresh at ``start + offset`` for every offset and predicts the outputs at the
    same times; nothing is fed back. Datasets without output variables are input only and are not written.
    """

    def __init__(self, config: RunConfiguration, window: str | None = None) -> None:
        """Initialise the spatial downscaler runner.

        Parameters
        ----------
        config : RunConfiguration
            The run configuration.
        window : str | None, optional
            How far to advance between two model calls, e.g. ``"24h"``. By default the span of one call.
        """
        super().__init__(config)

        offsets = self.checkpoint.output_offsets
        for dataset, metadata in self.checkpoint.multi_dataset_metadata.items():
            if list(metadata.lagged) != list(metadata.output_offsets):
                raise ValueError(
                    f"[{dataset}] The spatial downscaler runner needs equal input and output offsets, got "
                    f"{[str(o) for o in metadata.lagged]} and {[str(o) for o in metadata.output_offsets]}."
                )

        self.offsets = list(offsets)
        self.window = resolve_window(self.offsets, window)
        self.lead_time = to_timedelta(self.config.lead_time)
        # May be used by outputs to compute steps
        self.time_step = self.window

    def number_of_calls(self) -> int:
        """Return the number of model calls needed to cover the lead time.

        Returns
        -------
        int
            ``ceil(lead_time / window)``.
        """
        return math.ceil(self.lead_time / self.window)

    def valid_dates(self) -> list[datetime.datetime]:
        """Return the valid dates that are written, in order.

        Returns
        -------
        list[datetime.datetime]
            The valid dates of every call that are not after ``date + lead_time``.

        Raises
        ------
        ValueError
            If no date is set.
        """
        if self.reference_date is None:
            raise ValueError("The spatial downscaler runner requires a date set in the config or CLI.")

        end = self.reference_date + self.lead_time
        dates = (
            self.reference_date + call * self.window + offset
            for call in range(self.number_of_calls())
            for offset in self.offsets
        )
        return [date for date in dates if date <= end]

    def patch_data_request(self, request: dict, dataset_name: str) -> dict:
        """Request one initialisation time with a step for every valid date, for the `retrieve` command.

        Parameters
        ----------
        request : dict
            The data request.
        dataset_name : str
            The dataset the request is for.

        Returns
        -------
        dict
            The patched request.
        """
        request = super().patch_data_request(request.copy(), dataset_name)

        if self.reference_date is not None:
            request["date"] = self.reference_date.strftime("%Y-%m-%d")
            request["time"] = f"{self.reference_date.hour * 100:04d}"
            request["step"] = [int((date - self.reference_date).total_seconds() // 3600) for date in self.valid_dates()]

        return request

    def execute(self) -> None:
        """Run one model call per window and write the outputs, without an initial state."""
        if self.config.description is not None:
            LOG.info("%s", self.config.description)

        if self.reference_date is None:
            raise ValueError("The spatial downscaler runner requires a date set in the config or CLI.")

        end = self.reference_date + self.lead_time
        opened: set[str] = set()

        for call in range(self.number_of_calls()):
            start = self.reference_date + call * self.window
            LOG.info("Spatial downscaling call %s/%s starting at %s", call + 1, self.number_of_calls(), start)

            input_states: dict[str, State] = {}
            for dataset in self.tensor_handlers:
                dates = [start + offset for offset in self.checkpoint.multi_dataset_metadata[dataset].lagged]

                prognostic_state = self.prognostics_inputs[dataset].create_input_state(dates=dates)
                self._check_state(dataset, prognostic_state, "prognostics")

                constants_state = self.constant_forcings_inputs[dataset].create_input_state(dates=dates)
                self._check_state(dataset, constants_state, "constant_forcings")

                forcings_state = self.dynamic_forcings_inputs[dataset].create_input_state(dates=dates)
                self._check_state(dataset, forcings_state, "dynamic_forcings")

                input_states[dataset] = self._combine_states(prognostic_state, constants_state, forcings_state)
                # Input dates are `date + offset`, so the state is dated at the call's start, whatever
                # reference index the input used
                input_states[dataset]["date"] = start

            for states in self.run(input_states=input_states, lead_time=self.window):
                for dataset, state in states.items():
                    if not state["fields"] or state["date"] > end:
                        continue

                    for processor in self.post_processors[dataset]:
                        state = processor.process(state)

                    if dataset not in opened:
                        self.outputs[dataset].open(state)
                        opened.add(dataset)

                    self.outputs[dataset].write_state(state)

        for output in self.outputs.values():
            output.close()

    def forecast(
        self,
        lead_time: datetime.timedelta,
        input_tensors_numpy: dict[str, FloatArray],
        input_states: dict[str, State],
    ) -> Generator[dict[str, State], None, None]:
        """Downscale the input tensors of one model call, yielding one state per offset.

        Parameters
        ----------
        lead_time : datetime.timedelta
            Unused: one call covers its offsets.
        input_tensors_numpy : dict[str, FloatArray]
            The input tensors for each dataset, with shape (offsets, variables, values).
        input_states : dict[str, State]
            The input states for each dataset, dated at the first offset.

        Returns
        -------
        Generator[dict[str, State], None, None]
            The downscaled states for each dataset, one per offset; input-only datasets have no fields.
        """
        start = next(iter(input_states.values()))["date"]
        call = (start - self.reference_date) // self.window

        with torch.inference_mode():
            self.model.eval()

            input_tensors_torch = {
                dataset: torch.from_numpy(np.swapaxes(tensor, -2, -1)[np.newaxis, ...]).to(self.device)
                for dataset, tensor in input_tensors_numpy.items()
            }

            for dataset, handler in self.tensor_handlers.items():
                if self.verbosity > 0:
                    handler._print_input_tensor(f"[{dataset}] Input tensor", input_tensors_torch[dataset])
                if handler.trace:
                    handler.trace.write_input_tensor(
                        start,
                        call,
                        input_tensors_torch[dataset].cpu().numpy(),
                        handler.metadata.variable_to_input_tensor_index,
                        self.checkpoint.timestep,
                    )

            with (
                torch.autocast(device_type=self.device.type, dtype=self.autocast),
                ProfilingLabel("Predict step", self.use_profiler),
                Timer(f"Spatial downscaling ({start})"),
            ):
                y_pred = self.predict_step(
                    self.model,
                    input_tensors_torch,
                    input_states=input_states,
                    fcstep=call,
                    step=start - self.reference_date,
                    date=start,
                )

            # (batch, [time], ensemble, values, variables) -> (time, values, variables)
            outputs = {}
            for dataset, tensor in y_pred.items():
                if tensor.ndim == 4:
                    tensor = tensor.unsqueeze(1)
                outputs[dataset] = torch.squeeze(tensor, dim=(0, 2))

            for i, offset in enumerate(self.offsets):
                date = start + offset
                new_states: dict[str, State] = {}

                for dataset, handler in self.tensor_handlers.items():
                    new_state = input_states[dataset].copy()
                    new_state["fields"] = {}
                    new_state["date"] = date
                    new_state["step"] = date - self.reference_date
                    new_states[dataset] = new_state

                    if dataset not in outputs:
                        # Input-only dataset (no decoder)
                        continue

                    output = outputs[dataset][i]  # (values, variables)
                    for j in range(output.shape[1]):
                        new_state["fields"][handler.metadata.output_tensor_index_to_variable[j]] = output[:, j]

                    new_states[dataset], _ = self._apply_mid_processors(new_state, dataset)

                    if self.verbosity > 0:
                        handler._print_output_tensor(f"[{dataset}] Output tensor", output.cpu().numpy())
                    if handler.trace:
                        handler.trace.write_output_tensor(
                            date,
                            call,
                            output.cpu().numpy(),
                            handler.metadata.output_tensor_index_to_variable,
                            self.checkpoint.timestep,
                        )

                yield new_states
