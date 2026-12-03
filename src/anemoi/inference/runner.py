# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import datetime
import itertools
import json
import logging
import math
import os
import sys
import warnings
from collections.abc import Generator
from functools import cached_property
from typing import TYPE_CHECKING
from typing import Any
from typing import Union

import numpy as np
from anemoi.transform.variables import Variable
from anemoi.utils.config import DotDict
from anemoi.utils.dates import frequency_to_timedelta as to_timedelta
from anemoi.utils.logs import OnceLogger
from anemoi.utils.timer import Timer
from earthkit.data.utils.dates import to_datetime
from pydantic import BaseModel
from pydantic import ConfigDict

from anemoi.inference.config.run import RunConfiguration
from anemoi.inference.config.utils import input_types_config, multi_datasets_config
from anemoi.inference.device import get_available_device
from anemoi.inference.input import Input
from anemoi.inference.inputs import create_input
from anemoi.inference.lazy import torch
from anemoi.inference.metadata import Metadata
from anemoi.inference.mid_processors import create_mid_processor
from anemoi.inference.output import Output
from anemoi.inference.outputs import create_output
from anemoi.inference.post_processors import create_post_processor
from anemoi.inference.pre_processors import create_pre_processor
from anemoi.inference.processor import Processor
from anemoi.inference.tensors import TensorHandler
from anemoi.inference.types import DataRequest
from anemoi.inference.types import Date
from anemoi.inference.types import FloatArray
from anemoi.inference.types import InputKind
from anemoi.inference.types import State

from .checkpoint import Checkpoint
from .context import Context
from .precisions import PRECISIONS
from .profiler import ProfilingLabel, ProfilingRunner
from .variables import Variables

if TYPE_CHECKING:
    from anemoi.inference.runners.parallel import ParallelRunnerMixin

LOG = logging.getLogger(__name__)
LOG_ONCE = OnceLogger(LOG)


class RunnerClasses(BaseModel):
    """Configurable class types used by the Runner.
    Child runners can override these with different classes.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    tensor_handler: type[TensorHandler] = TensorHandler
    checkpoint: type[Checkpoint] = Checkpoint
    metadata: type[Metadata] = Metadata


class Runner(Context):
    """A runner is responsible for running a model.
    This class provides the default forecaster implementation with rollout.
    """

    def __init__(self, config: RunConfiguration, *, classes: RunnerClasses | None = None) -> None:
        self._device = config.device

        self.deterministic = config.deterministic
        if self.deterministic:
            # Stop cuBLAS from using algorithms that are not deterministic.
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
            # use_deterministic_algorithms(True) also fills each new uninitialised tensor
            # (CPU and GPU) with NaN. This fill adds approximately 30% to the end-to-end
            # runtime and does not change the output. Thus, do not fill the memory.
            torch.utils.deterministic.fill_uninitialized_memory = False
            LOG.info("Deterministic mode is on")

        if config.seed is not None:
            seed = config.seed
        elif self.deterministic:
            # define the seed if it is not explicitly set
            seed = 42
        else:
            seed = torch.initial_seed()
        torch.manual_seed(seed)

        LOG.info(f"Using {self.__class__.__name__} runner, device={self.device}, seed={seed}")

        classes = classes or RunnerClasses()
        self.classes = classes

        config = DotDict(config.model_dump())  # type: ignore
        self.config = config

        self._checkpoint = classes.checkpoint(
            config.checkpoint,
            metadata_base=classes.metadata,
            patch_metadata=config.patch_metadata,
        )

        # override the default values set in `Context`
        self.verbosity = config.verbosity
        self.allow_nans = config.allow_nans
        self.use_grib_paramid = config.use_grib_paramid
        self.development_hacks = config.development_hacks
        self.hacks = bool(config.development_hacks)
        self.output_frequency = config.output_frequency
        self.write_initial_state = config.write_initial_state
        self.initial_state_categories = config.initial_state_categories
        self.use_profiler = config.use_profiler

        # other attributes derived from config or metadata
        self.typed_variables = {k: Variable.from_dict(k, v) for k, v in config.typed_variables.items()}
        self.preload_checkpoint = config.preload_checkpoint
        self.preload_buffer_size = config.preload_buffer_size
        self.precision = config.precision
        self.reference_date = config.date if hasattr(config, "date") else None

        self.quiet: set[str] = set()  # So we don't repeat the same warning multiple times

        # processors, I/O and tensor handlers for each dataset in the checkpoint
        self.pre_processors: dict[str, list[Processor]] = {}
        self.mid_processors: dict[str, list[Processor]] = {}
        self.post_processors: dict[str, list[Processor]] = {}
        self.tensor_handlers: dict[str, TensorHandler] = {}
        self.prognostics_inputs: dict[str, Input] = {}
        self.constant_forcings_inputs: dict[str, Input] = {}
        self.dynamic_forcings_inputs: dict[str, Input] = {}
        self.boundary_forcings_inputs: dict[str, Input] = {}
        self.outputs: dict[str, Output] = {}

        multi_metadata = self.checkpoint.multi_dataset_metadata
        self.dataset_names = list(multi_metadata.keys())

        LOG.info(
            "Dataset(s): %s",
            ", ".join(
                f"`{dataset}`{'' if metadata.multi_dataset else ' (legacy metadata)'}"
                for dataset, metadata in multi_metadata.items()
            ),
        )

        for dataset, metadata in multi_metadata.items():
            self.pre_processors[dataset] = self.create_pre_processors(dataset, metadata)
            self.post_processors[dataset] = self.create_post_processors(dataset, metadata)
            self.mid_processors[dataset] = self.create_mid_processors(dataset, metadata)
            self.prognostics_inputs[dataset] = self.create_input("prognostics", dataset, metadata)
            self.constant_forcings_inputs[dataset] = self.create_input("constant_forcings", dataset, metadata)
            self.dynamic_forcings_inputs[dataset] = self.create_input("dynamic_forcings", dataset, metadata)
            self.boundary_forcings_inputs[dataset] = self.create_input("boundary_forcings", dataset, metadata)
            self.outputs[dataset] = self.create_output(dataset, metadata)

            self.tensor_handlers[dataset] = classes.tensor_handler(
                self,
                metadata=metadata,
                constant_forcings_input=self.constant_forcings_inputs[dataset],
                dynamic_forcings_input=self.dynamic_forcings_inputs[dataset],
                boundary_forcings_input=self.boundary_forcings_inputs[dataset],
                trace_path=multi_datasets_config(config.trace_path, dataset, self.dataset_names),
            )

            if self.verbosity > 2:
                logging.basicConfig(level=logging.DEBUG)
                for logger_name in logging.root.manager.loggerDict:
                    logging.getLogger(logger_name).setLevel(logging.DEBUG)

                metadata.print_indices()

            if self.verbosity > 1:
                from rich.console import Console
                from rich.table import Table

                console = Console(file=sys.stderr)
                table = Table(title=f"\\[{metadata.dataset_name}] Variable units categories")
                table.add_column("Variable", no_wrap=True)
                table.add_column("Units", no_wrap=True)
                table.add_column("Categories", no_wrap=True)

                for variable, categories in metadata.variable_categories().items():
                    typed_variable = metadata.typed_variables.get(variable)
                    units = typed_variable.units if typed_variable is not None else "N/A"
                    table.add_row(variable, str(units), ", ".join(categories))

                console.print(table)

    @property
    def checkpoint(self) -> Checkpoint:
        """Returns
        ----------
        Checkpoint
            The checkpoint object.
        """
        return self._checkpoint

    @property
    def device(self) -> "torch.device":
        if self._device is None:
            self._device = get_available_device()
        elif isinstance(self._device, str):
            self._device = torch.device(self._device)
        return self._device

    @device.setter
    def device(self, value: "torch.device | str") -> None:
        """Set the device for the runner."""
        if isinstance(value, str):
            value = torch.device(value)
        self._device = value

    def run(
        self, *, input_states: dict[str, State], lead_time: str | int | datetime.timedelta, return_numpy: bool = True
    ) -> Generator[dict[str, State], None, None]:
        """Run the model.

        Parameters
        ----------
        input_states : dict[str, State]
            The input states for each dataset.
        lead_time : Union[str, int, datetime.timedelta]
            The lead time.
        return_numpy : bool, optional
            Whether to return the output state fields as numpy arrays, by default True.
            Otherwise, it will return torch tensors.

        Returns
        -------
        Generator[dict[str, State], None, None]
            The forecasted states.
        """
        # Shallow copy to avoid modifying the user's input state
        input_states = {dataset: state.copy() for dataset, state in input_states.items()}
        for dataset in input_states:
            input_states[dataset]["fields"] = input_states[dataset]["fields"].copy()
            LOG.info("-" * 80)
            LOG.info(f"[{dataset}] Input state:")
            LOG.info(f"  {list(input_states[dataset]['fields'].keys())}")

        if self.reference_date is None:
            self.reference_date = next(iter(input_states.values()))["date"]

        lead_time = to_timedelta(lead_time)

        with ProfilingRunner(self.use_profiler):
            with ProfilingLabel("Prepare input tensor", self.use_profiler):
                input_tensors = {
                    dataset: handler.prepare_input_tensor(input_states[dataset])
                    for dataset, handler in self.tensor_handlers.items()
                }

            try:
                yield from self.prepare_output_state(
                    self.forecast(lead_time, input_tensors, input_states), return_numpy
                )
            except (TypeError, ModuleNotFoundError, AttributeError):
                self.checkpoint.report_error()
                raise
            finally:
                self.complete_forecast_hook()

    def prepare_output_state(
        self, output: Generator[dict[str, State], None, None], return_numpy: bool
    ) -> Generator[dict[str, State], None, None]:
        """Prepare the output state.

        Parameters
        ----------
        output : Generator[dict[str, State], None, None]
            Output state generator.
            Expects a dictionary of states keyed by dataset name.
            Expects fields in each state to be torch tensors with shape (values, variables).
        return_numpy : bool
            Whether to return the output state fields as numpy arrays.

        Yields
        ------
        Generator[dict[str, State], None, None]
            The prepared output state.
        """

        for state in output:
            if return_numpy:
                # Convert fields to numpy arrays
                for name in state:
                    for field_name, field in state[name]["fields"].items():
                        if isinstance(field, torch.Tensor):
                            state[name]["fields"][field_name] = field.cpu().numpy()
            yield state

    @cached_property
    def autocast(self) -> Union["torch.dtype", str]:
        """The autocast precision."""
        autocast = self.precision

        if autocast is None:
            autocast = self.checkpoint.precision

        if autocast is None:
            LOG.warning("No autocast given, using float16")
            autocast = "16"

        return PRECISIONS.get(autocast, autocast)

    @cached_property
    def model(self) -> "torch.nn.Module":
        """Returns
        ----------
        Any
            The loaded model.
        """
        from anemoi.utils.humanize import bytes_to_human

        try:
            size = os.path.getsize(self.checkpoint.path)
            LOG.info("Checkpoint size: %s", bytes_to_human(size))
        except FileNotFoundError:
            # This happens during testing, with mocked checkpoints
            # If we are not in a testing environment, torch.load will raise
            # the proper error
            size = 0
            LOG.warning("Checkpoint file not found: %s", self.checkpoint.path)

        if self.preload_checkpoint and size > 0:
            with Timer(f"Preloading {self.checkpoint}") as t:
                with open(self.checkpoint.path, "rb") as f:
                    while f.read(self.preload_buffer_size):
                        pass
            LOG.info("Preloading checkpoint: %s/s", bytes_to_human(size / t.elapsed))

        with Timer(f"Loading {self.checkpoint}") as t:
            LOG.info("Device is '%s'", self.device)
            LOG.info("Loading model from %s", self.checkpoint.path)

            try:
                model = torch.load(self.checkpoint.path, map_location=self.device, weights_only=False).to(self.device)
            except RuntimeError:
                # This happens when the no GPU is available
                raise
            except Exception as e:  # Wildcard exception to catch all errors
                validation_result = self.checkpoint.validate_environment(on_difference="return")
                e.add_note("Model failed to load, check the stack trace above this message to find the real error")
                e.add_note("Is your environment valid?:\n" + str(validation_result))
                raise e
            # model.set_inference_options(**self.inference_options)
            assert getattr(model, "runner", None) is None, model.runner

            LOG.info("Loading checkpoint: %s/s", bytes_to_human(size / t.elapsed))

            model.runner = self
            return model

    def predict_step(
        self,
        model: "torch.nn.Module",
        input_tensors_torch: dict[str, "torch.Tensor"],
        input_states: dict[str, "State"] = {},
        **kwargs: Any,
    ) -> dict[str, "torch.Tensor"]:
        """Predict the next step.

        Parameters
        ----------
        model : torch.nn.Module
            The model.
        input_tensors_torch : dict[str, torch.Tensor]
            The input tensors for each dataset.
        input_states : dict[str, State]
            The original input states for each dataset.
        **kwargs : Any
            Additional keyword arguments that will be passed to the model's predict_step method.

        Returns
        -------
        dict[str, torch.Tensor]
            The predicted step for each dataset.
        """
        for key, value in self.config.predict_kwargs.items():
            if key in kwargs:
                warnings.warn(
                    f"`predict_kwargs` contains illegal kwarg `{key}`. This kwarg is set by the runner and will be ignored."
                )
                continue
            kwargs[key] = value

        if not self.checkpoint.multi_dataset:
            assert len(input_tensors_torch) == 1, "Expected only one dataset in input tensors"
            dataset, tensor = next(iter(input_tensors_torch.items()))
            return {dataset: model.predict_step(tensor, **kwargs)}

        if not self.checkpoint.richer_batch:
            return model.predict_step(input_tensors_torch, **kwargs)

        # TODO: move richer_batch construction logic into a separate function or class
        richer_batch = {}
        target_template = {}

        for dataset, tensor in input_tensors_torch.items():
            metadata = self.tensor_handlers[dataset].metadata

            # tensor passed by the runner has dimensions (batch=1, time, grid, variables)
            # richer-batch requires input dimensions (time, ensemble=1, grid, variables)
            assert tensor.shape[0] == 1, f"Expected batch size 1, got {tensor.shape}"
            tensor = tensor[0].unsqueeze(1)

            richer_batch[dataset] = {
                "values": tensor,
                "data_type": metadata.data_type,
                "variables": list(metadata.variable_to_input_tensor_index),
                "latitudes": input_states[dataset]["latitudes"],
                "longitudes": input_states[dataset]["longitudes"],
                "layout": ("time", "ensemble", "grid", "variables"),
            }

            target_template[dataset] = {
                "variables": list(metadata.variable_to_output_tensor_index),
                **{key: richer_batch[dataset][key] for key in ("latitudes", "longitudes", "layout", "data_type")},
            }

        richer_batch_output: dict[str, dict] = model.predict_step(
            richer_batch,
            target_template=target_template,
            **kwargs,
        )

        output = {}
        for dataset, batch in richer_batch_output.items():
            tensor = batch["values"]
            assert tensor.ndim == len(target_template[dataset]["layout"]), (
                f"[{dataset}] Expected output tensor shape {target_template[dataset]['layout']}, got {tensor.shape}"
            )
            assert tensor.shape[1] == 1, f"[{dataset}] Expected ensemble size 1, got {tensor.shape[1]}"
            # restore batch dimension expected by the runner: (batch=1, time, ensemble=1, grid, variables)
            output[dataset] = tensor.unsqueeze(0)
        return output

    def forecast_stepper(
        self, start_date: datetime.datetime, lead_time: datetime.timedelta
    ) -> Generator[tuple[datetime.timedelta, list[datetime.datetime], list[datetime.datetime], bool], None, None]:
        """Generate step and date variables for the forecast autoregressive loop.

        Parameters
        ----------
        start_date : datetime.datetime
            Start date of the forecast.
        lead_time : datetime.timedelta
            Lead time of the forecast.

        Returns
        -------
        step : datetime.timedelta
            Time delta since beginning of forecast.
        valid_date : list[datetime.datetime]
            Date of the forecast
        next_date : list[datetime.datetime]
            Date used to prepare the next input tensor.
        is_last_step : bool
            True if it's the last step of the forecast.
        """
        steps = math.ceil(lead_time / self.checkpoint.rollout_shift)

        if self.verbosity > 0:
            LOG.info(
                "Lead_time=%s, step_shift=%s, output_offsets=%s, Forecasting %s steps through %s autoregressive steps of %s prediction(s) each.",
                lead_time,
                self.checkpoint.rollout_shift,
                self.checkpoint.output_offsets,
                self.checkpoint.multi_step_output * steps,
                steps,
                self.checkpoint.multi_step_output,
            )

        for s in range(steps):
            step = (s + 1) * self.checkpoint.rollout_shift
            valid_dates = [
                start_date + s * self.checkpoint.rollout_shift + offset for offset in self.checkpoint.output_offsets
            ]
            next_dates = valid_dates
            is_last_step = s == steps - 1
            yield step, valid_dates, next_dates, is_last_step

    def forecast(
        self, lead_time: str, input_tensors_numpy: dict[str, FloatArray], input_states: dict[str, State]
    ) -> Generator[dict[str, State], None, None]:
        """Forecast the future states.

        Parameters
        ----------
        lead_time : str
            The lead time.
        input_tensors_numpy : dict[str, FloatArray]
            The input tensors for each dataset, as numpy arrays with shape (multi_step_input, variables, values).
        input_states : dict[str, State]
            The input states for each dataset.

        Returns
        -------
        dict[str, State]
            The forecasted states for each dataset.
        """
        # NOTE we are not using decorator of the top level function as we anticipate lazy torch load
        with torch.inference_mode():
            self.model.eval()

            # Create pytorch input tensor dict
            input_tensors_torch = {
                dataset: torch.from_numpy(np.swapaxes(input_tensor_numpy, -2, -1)[np.newaxis, ...]).to(self.device)
                for dataset, input_tensor_numpy in input_tensors_numpy.items()
            }

            lead_time = to_timedelta(lead_time)

            new_states = {}
            for dataset, state in input_states.items():
                new_states[dataset] = state.copy()  # We should not modify the input state

            # The variable `check` is used to keep track of which variables have been updated
            # In the input tensor. `reset` is used to reset `check` to False except
            # when the values are of the constant in time variables
            check = {}
            reset = {}
            for dataset, handler in self.tensor_handlers.items():
                new_states[dataset]["fields"] = dict()
                new_states[dataset]["step"] = to_timedelta(0)
                start = input_states[dataset]["date"]

                reset[dataset] = np.full((input_tensors_torch[dataset].shape[-1],), False)
                variable_to_input_tensor_index = handler.metadata.variable_to_input_tensor_index
                typed_variables = handler.metadata.typed_variables
                for variable, i in variable_to_input_tensor_index.items():
                    if typed_variables[variable].is_constant_in_time:
                        reset[dataset][i] = True

                check[dataset] = reset[dataset].copy()

                if self.verbosity > 0:
                    handler._print_input_tensor("First input tensor", input_tensors_torch[dataset])

            for s, (step, dates, next_dates, is_last_step) in enumerate(self.forecast_stepper(start, lead_time)):
                dates_str = "("
                for d in dates:
                    dates_str += f"{d}, "
                dates_str = f"{dates_str[:-2]})"
                title = f"Forecasting {dates_str}"
                if self.verbosity > 0:
                    title += f" through model call {s + 1} with horizon {step}"

                for dataset, handler in self.tensor_handlers.items():
                    if handler.trace:
                        handler.trace.write_input_tensor(
                            dates[-1],
                            s,
                            input_tensors_torch[dataset].cpu().numpy(),
                            handler.metadata.variable_to_input_tensor_index,
                            self.checkpoint.timestep,
                        )
                amp_ctx = torch.autocast(device_type=self.device.type, dtype=self.autocast)

                # Predict next state of atmosphere
                with torch.inference_mode(), amp_ctx, ProfilingLabel("Predict step", self.use_profiler), Timer(title):
                    y_pred = self.predict_step(
                        self.model,
                        input_tensors_torch,
                        input_states=input_states,
                        fcstep=s,
                        step=step,
                        date=dates[-1],
                    )

                # y_pred (batch, [time], ensemble, values, variables) -> outputs (time, values, variables)
                outputs: dict[str, torch.Tensor] = {}
                for dataset, tensor in y_pred.items():
                    ndim = tensor.ndim
                    assert ndim in (
                        4,
                        5,
                    ), (
                        f"[{dataset}] Output tensor should have dimensions (batch, [time], ensemble, values, variables), got {tensor.shape}"
                    )
                    if ndim == 4:
                        # pre-multistep models output (batch, ensemble, values, variables)
                        # add a time dimension of 1 for backwards compatibility
                        tensor = tensor.unsqueeze(1)

                    outputs[dataset] = torch.squeeze(tensor, dim=(0, 2))  # shape: (time, values, variables)

                for i in range(self.checkpoint.multi_step_output):
                    # Update state
                    with ProfilingLabel("Updating state (CPU)", self.use_profiler):
                        for dataset, handler in self.tensor_handlers.items():
                            new_states[dataset]["date"] = dates[i]
                            new_states[dataset]["previous_step"] = new_states[dataset].get("step")
                            new_states[dataset]["step"] = (
                                step - self.checkpoint.rollout_shift + self.checkpoint.output_offsets[i]
                            )

                            if dataset not in outputs:
                                # Input-only dataset (no decoder)
                                continue

                            output = outputs[dataset][i, ...]  # shape: (values, variables)

                            for j in range(output.shape[1]):
                                new_states[dataset]["fields"][handler.metadata.output_tensor_index_to_variable[j]] = (
                                    output[:, j]
                                )

                            new_states[dataset], applied = self._apply_mid_processors(new_states[dataset], dataset)
                            if applied:
                                for name, field in new_states[dataset]["fields"].items():
                                    if name not in handler.metadata.variable_to_output_tensor_index:
                                        continue
                                    y_pred[dataset][
                                        0, i, ..., handler.metadata.variable_to_output_tensor_index[name]
                                    ] = field

                            if (s == 0 and self.verbosity > 0) or self.verbosity > 1:
                                handler._print_output_tensor(f"[{dataset}] Output tensor:", output.cpu().numpy())

                            if handler.trace:
                                handler.trace.write_output_tensor(
                                    dates[i],
                                    s,
                                    output.cpu().numpy(),
                                    handler.metadata.output_tensor_index_to_variable,
                                    self.checkpoint.timestep,
                                )

                    # we only need to check the first dataset's step as they should all be the same
                    if next(iter(new_states.values()))["step"] <= lead_time:
                        yield new_states

                # No need to prepare next input tensor if we are at the last autoregressive step
                if is_last_step:
                    break

                self.output_states_hook(new_states)

                # Update tensor for next iteration
                with ProfilingLabel("Update tensor for next step", self.use_profiler):
                    for dataset, handler in self.tensor_handlers.items():
                        check[dataset][:] = reset[dataset]
                        if handler.trace:
                            handler.trace.reset_sources(reset[dataset], handler.metadata.variable_to_input_tensor_index)

                        # None for input-only datasets
                        input_tensors_torch[dataset] = handler.copy_prognostic_fields_to_input_tensor(
                            input_tensors_torch[dataset], y_pred.pop(dataset, None), check[dataset]
                        )

                        # some forcings use the new_state(s)
                        # ComputedForcings only uses it to get latlons
                        # For CoupledForcings multi-out not yet supported, last state is only state
                        # ConstantForcings irrelevant
                        # BoundaryForcings currently only work from dataset, there load_forcings_state takes state as argument but doesn't use it
                        # so for now ok to simply pass the last of the multi-out new states:

                        input_tensors_torch[dataset] = handler.add_dynamic_forcings_to_input_tensor(
                            input_tensors_torch[dataset], new_states[dataset], next_dates, check[dataset]
                        )
                        input_tensors_torch[dataset] = handler.add_boundary_forcings_to_input_tensor(
                            input_tensors_torch[dataset], new_states[dataset], next_dates, check[dataset]
                        )

                        if not check[dataset].all():
                            # Not all variables have been updated
                            missing = []
                            variable_to_input_tensor_index = handler.metadata.variable_to_input_tensor_index
                            mapping = {v: k for k, v in variable_to_input_tensor_index.items()}
                            for i in range(check[dataset].shape[-1]):
                                if not check[dataset][i]:
                                    missing.append(mapping[i])

                            raise ValueError(f"[{dataset}] Missing variables in input tensor: {sorted(missing)}")

                        if (s == 0 and self.verbosity > 0) or self.verbosity > 1:
                            handler._print_input_tensor(f"[{dataset}] Next input tensor", input_tensors_torch[dataset])

    def patch_data_request(self, request: DataRequest, dataset_name: str) -> list[DataRequest]:
        """Patch the data request using the pre-processors of a dataset.

        Only pre-processors patch data requests, post-processors are not used.

        Parameters
        ----------
        request : DataRequest
            The data request.
        dataset_name : str
            The name of the dataset.

        Returns
        -------
        list[DataRequest]
            The patched data requests.
        """
        requests = [request]

        for processor in self.pre_processors[dataset_name]:
            requests = [out for req in requests for out in processor.patch_data_requests(req)]

        return requests

    def _request_reference_date(self, reference_date: Date | None = None) -> datetime.datetime:
        """Return the given or configured reference date, which is required."""
        reference_date = self.reference_date if reference_date is None else reference_date
        if reference_date is None:
            raise ValueError("A reference date is needed to compute the data requests, set `date` in the config.")
        return to_datetime(reference_date)

    def data_request_dates(
        self,
        dataset_name: str,
        kind: InputKind,
        reference_date: Date | None = None,
    ) -> list[datetime.datetime]:
        """Return the dates that must be requested for a full run, for one kind of input.

        Parameters
        ----------
        dataset_name : str
            The name of the dataset.
        kind : InputKind
            The kind of input.
        reference_date : Date, optional
            The start of the run, by default the reference date of the runner.

        Returns
        -------
        list[datetime.datetime]
            The sorted dates.
        """
        reference_date = self._request_reference_date(reference_date)
        initial_dates = [reference_date + h for h in self.checkpoint.multi_dataset_metadata[dataset_name].lagged]

        match kind:
            case "prognostics":
                return sorted(set(initial_dates))
            case "constant_forcings":
                return [reference_date]
            case "dynamic_forcings" | "boundary_forcings":
                dates = set(initial_dates)
                for _step, valid_dates, next_dates, _is_last_step in self.forecast_stepper(
                    reference_date, to_timedelta(self.config.lead_time)
                ):
                    dates.update(valid_dates)
                    dates.update(next_dates)
                return sorted(dates)
            case _:
                raise ValueError(f"Unknown input kind: {kind}")

    def data_requests(
        self,
        dataset_name: str,
        *,
        reference_dates: list[Date] | None = None,
        include: list[str] | None = None,
        exclude: list[str] | None = None,
        **kwargs: Any,
    ) -> list[DataRequest]:
        """Return the data requests needed for a full run of a dataset, each patched by its own input.

        Parameters
        ----------
        dataset_name : str
            The name of the dataset.
        reference_dates : list[Date], optional
            The starts of the runs, by default the reference date of the runner.
        include : list[str], optional
            Variable categories to include.
        exclude : list[str], optional
            Variable categories to exclude.
        **kwargs : Any
            Passed on to :meth:`Metadata.mars_requests`.

        Returns
        -------
        list[DataRequest]
            The requests, flattened and without duplicates.
        """
        if reference_dates is None:
            reference_dates = [self._request_reference_date()]

        metadata = self.checkpoint.multi_dataset_metadata[dataset_name]
        selected = set(metadata.select_variables(include=include, exclude=exclude, has_mars_requests=True))

        inputs: dict[InputKind, dict[str, Input]] = {
            "prognostics": self.prognostics_inputs,
            "constant_forcings": self.constant_forcings_inputs,
            "dynamic_forcings": self.dynamic_forcings_inputs,
            "boundary_forcings": self.boundary_forcings_inputs,
        }

        result: list[DataRequest] = []
        seen: set[str] = set()

        for kind, kind_inputs in inputs.items():
            input = kind_inputs.get(dataset_name)
            if input is None:
                continue

            if kind == "boundary_forcings" and not metadata.has_supporting_array("output_mask"):
                # Boundary forcings are only read by limited area models
                continue

            variables = [v for v in input.variables if v in selected]
            if not variables:
                # Nothing to retrieve, e.g. all the dynamic forcings are computed
                continue

            dates = sorted(
                {
                    date
                    for reference_date in reference_dates
                    for date in self.data_request_dates(dataset_name, kind, reference_date)
                }
            )

            requests = metadata.mars_requests(
                dates=dates,
                variables=variables,
                patch_request=input.patch_data_request,
                **kwargs,
            )

            for request in requests:
                key = json.dumps(request, sort_keys=True, default=str)
                if key not in seen:
                    seen.add(key)
                    result.append(request)

        return result

    def _configure_parallel_runner(self: "ParallelRunnerMixin") -> None:
        """Configure the parallel runner (only applies when using the `parallel` runner).

        This method is called by the parallel runner on initialisation.
        Derived classes can implement this method to modify itself for parallel operation.
        """
        pass

    def input_states_hook(self, input_states: dict[str, State]) -> None:
        """Hook used by coupled runners to send the input state."""
        pass

    def output_states_hook(self, output_states: dict[str, State]) -> None:
        """Hook used by coupled runners to send the input state."""
        pass

    def complete_forecast_hook(self) -> None:
        """Hook called at the end of the forecast."""
        pass

    def has_split_input(self) -> bool:
        # To be overridden by a subclass if the we use different inputs
        # for initial conditions, constants and dynamic forcings
        raise NotImplementedError(
            "This method should be overridden by a subclass if the runner uses different inputs "
            "for initial conditions, constants and dynamic forcings."
        )

    ###########################################################################################################
    def execute(self) -> None:
        """Execute the runner."""

        if self.config.description is not None:
            LOG.info("%s", self.config.description)

        lead_time = to_timedelta(self.config.lead_time)

        # This may be used by Output objects to compute the step
        self.lead_time = lead_time
        self.time_step = self.checkpoint.timestep

        # In case the constant forcings are from another input, combine them here
        # So that they are in considered in the `write_initial_state`

        # input states for each dataset
        input_states: dict[str, State] = {}
        input_constants_states: dict[str, State] = {}
        initial_states: dict[str, State] = {}

        if self.reference_date is None:
            _dataset, _input = next(iter(self.prognostics_inputs.items()))
            self.reference_date = _input.default_initial_date()

            LOG.info(
                f"`date` not provided in the config, using the default initial date from [{_dataset}] {_input}]: {self.reference_date.isoformat()}"
            )

        for dataset in self.tensor_handlers:
            multi_dataset_metadata = self.checkpoint.multi_dataset_metadata[dataset]
            dates = [self.reference_date + h for h in multi_dataset_metadata.lagged]

            prognostic_state = self.prognostics_inputs[dataset].create_input_state(dates=dates)
            self._check_state(dataset, prognostic_state, "prognostics")

            constants_state = self.constant_forcings_inputs[dataset].create_input_state(dates=dates)
            self._check_state(dataset, constants_state, "constant_forcings")
            input_constants_states[dataset] = constants_state

            forcings_state = self.dynamic_forcings_inputs[dataset].create_input_state(dates=dates)
            self._check_state(dataset, forcings_state, "dynamic_forcings")

            input_states[dataset] = self._combine_states(
                prognostic_state,
                constants_state,
                forcings_state,
            )

            # For step-zero only
            initial_states[dataset] = Output.reduce(
                self._initial_state(
                    prognostic_state,
                    constants_state,
                    forcings_state,
                )
            )

            # Top-level post-processors on the other hand are applied on State and are executed here.
            LOG.info(f"[{dataset}] Top-level post-processors: {self.post_processors[dataset]}")

            for processor in self.post_processors[dataset]:
                initial_states[dataset] = processor.process(initial_states[dataset])

        # This hook is needed for the coupled runner
        self.input_states_hook(input_constants_states)

        for dataset, state in initial_states.items():
            self.outputs[dataset].open(initial_states[dataset])

            LOG.info(f"[{dataset}] write_initial_state: {self.outputs[dataset]}")
            self.outputs[dataset].write_initial_state(state)

        for states in self.run(input_states=input_states, lead_time=lead_time):
            for dataset, state in states.items():
                if not state["fields"]:
                    LOG_ONCE.info(f"[{dataset}] Empty model output: skipping output and post-processors.")
                    continue

                # top-level post-processors
                for processor in self.post_processors[dataset]:
                    state = processor.process(state)

                self.outputs[dataset].write_state(state)

        for output in self.outputs.values():
            output.close()

    #########################################################################################################
    def create_output(self, dataset_name: str, metadata: Metadata) -> Output:
        config = multi_datasets_config(self.config.output, dataset_name, self.dataset_names)
        output = create_output(self, config, metadata)
        LOG.info(f"[{dataset_name}] Output: {output}")
        return output

    def create_input(
        self,
        input_type: InputKind,
        dataset_name: str,
        metadata: Metadata,
    ) -> Input:
        variables = Variables(metadata)
        match input_type:
            case "prognostics":
                variables = variables.retrieved_prognostic_variables()
                config = input_types_config(self.config, "input") if variables else "empty"
            case "constant_forcings":
                variables = variables.retrieved_constant_forcings_variables()
                config = (
                    input_types_config(self.config, "constant_forcings", "forcings", "input") if variables else "empty"
                )
            case "dynamic_forcings":
                variables = variables.retrieved_dynamic_forcings_variables()
                config = (
                    input_types_config(self.config, "dynamic_forcings", "-forcings", "input") if variables else "empty"
                )
            case "boundary_forcings":
                variables = variables.retrieved_prognostic_variables()
                config = (
                    input_types_config(self.config, "boundary_forcings", "-boundary", "forcings", "input")
                    if variables
                    else "empty"
                )
            case _:
                raise ValueError(f"Unknown input type: {input_type}")

        config = multi_datasets_config(config, dataset_name, self.dataset_names)
        input = create_input(self, config, metadata, variables=variables, purpose=input_type)

        LOG.info(f"[{dataset_name}] {input_type.replace('_', ' ').capitalize()} input: {input}")
        return input

    def create_pre_processors(self, dataset_name: str, metadata: Metadata) -> list[Processor]:
        result = []
        config = multi_datasets_config(self.config.pre_processors, dataset_name, self.dataset_names)
        for processor in config:
            result.append(create_pre_processor(self, processor, metadata))

        LOG.info(f"[{dataset_name}] Pre processors: {result}")
        return result

    def create_mid_processors(self, dataset_name: str, metadata: Metadata) -> list[Processor]:
        result = []
        config = multi_datasets_config(self.config.mid_processors, dataset_name, self.dataset_names)
        for processor in config:
            result.append(create_mid_processor(self, processor, metadata))

        LOG.info(f"[{dataset_name}] Mid processors: {result}")
        return result

    def create_post_processors(self, dataset_name: str, metadata: Metadata) -> list[Processor]:
        result = []
        config = multi_datasets_config(self.config.post_processors, dataset_name, self.dataset_names)
        for processor in config:
            result.append(create_post_processor(self, processor, metadata))

        LOG.info(f"[{dataset_name}] Post processors: {result}")
        return result

    def _apply_mid_processors(self, state: dict[str, Any], dataset_name: str) -> tuple[dict[str, Any], bool]:
        """Apply mid-processors to the state."""
        applied = False
        for processor in self.mid_processors[dataset_name]:
            state = processor.process(state)
            applied = True
        return state, applied

    def _combine_states(self, *states: dict[str, Any]) -> dict[str, Any]:
        """Combine multiple states into one."""
        import numpy as np

        combined = states[0].copy()
        combined["fields"] = combined["fields"].copy()
        shape = None
        first_input = combined.get("_input")

        for state in states[1:]:
            this_input = state.get("_input")

            for name, values in itertools.chain(combined["fields"].items(), state.get("fields", {}).items()):
                if shape is None:
                    shape = values.shape
                elif shape != values.shape:
                    raise ValueError(
                        f"Field '{name}' has different shape in the states: "
                        f"{shape} and {values.shape}."
                        f" Input: {first_input} vs {this_input}."
                    )

            if not set(combined["fields"]).isdisjoint(state["fields"]):
                raise ValueError(
                    f"Some states have overlapping fields:"
                    f" {set(combined['fields']).intersection(state['fields'])}"
                    f" Input: {first_input} vs {this_input}."
                )

            combined["fields"].update(state.get("fields", {}))

            for key, value in state.items():
                if key == "fields":
                    continue

                if key.startswith("_"):
                    continue

                if combined.get(key) is None:
                    combined[key] = value
                    continue

                if value is None:
                    continue

                if type(combined[key]) is not type(value):
                    raise ValueError(
                        f"Key '{key}' has different types in the states: {type(combined[key])} and {type(value)}."
                    )

                if isinstance(value, np.ndarray) and isinstance(combined[key], np.ndarray):
                    if not np.array_equal(combined[key], value):
                        raise ValueError(
                            f"Key '{key}' has different array values in the states: "
                            f"{combined[key]} ({combined[key].shape}) and {value} ({value.shape})."
                            f" Input: {first_input} vs {this_input}."
                        )
                    continue

                if combined[key] != value:
                    raise ValueError(
                        f"Key '{key}' has different values in the states: "
                        f"{combined[key]} and {value} ({shape})."
                        f" Input: {first_input} vs {this_input}."
                    )

        return combined

    def _initial_state(
        self, prognostic_state: dict[str, Any], constants_state: dict[str, Any], forcings_state: dict[str, Any]
    ) -> dict[str, Any]:
        """Create the initial state for the output.

        Parameters
        ----------
        prognostic_state : dict
            The prognostic state.
        constants_state : dict
            The constant forcings state.
        forcings_state : dict
            The dynamic forcings state.

        Returns
        -------
        dict
            The initial state for the output.
        """
        states = []

        if "prognostics" in self.config.initial_state_categories:
            states.append(prognostic_state)

        if "constant_forcings" in self.config.initial_state_categories:
            states.append(constants_state)

        if "dynamic_forcings" in self.config.initial_state_categories:
            states.append(forcings_state)

        return self._combine_states(*states)

    def _check_state(self, dataset: str, state: dict[str, Any], title: str) -> None:
        """Check the state for consistency.

        Parameters
        ----------
        dataset : str
            The dataset name (for logging).
        state : dict
            The state to check.
        title : str
            The title of the state (for logging).

        Raises
        ------
        ValueError
            If the state is not consistent.
        """

        if not isinstance(state, dict):
            raise ValueError(f"State '{title}' is not a dictionary: {state} ({dataset=})")

        input = state.get("_input")
        state_variables = state.get("_variables")
        if state_variables is None:
            self._warn_once(f"State '{title}' does not contain '_variables' ({input=}, {dataset=})")
            state_variables = {}

        if "fields" not in state:
            raise ValueError(f"State '{title}' does not contain 'fields': {state} ({input=}, {dataset=})")

        shape = None

        for field, values in state["fields"].items():
            if shape is None:
                shape = values.shape
            elif shape != values.shape:
                raise ValueError(
                    f"Field '{field}' in state '{title}' has different shape: "
                    f"{shape} and {values.shape} ({input=}, {dataset=})."
                )

        date = state.get("date")
        if date is None and len(state["fields"]) > 0:
            # date can be None for an empty input
            if not isinstance(date, datetime.datetime):
                raise ValueError(
                    f"State '{title}' does not contain 'date', or it is not a datetime: {date} ({input=}, {dataset=})"
                )

        # Check variables in metadata match the variables in the state
        from anemoi.transform.variables import Variable

        checkpoint_variables = self.tensor_handlers[dataset].metadata.typed_variables
        common = set(checkpoint_variables.keys()).intersection(state_variables.keys())

        checkpoint_variables = {k: v for k, v in checkpoint_variables.items() if k in common}
        state_variables = {k: v for k, v in state_variables.items() if k in common}

        config = multi_datasets_config(
            self.config.check_variables_compatibility, dataset, self.dataset_names, strict=False
        )
        if config is None:
            config = {}

        Variable.check_compatibility(state_variables, checkpoint_variables, **config)

    def _warn_once(self, message: str) -> None:
        """Log a warning message only once."""
        if message not in self.quiet:
            LOG.warning(message)
            warnings.warn(message, UserWarning, stacklevel=2)
            self.quiet.add(message)
