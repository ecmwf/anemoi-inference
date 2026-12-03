###################
 Top-level options
###################

***********
 Inference
***********

The following options control the inference process:

checkpoint:
===========

The only compulsory option is ``checkpoint``, which specifies the
checkpoint file. It can be a path to a local file, or a huggingface
config.

.. code:: yaml

   checkpoint: /path/to/checkpoint.ckpt

.. code:: yaml

   checkpoint:
      huggingface:
         repo_id: "ecmwf/aifs-single"
         filename: "aifs_single_v0.2.1.ckpt"

.. _top-level-runner:

runner:
=======

The ``runner`` option selects the inference runner. The default is
``auto``.

.. code:: yaml

   runner: auto

Available runners:

auto
----

Automatically selects the runner from the ``task`` entry in the
checkpoint metadata. This is the default runner.

forecaster
----------

Runs the checkpoint model as-is. This is the standard runner for
production forecasts.

no-model
--------

Replaces the checkpoint model with a dummy, which can be configured to use all-ones, no-modification, or hash-update data predict steps. This
is intended for testing pipelines (processors, inputs, outputs) without
running a real model. It defaults to all-ones.

external-graph
--------------

Runs inference using an external graph. See
:ref:`external-graph` for full documentation.

parallel
--------

Distributes the model across multiple devices. See
:ref:`parallel-inference` for full documentation.

temporal-downscaler
-------------------

Runs a specific trained temporal downscaler model. The ``lead_time`` is
split into windows, bounded by the model's two input times. Each window
is downscaled to produce the target times set during training (and stored in the checkpoint).
Input data is needed at every window boundary.

The target times may include the left boundary, right boundary, or neither (as configured in training).

If the left boundary is not included, the initial state (step zero) follows ``write_initial_state``, which can
be overridden per output.

If the model predicts neither boundary, the boundaries after step zero
are not written by default. Set ``fill_timeline_with_input`` to write
all boundaries, giving a continuous timeline:

.. code:: yaml

   runner:
     temporal_downscaler:
       fill_timeline_with_input: true

This only has an effect if left boundary and right boundary are both disabled.

spatial-downscaler
------------------

Runs a trained spatial downscaler. The model maps its input datasets
(e.g. coarse fields and fine-grid forcings) onto its output datasets at
the *same* valid times. It is not autoregressive: nothing is fed back,
and each model call reads its inputs afresh at its own dates. Datasets
without output variables are input only and are not written.

The timing is set by three values:

- **offsets**: the valid times of one model call, relative to its
  start. They are set in training (the ``offsets`` of the
  ``SpatialDownscaler`` task) and stored in the checkpoint. Inputs and
  outputs share them. They are not forecast lead times: ``[0h, 6h]``
  means one call reads and predicts two snapshots, 6 hours apart.
- **spacing**: the gap between the offsets, e.g. ``6h``. The offsets
  must be evenly spaced.
- **span**: the time one call covers, ``number of offsets × spacing``.

.. list-table::
   :header-rows: 1

   - - Offsets
     - Spacing
     - Span (minimum and default window)
   - - ``[0h, 6h]``
     - 6h
     - 12h
   - - ``[0h, 3h]``
     - 3h
     - 6h
   - - ``[0h, 6h, 12h]``
     - 6h
     - 18h
   - - ``[0h]``
     - none
     - none, ``window`` must be set

``window`` is how far to advance between two model calls. Call ``s``
produces ``date + s × window + offset`` for each offset; with offsets
``[0h, 6h]`` that is ``(date, date + 6h)``, then
``(date + window, date + window + 6h)``, and so on.

- By default, ``window`` is the span, giving a continuous timeline.
- A configured ``window`` must be at least the span, otherwise two
  calls would write the same valid time.
- It must also be a multiple of the spacing, otherwise inputs would be
  requested at times the input data is unlikely to have.
- A ``window`` longer than the span leaves gaps: with offsets
  ``[0h, 6h]``, ``window: 24h`` gives 0h, 6h, 24h, 30h, ...
- With a single offset there is no spacing, so ``window`` has to be
  given and any positive value is accepted.

.. code:: yaml

   runner:
     spatial_downscaler:
       window: 24h

The ``lead_time`` sets the number of calls,
``ceil(lead_time / window)``, and valid times after
``date + lead_time`` are not written. A valid time equal to
``lead_time`` is only written if it falls inside a call that runs: with
offsets ``[0h, 6h]`` and ``lead_time: 12h``, one call runs and 12h is
not written. There is no initial state, as the first offset is itself a
prediction.

Each dataset takes its own input. A low-resolution dataset is passed on
its native grid; the model projects it onto the high-resolution grid
itself:

.. code:: yaml

   input:
     lres:
       dataset: /path/to/low-resolution.zarr
     hres:
       dataset: /path/to/high-resolution-forcings.zarr
   output:
     hres:
       netcdf: hres.nc

Each call draws one sample from a diffusion model. The sampling
schedule and sampler can be overridden with ``predict_kwargs``:

.. code:: yaml

   predict_kwargs:
     schedule_params:
       num_steps: 20
     sampler_params:
       sampler: heun

device:
=======

The ``device`` option specifies the device to use for inference. The
default is ``cuda``.

precision:
==========

The ``precision`` option specifies the precision to use for inference.
The default is taken from the checkpoint.

.. _top-level-seed:

seed:
=====

The ``seed`` option is an integer passed to ``torch.manual_seed()``
before the model is run. It only has an effect on models that use random
numbers, such as ensemble models. If it is not set, a random seed is
used, which is different for each run. In both cases the seed that is
used is written to the log.

.. code:: yaml

   seed: 42

It can also be set on the command line:

.. code:: bash

   anemoi-inference run config.yaml seed=42

See :ref:`usage-ensembles` for more details, including how to produce
several ensemble members.

.. _top-level-deterministic:

deterministic:
==============

The ``deterministic`` option is a boolean. The default is ``false``. Set
it to ``true`` to get the same output from each run with the same input.

This option does these steps:

- It sets ``torch.use_deterministic_algorithms(True)``.
- It sets ``CUBLAS_WORKSPACE_CONFIG`` to ``:16:8``.
- It stops cuDNN benchmarking.
- It sets the seed of torch and numpy. If the ``seed`` option is not
  set, the seed is 42.

.. code:: yaml

   deterministic: true

It can also be set on the command line:

.. code:: bash

   anemoi-inference run config.yaml deterministic=true

Note that there are some sources of non-determinism which this setting
can not control (e.g. 'pyg' backend for GraphTransformer on GPU,
sparse.mm). In that way, this option only enables determinism, it
does not guarentee it.

Deterministic algorithms can be slower than the default algorithms.
Some operations do not have a deterministic version. These operations
cause an error in deterministic mode. Some operations silently run
in a non-deterministic manner (e.g. sparse.mm for pytorch <= 2.14).
Therefore you should test the output of your model by running
twice with 'deterministic=true' and checking that the results are
bit-identical.

date:
=====

The ``date`` option specifies the reference date of the forecast (the
starting date). Is the date is not specified, the default will depend on
the selected input. For example, ``grib`` will use the date found in the
file, while ``mars`` will use yesterday's date.

Setting the date in the configuration file can be useful for debugging.
A more common use case is to set the date in the command line, as shown
in the :ref:`anemoi-inference run <run-command>` documentation.

.. code:: bash

   anemoi-inference run config.yaml date=2020-01-01T00:00:00

lead_time:
==========

The ``lead_time`` option specifies the forecast lead time in hours.
Default is 240 hours.

write_initial_state:
====================

The ``write_initial_state`` option specifies whether to write the
initial state to the output (i.e. "step zero" of the forecast). Default
is ``true``.

allow_nans:
===========

The ``allow_nans`` option specifies whether to allow NaNs in the input
and output. It set to ``null`` (default), the value is set internally to
``true`` if any of the input fields contain NaNs, otherwise it is set to
``false``. You can override this behaviour by setting it to ``true`` or
``false`` in the configuration file.


check_variables_compatibility:
==============================

By default, `Anemoi` will check that the data coming from the various inputs match the data that was used
to train the model, i.e. that the variables have the same units, same time processing, etc.

You can turn some of the checks off.

.. code:: yaml

   check_variables_compatibility:
      ignore_units: True # Don't check units
      ignore_time_processing: True # Don't check time processing (e.g. whether the data is instantaneous or accumulated)
      ignore_processing_period: True # Don't check time processing period (e.g. whether the data are 3-hourly or 6-hourly accumulations)
      ignore_type_of_level: True # Don't check type of level (e.g. whether the data are on pressure levels or model levels)


You can also turn off checks for individual variables by setting

.. code:: yaml

   check_variables_compatibility:
      ignore_type_of_level: msl # Don't check type of level for the variable "msl"
      ignore_units: [msl, t2m] # Don't check units for the variables "msl" and "t2m"

For multi-datasets models, you can specify the checks for each dataset separately:

.. code:: yaml

   check_variables_compatibility:
      dataset1:
         ignore_units: True # Don't check units for dataset1
      dataset2:
         ignore_units: [msl, t2m] # Don't check units for the variables "msl" and "t2m" in dataset2

********************
 Inputs and outputs
********************

The entries for the inputs and outputs are specified in the :ref:`inputs
<inputs>` and :ref:`outputs <outputs>` sections of the documentation.

**************************
 Pre- and Post-processors
**************************

The entries for the pre- and post-processors are specified in the
:ref:`processors <inference-processors>` section of the documentation.

***********
 Debugging
***********

verbosity:
==========

The ``verbosity`` option specifies the verbosity level of the output. It
is set to 0 by default.

use_profiler:
=============

The ``use_profiler`` option specifies whether to profile the inference
run. When enabled, the profiler produces a memory snapshot and timeline,
as well as a time summary. The profiler also adds labels to identify the
different steps of the inference to simplify visualization with Nsight.
This option is set to ``false`` by default.

***************
 Miscellaneous
***************

use_grib_paramid:
=================

The ``use_grib_paramid`` option specifies whether to use the eccodes
paramId instead of parameter names when appropriate. It is set to
``false`` by default.

env:
====

The ``env`` option specifies a dictionary of environment variables to
set before running the inference. This can be useful to set PyTorch or
OpenMP environment variables. Note that the environment variables may be
set too late in some cases.
