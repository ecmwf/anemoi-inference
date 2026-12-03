.. _usage-ensembles:

#####################################
 Seeds, ensembles and reproducibility
#####################################

Some models use random numbers when they run. This is the case for
ensemble models, such as models trained with a CRPS loss, which inject
noise into the model to produce different forecasts from the same
initial conditions. This page explains how to control the random seed
used by ``anemoi-inference``, how to produce several ensemble members,
and what to expect in terms of reproducibility.

.. note::

   The seed only matters for models that use random numbers. A
   deterministic model gives the same forecast whatever the seed is.

.. contents:: Table of Contents
   :local:
   :depth: 2

*****************
 Setting the seed
*****************

The seed is passed to ``torch.manual_seed()`` before the model is run.
It is set with the :ref:`seed <top-level-seed>` option, in the
configuration file:

.. code:: yaml

   checkpoint: /path/to/checkpoint.ckpt
   seed: 42

or on the command line, as an override of the configuration:

.. code:: bash

   anemoi-inference run config.yaml seed=42

The value of the seed is used as is: it is not modified in any way. The
seed is applied by all runners.

.. note::

   The ``ANEMOI_BASE_SEED`` environment variable is no longer read. Use
   the ``seed`` option instead.

Default behaviour
=================

If no seed is given, a random one is chosen for each run, so two runs of
the same configuration give different results with an ensemble model.

The seed that is actually used is written to the log at the ``INFO``
level, as part of the line that reports the runner and device:

.. code:: text

   Using DefaultRunner runner, device=cuda, seed=1234567890

If you want to reproduce a run for which you did not set the seed, you
can set ``seed`` to the value found in its log.

***********************************
 Producing several ensemble members
***********************************

A run of ``anemoi-inference run`` produces a single forecast: the
command line has no notion of ensemble member. To produce an ensemble of
``N`` members, run the model ``N`` times with a different seed each
time, and write each run to a different output. To run members from
Python instead, see :ref:`usage-ensembles-python`.

For example, with a configuration file ``config.yaml`` that contains:

.. code:: yaml

   checkpoint: /path/to/ensemble-checkpoint.ckpt
   date: 2024-01-01T00:00:00
   lead_time: 120
   output:
      grib:
         path: member-0.grib

the following shell loop runs 10 members, using the member number as
seed:

.. code:: bash

   for member in $(seq 1 10); do
       anemoi-inference run config.yaml \
           seed=${member} \
           output.grib.path=member-${member}.grib
   done

The runs are independent, so they can also be submitted as separate
jobs, for example as a job array, with the member number taken from the
job array index.

Use a different seed for each member, and the same set of seeds if you
want to be able to reproduce the whole ensemble. Leaving the seed unset
also gives different members, but the ensemble then cannot be reproduced
unless you collect the seeds from the logs.

.. note::

   ``anemoi-inference run`` does not derive the seed from a member
   number. It is up to you to choose seeds that differ between members.

GRIB encoding
===========================

When using the GRIB output, messages are encoded as a deterministic forecast by default. It is up to the user to set the necessary GRIB keys for a probabilistic forecast via the  ``encoding``
option of the :ref:`GRIB output <grib-output>`, for example:

.. code:: yaml

   output:
      grib:
         path: member-3.grib
         encoding:
            type: pf
            number: 3

Setting ``type`` to ``pf`` (perturbed forecast) or ``cf`` (control
forecast) makes the output encode the messages as ensemble messages. You
may need a suitable :ref:`template <templates>` for this to work with
your data. Note that just like in the output path, ``number`` needs to be explicitly set.

.. _usage-ensembles-python:

****************************
 Running members from Python
****************************

From Python, the runner can run ensemble members itself.
``Runner.run()`` takes a ``member`` argument, the index of the member to
run. ``Runner.run_members()`` runs several members together and yields,
for each output step, the list of the members' states, in the order of
``members``. Every output state carries its member index under the
``member`` key.

.. code:: python

   import datetime

   from anemoi.inference.config.run import RunConfiguration
   from anemoi.inference.runners import create_runner

   config = RunConfiguration.load("config.yaml")  # set `seed` in it
   runner = create_runner(config)

   # The input states, built from the runner's inputs as
   # `anemoi-inference run` does
   date = datetime.datetime(2024, 1, 1)
   input_states = {}
   for dataset, metadata in runner.checkpoint.multi_dataset_metadata.items():
       dates = [date + lag for lag in metadata.lagged]
       state = runner.prognostics_inputs[dataset].create_input_state(dates=dates)
       for inputs in (runner.constant_forcings_inputs, runner.dynamic_forcings_inputs):
           state["fields"].update(inputs[dataset].create_input_state(dates=dates)["fields"])
       input_states[dataset] = state

   members = range(10)
   for states in runner.run_members(input_states=input_states, lead_time=120, members=members):
       for member, member_states in zip(members, states):
           ...  # member_states: one state per dataset

The example is for a forecaster. ``anemoi-inference`` has no single call
that builds the input states for a date, so the example builds them from
the runner's inputs.

``run_members()`` keeps all the members in memory at the same time. To
run the members one after the other, call ``run(member=...)`` once per
member: a member gives the same forecast either way.

Seeding of members
==================

When a member is given, the runner seeds PyTorch with
``torch.manual_seed()`` before every model call. The seed is
``member_seed(seed, date, member, call)``, a hash of:

-  ``seed``, the runner's seed (the :ref:`seed <top-level-seed>`
   option),
-  ``date``, the date of the input state,
-  ``member``, the member index,
-  ``call``, the index of the model call in the forecast, starting at 0.

A member therefore does not depend on the size of the ensemble, on the
other members or on the order in which the members are run: member 3
gives the same forecast alone, with members ``range(10)`` or with
members ``[5, 3]``.

Members are reproducible only if the ``seed`` option is set. Otherwise
the runner's seed is chosen at random in every process (see `Default
behaviour`_), and so are the members.

Only the model call is seeded. Random numbers drawn elsewhere, for
example in a custom processor, are not.

Without a member (the default), the runner seeds only once, when it is
created. A run with a member leaves the random number generator in the
state of its last model call, so a later run without a member on the
same runner draws different random numbers than it would have otherwise.

The seeding happens in ``Runner.predict_step()``. A runner that
overrides ``predict_step()`` must call ``super().predict_step()``,
otherwise its members are not seeded.

With the parallel runner
========================

Members also work with the :ref:`parallel runner <parallel-inference>`.
Every rank seeds with the same value before each model call (see
`Parallel runs`_ for why). The model call involves all the ranks, so
every rank must make the same calls to ``run()`` or ``run_members()``,
with the same members in the same order. Also:

-  The parallel runner destroys its process group at the end of
   ``execute()`` only. When you call ``run()`` or ``run_members()``
   yourself, destroy it when you are done, with
   ``torch.distributed.destroy_process_group()``.

-  With a cluster that starts its own processes (``manual``),
   ``create_runner()`` runs the whole forecast in those processes, as
   ``anemoi-inference run`` does, and returns an object without
   ``run()`` or ``run_members()``. Use a cluster whose processes are
   started by a launcher (Slurm, MPI, torchrun).

**************
 Parallel runs
**************

When a model is split over several GPUs with the :ref:`parallel runner
<parallel-inference>`, the whole run still produces a single ensemble
member. The noise is generated for the whole grid on each rank, and each
rank then keeps its own part, so all the ranks must use the same seed.
This is done for you: the seed of rank 0 (the one from the configuration
if it was set, otherwise a random one) is broadcast to all the ranks.

To produce several members with the parallel runner, launch several
parallel runs with different seeds, as above, or run the members from
Python (see :ref:`usage-ensembles-python`).

****************
 Reproducibility
****************

In an unchanged environment (same hardware, number of GPUs, software
versions and configuration), using the same seed gives the same random
numbers, and therefore the same noise in the model, from one run to the
next. The random numbers drawn for a given seed may differ if any of
these change.

Even then, the forecasts are not guaranteed to be bit-for-bit identical:
``anemoi-inference`` does not enable the deterministic algorithms of
PyTorch, so the results can differ slightly between runs. Differences are
more likely when changing, for example:

-  the hardware, such as the type of GPU,
-  the precision used to run the model,
-  the number of GPUs used,
-  the versions of PyTorch and of the libraries it relies on.

The same holds for members run from Python: a member is reproducible for
the same seed, number of GPUs and type of GPU. It is not bit-for-bit
identical across numbers of GPUs. In one test with an ensemble model run
in 16-bit mixed precision, a member run on 2 GPUs with the parallel
runner differed from the same member run on 1 GPU by a root mean square
of 3e-4 to 5e-4 of each field's standard deviation, and at most by about
4e-3 of it. Runs without a member differed by the same amount.

Small differences are expected to grow with the lead time. To get results
that are as close as possible between runs, use the same seed, the same
software environment and the same hardware and number of GPUs.
