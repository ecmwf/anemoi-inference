.. _inputs:

########
 Inputs
########

The input methods listed below are used to fetch the initial conditions
(prognostic variables) of a model run. They will also be the source of
constant and dynamic forcings unless ``constant_forcings`` or
``dynamic_forcings`` entries are specified in the configuration (see
:ref:`forcings`).

**********
 Datasets
**********

You can use the dataset that was used during training as input. It can
be ``test``, ``training`` or ``validation``, corresponding to the
entries given during training as ``dataloader.test``,
``dataloader.training`` and ``dataloader.validation`` respectively.

.. literalinclude:: yaml/inputs_1.yaml
   :language: yaml

``test`` is the default input if no input is specified.

If the training happened on a different computer and the datasets files
are not available on the current computer, you can use
`anemoi-datasets's` :ref:`anemoi-datasets:configuration` to define a
search path to the datasets. To enable this, you have set the
``use_original_paths`` option to ``false``.

.. literalinclude:: yaml/inputs_2.yaml
   :language: yaml

You can also provide a full dataset specification as follows:

.. literalinclude:: yaml/inputs_3.yaml
   :language: yaml

See :ref:`anemoi-datasets:opening-datasets` in the documentation of the
`anemoi-datasets` package for more information on how to open datasets.

#################
Trajectory Inputs
#################

`anemoi-datasets` `v0.5.38` introduced a new feature to allow for trajectory datasets, introducing a 5th dimension to the dataset.
This allows for forecasts to be included in the dataset, and for inference it means that it is possible for the model to be forced from steps of a model, not just the analysis.

Setting `from_forecast` in a dataset input will allow for the model to be forced from the forecasts within the dataset, filtering by step and the basetime of the run, rather than just the absolute time throughout the run.

In the case of the initial conditions, the prior dates, the model will be initialised from step 0 of the dataset, i.e. the analysis, with future forcings coming from the forecast steps, with the base date
being the date specified in the config, the base_date.


.. code:: yaml

   input:
      dataset:
         dataset: PATH_GOES_HERE
         from_forecast: true

******
 grib
******

You can specify the input as ``grib`` to read the data from a GRIB file.

.. literalinclude:: yaml/inputs_4.yaml
   :language: yaml

For more options, see :ref:`grib-input`.

********
 netcdf
********

You can specify the input as ``netcdf`` to read the data from a NetCDF
file.

.. literalinclude:: yaml/inputs_5.yaml
   :language: yaml

.. note::

   The netcdf input expects the data to be stored identically to the
   GRIB input, i.e. with a flattened values dimension (..., values), and
   variable names that match what the checkpoint was trained on.

   ```text
   <xarray.Dataset> Size: 165MB
   Dimensions:    (date: X, values: 542080)
   Coordinates:
     * date       (date) ....
       latitude   (values) float64 4MB ...
       longitude  (values) float64 4MB ...
   Dimensions without coordinates: values
   Data variables:
       10u        (date, values) float64 39MB ...
       10v        (date, values) float64 39MB ...
       2t         (date, values) float64 39MB ...
       ...
   ```


   For context, using ``earthkit-data`` a grib file can be exported as
   netcdf with the following and then read back in using the netcdf
   input, note how the names are created:

   .. code:: python

      import earthkit.data as ekd

      ds = ekd.from_source("file", "input.grib")

      ds_xr = ds.to_xarray(
          variable_key="p_l",
          remapping={"p_l": "{param}_{levelist}"},
          add_earthkit_attrs=False,
      )
      ds_xr.to_netcdf("input.nc")

*********
 opendap
*********

You can specify the input as ``opendap`` to read the data from a remote
`OpenDAP <https://www.opendap.org/>`_ server, such as a `THREDDS Data
Server <https://www.unidata.ucar.edu/software/tds/>`_. Under the hood
this uses `earthkit-data`'s ``opendap`` source.

.. literalinclude:: yaml/inputs_opendap_1.yaml
   :language: yaml

The URL can be given directly (as above), or under the ``url`` key so
that additional options can be provided.

The URL may contain Python format strings, which are resolved
dynamically for the date of each retrieval. The ``date`` variable is
made available, so you can use `strftime
<https://docs.python.org/3/library/datetime.html#strftime-and-strptime-format-codes>`_
format codes to construct the URL:

.. literalinclude:: yaml/inputs_opendap_2.yaml
   :language: yaml

A list of URLs can also be provided, in which case the data from each is
retrieved and combined. This is useful when different variables (e.g.
surface and pressure levels) are served from separate files:

.. literalinclude:: yaml/inputs_opendap_3.yaml
   :language: yaml

.. note::

   If the retrieved data contains multiple valid datetimes, only the
   first one is used and a warning is emitted.

******
 mars
******

You can also specify the input as ``mars`` to read the data from ECMWF's
MARS archive. This requires the `ecmwf-api-client` package to be
installed, and the user to have an ECMWF account.

.. literalinclude:: yaml/inputs_6.yaml
   :language: yaml

You can also specify some of the MARS keywords as options. The default
is to retrieve the data from the operational analysis (``class=od``).
You can change that to use ERA5 reanalysis data (``class=ea``).

.. literalinclude:: yaml/inputs_7.yaml
   :language: yaml

The ``mars`` input also accepts the ``namer`` parameter of the GRIB
input.

*****
 cds
*****

You can also specify the input as ``cds`` to read the data from the
`Climate Data Store <https://cds.climate.copernicus.eu/>`_. This
requires the `cdsapi` package to be installed, and the user to have a
CDS account.

.. literalinclude:: yaml/inputs_8.yaml
   :language: yaml

As the CDS contains a plethora of `datasets
<https://cds.climate.copernicus.eu/datasets>`_, you can specify the
dataset you want to use with the key `dataset`.

This can be a str in which case the dataset is used for all requests, or
a dict of any number of levels which will be descended based on the
key/values for each request.

You can use `*` to represent any not given value for a key, i.e. set a
dataset for `param: 2t`. and `param: *` to represent any other param.

.. literalinclude:: yaml/inputs_9.yaml
   :language: yaml

In the above example, the dataset `reanalysis-era5-pressure-levels` is
used for all with `levtype: pl` and `reanalysis-era5-single-levels` used
for all with `levtype: sfc`.

Additionally, any kwarg can be passed to be added to all requests, i.e.
for ERA5 data, `product_type: 'reanalysis'` is needed.

.. literalinclude:: yaml/inputs_10.yaml
   :language: yaml

**********************************
 Forcings from a forecast (mars)
**********************************

With ``from_forecast: true`` (implied by ``type: fc`` for ``mars`` and
``fdb``), the requested valid dates are turned into steps of forecast
runs. With ``t0`` the date of the run (``date`` in the configuration):

-  a field valid at or after ``t0`` is a step of the run started at
   ``t0``;
-  a field valid at ``T`` before ``t0`` (for example the forcings at
   ``t0 - 6h`` when the input dates are ``t0 - 6h`` and ``t0``) is step
   ``0`` of the run started at ``T``.

Accumulations, which are accumulated from the start of the run, can be
turned into accumulations over a period with the ``deaccumulate``
pre-processor (see :ref:`inference-processors`). The two fields it
differences must come from the same run, so a window ``(T - period, T]``
is retrieved as follows: if ``T`` is after ``t0``, from steps of the run
started at ``t0``, and otherwise, from steps ``0`` and ``period`` of the
run started at ``T - period`` (step ``0`` of an accumulation is zero).

.. code:: yaml

   date: 2023-06-01T00:00:00
   lead_time: 240h

   dynamic_forcings:
     mars:
       class: od
       type: fc
       stream: oper
       pre_processors:
         - deaccumulate

For the model time step of ``6h`` and the date ``2023-06-01T00``, the
instantaneous forcings valid at ``2023-05-31T18`` come from step 0 of the
run of ``2023-05-31T18``, and those valid at ``2023-06-01T00`` from step 0
of the run of ``2023-06-01T00``. The accumulations valid at
``2023-05-31T18`` come from steps 0 and 6 of the run of
``2023-05-31T12``, those valid at ``2023-06-01T00`` from steps 0 and 6 of
the run of ``2023-05-31T18``, and those valid at ``2023-06-01T06`` from
steps 0 and 6 of the run of ``2023-06-01T00``.

********
 cutout
********

``cutout`` is a special type of input that combines one or more Limited
Area Model (LAM) sources into a global source using a nested cutout
approach. This is also known as the "stretched-grid" method, see Nipen
et al. (2024). The ``cutout`` input contains multiple sources, each with
its own input type (e.g. 'grib', 'mars', etc.), and the order of the
sources determines the nesting order. The first source is the innermost
domain, and the last source is the outermost, global domain,
consistently with what is done in ``anemoi-datasets``, see `here
<https://anemoi.readthedocs.io/projects/datasets/en/latest/using/combining.html#cutout>`_.

.. warning::

   The ``cutout`` input nests the ``private_attributes`` of the sources
   states so may prevent usage of some keys. To restore these, use the
   ``extract_from_state`` postprocessor.

To extract regions from different sources within the ``cutout`` input,
your checkpoint must contain the cutout masks as supporting arrays. You
can check this by running the ``anemoi-inference metadata
--supporting-arrays <your_checkpoint>`` command. You should be able to
see some cutout masks in the output:

.. code:: console

   lam_0/cutout_mask: shape=(226980,) dtype=bool
   global/cutout_mask: shape=(542080,) dtype=bool

If these are not present, you can try to add them to your checkpoint by
running ``anemoi-inference patch <your_checkpoint>``.

.. note::

   If your LAM does not have a cutout mask, you can still use it and
   specify the mask as ``null`` in the configuration file.

.. code:: yaml

   input:
     cutout:
       - lam_0:
         mars: {}
         mask: null

An example configuration for the ``cutout`` input is shown below, the
sources can be provided as a list of positional arguments, with each
source specified as a mapping from source name to source configuration:

.. literalinclude:: yaml/inputs_11.yaml
   :language: yaml

The different sources are specified exactly as you would for a single
source, as shown in the previous sections.

An easy way to then extract regions from the predicated state is to use
the ``extract_from_state`` postprocessor, which will subset the state to
the specified source. For example, to extract the ``lam_0`` source from
the state, you can use the following configuration:

.. code:: yaml

   post_processors:
   - extract_from_state: 'lam_0'

.. _raw-input:

*****
 raw
*****

The ``raw`` input reads the ``.npz`` files written by the
:ref:`raw output <raw-output>` of another run, so that the output of one
model can be the input of a second one, for example a forecaster feeding
a temporal downscaler. The ``manifest.json`` written next to the files
describes them, so only the directory is needed:

.. code:: yaml

   input:
     raw: /path/to/directory

The file of the initial state (written with ``write_initial_state:
true``, the default) holds the prognostic variables and the retrieved
constant forcings. The later files hold the model outputs only, after
any top-level post-processors. A second model that needs forcings at
these later dates must read them from another input with
``dynamic_forcings`` (see :ref:`forcings`).

With ``wait: true``, the files can be read while the first model is
still writing them, so that both models run at the same time, starting
from the ``manifest.json.part`` the first model writes when it starts.
The directory does not need to exist when the second model starts. Each
file is waited for until it appears, until the first model has finished
without writing it, or until ``timeout`` seconds have passed (600 by
default). Without ``wait``, the input refuses a directory whose
manifest is still ``manifest.json.part``. ``poll_interval`` sets how often to check, in seconds (1 by
default). If a file has not appeared after ``timeout`` seconds, the
input raises a ``TimeoutError`` and the run stops. If the first model
has finished without writing it, the input raises a
``FileNotFoundError`` at once.

For example, a forecaster and a temporal downscaler started at the same
time, each on its own GPU. The downscaler processes each window as soon
as the forecaster has written the end of it:

.. code:: yaml

   # forecaster.yaml
   checkpoint: forecaster.ckpt
   date: 2023-06-15T00
   lead_time: 48h
   output:
     raw:
       dir: /dev/shm/handoff
       compressed: false

.. code:: yaml

   # downscaler.yaml
   checkpoint: downscaler.ckpt
   date: 2023-06-15T00
   lead_time: 48h
   input:
     raw:
       dir: /dev/shm/handoff
       wait: true
   output:
     netcdf: downscaled.nc

The temporal downscaler checks that the files were written for its own
``date``. A directory can be reused by a later run, as the output
rewrites the manifest when it starts. With ``wait``, however, a reader
started before the writer can read the files of the previous run, so
use a new directory for each run.

The output renames the manifest to ``manifest.json`` only when its run
ends normally. If the first model fails, a reader with ``wait`` waits
until ``timeout``.
