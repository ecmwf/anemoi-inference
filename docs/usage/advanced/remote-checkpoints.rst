.. _usage-advanced-remote:

#############
 Checkpoints
#############

The ``checkpoint`` option of the configuration file does not have to be
a local file. The checkpoint is created from a *source*, which is
selected as follows:

- a plain string is a local path, unless it contains ``://``, in which
  case it is an `fsspec <https://filesystem-spec.readthedocs.io>`_ URL,
- a mapping with a single entry selects the source by name, e.g.
  ``file``, ``fsspec`` or ``huggingface``. The entry is either a string
  or a mapping of options.

Each source resolves the checkpoint to a local file once, when it is
first needed.

*************
 Local files
*************

A path, optionally with the ``file`` source:

.. code:: yaml

   checkpoint: /path/to/checkpoint.ckpt

.. code:: yaml

   checkpoint:
     file: /path/to/checkpoint.ckpt

**************
 Hugging Face
**************

Checkpoints stored on `Hugging Face <https://huggingface.co>`_ are
downloaded, and cached, by `huggingface_hub
<https://github.com/huggingface/huggingface_hub>`_:

.. literalinclude:: yaml/remote1.yaml
   :language: yaml

The options are:

``repo``
   The repository on the hub, as ``organisation/name``. It is the only
   compulsory option. A plain string is a shorthand for it:
   ``huggingface: ecmwf/aifs-single-1.1``.

``filename``
   The file to download from the repository. If it is not given, the
   whole repository is downloaded, and it must contain exactly one
   ``.ckpt`` file.

Any other option is passed on to ``hf_hub_download`` (if ``filename`` is
given) or ``snapshot_download`` (otherwise), for example ``revision``,
``cache_dir``, ``local_files_only`` or ``token``. This can be used to pin
the version of a model:

.. literalinclude:: yaml/remote2.yaml
   :language: yaml

.. note::

   Use ``repo``, not ``repo_id``, to name the repository.

.. warning::

   To use huggingface stored models requires `huggingface_hub
   <https://github.com/huggingface/huggingface_hub>`_ to be installed in
   your environment.

   .. code:: bash

      pip install huggingface_hub

*******
 fsspec
*******

Any URL supported by `fsspec
<https://filesystem-spec.readthedocs.io>`_ can be used, such as
``s3://``, ``gs://``, ``https://`` or ``file://``:

.. literalinclude:: yaml/remote3.yaml
   :language: yaml

Files on a local filesystem (``file://``) are used in place. For any
other filesystem, the checkpoint is first downloaded to a local cache,
using fsspec's ``simplecache::`` chaining. By default the cache is a
temporary directory. If the URL already contains a chain (it has
``::`` in it, e.g. ``filecache::s3://bucket/model.ckpt``), it is used
as it is.

Options are given with the ``fsspec`` source, whose first option is
``source``. As in fsspec chains, the options of each protocol are
grouped in a mapping named after the protocol. For example,
``simplecache`` sets the location of the cache (``cache_storage``), and
``s3`` the options of ``s3fs``:

.. literalinclude:: yaml/remote4.yaml
   :language: yaml

.. warning::

   Remote protocols need their own packages in your environment, for
   example ``s3fs`` for ``s3://``, ``gcsfs`` for ``gs://``, or
   ``aiohttp`` (and ``requests``) for ``http://`` and ``https://``.

   .. code:: bash

      pip install s3fs

.. note::

   The ``external_graph`` source can wrap any of the sources above to
   replace the graph of the checkpoint. See :ref:`external-graph`.

.. seealso::

    - :ref:`usage-quickstart` - Quickstart guide
    - :ref:`run-command` - Run command documentation
    - :ref:`inspect-command` - Inspect checkpoint metadata
    - :ref:`sanitise-command` - Sanitise checkpoints before sharing
