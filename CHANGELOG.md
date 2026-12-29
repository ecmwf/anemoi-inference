# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Please add your functional changes to the appropriate section in the PR.
Keep it human-readable, your future self will thank you!

## [0.15.0](https://github.com/ecmwf/anemoi-inference/compare/0.14.4...0.15.0) (2026-12-29)


### ⚠ BREAKING CHANGES

* update to earthkit 1.0 API ([#637](https://github.com/ecmwf/anemoi-inference/issues/637))

### Features

* Update to earthkit 1.0 API ([#637](https://github.com/ecmwf/anemoi-inference/issues/637)) ([b79d55a](https://github.com/ecmwf/anemoi-inference/commit/b79d55aff7c58d5c2e0f4e01e64e470538c2a23a))


### Bug Fixes

* Enhance sanitise command with level argument ([#690](https://github.com/ecmwf/anemoi-inference/issues/690)) ([ffc9abc](https://github.com/ecmwf/anemoi-inference/commit/ffc9abc2e29314d9ab28cf6882d95bbb5dca54d6))
* **inputs:** Stop cutout dynamic forcings leaking into output states ([#705](https://github.com/ecmwf/anemoi-inference/issues/705)) ([e69e65f](https://github.com/ecmwf/anemoi-inference/commit/e69e65f1194d6747bba5221bef9d50890be70e06))
* Keep dots in dataset names when use_original_paths is false ([#709](https://github.com/ecmwf/anemoi-inference/issues/709)) ([aaaebdb](https://github.com/ecmwf/anemoi-inference/commit/aaaebdbfb69fd39f4ed3d1810d97bdfb7946fd62))
* Keep explicit field names; drop Dummy GRIB template wrapper ([#685](https://github.com/ecmwf/anemoi-inference/issues/685)) ([4ebf269](https://github.com/ecmwf/anemoi-inference/commit/4ebf269007f342b112c35b708d7fb1c50d4bb2a8))
* **outputs:** Stop unclosed parallel writers from blocking exit ([#706](https://github.com/ecmwf/anemoi-inference/issues/706)) ([2db4362](https://github.com/ecmwf/anemoi-inference/commit/2db436250fd0254984bd0bd8b2a4e05bdedd10fe))
* Run output post-processors once on every step ([#704](https://github.com/ecmwf/anemoi-inference/issues/704)) ([3728b3c](https://github.com/ecmwf/anemoi-inference/commit/3728b3c42623560fc97e43bc483836130b2d56f8))
* Stop post-processors on one tee output leaking into the others ([#703](https://github.com/ecmwf/anemoi-inference/issues/703)) ([61e2b8b](https://github.com/ecmwf/anemoi-inference/commit/61e2b8b04e5317050c7c39ede35b544e47600ec6))
* **temporal-downscaler:** Keep outputs on device ([#697](https://github.com/ecmwf/anemoi-inference/issues/697)) ([35098f7](https://github.com/ecmwf/anemoi-inference/commit/35098f7d6573d08e00e68cdd0f18cb9916252c51))

## [0.14.4](https://github.com/ecmwf/anemoi-inference/compare/0.14.3...0.14.4) (2026-11-30)


### Features

* **inputs:** Add raw input for stacking model outputs ([#588](https://github.com/ecmwf/anemoi-inference/issues/588)) ([d5387bb](https://github.com/ecmwf/anemoi-inference/commit/d5387bb208926fd3b6ae81c738fe4f13cfdbc872))
* **inputs:** Stream raw files between runs with an opt-in wait ([#670](https://github.com/ecmwf/anemoi-inference/issues/670)) ([2744d85](https://github.com/ecmwf/anemoi-inference/commit/2744d85660188d18af208dc016f98bd0cb60c48d))

## [0.14.3](https://github.com/ecmwf/anemoi-inference/compare/0.14.2...0.14.3) (2026-11-26)


### Features

* **runner:** Support `richer-batch` interface for gridded data ([#656](https://github.com/ecmwf/anemoi-inference/issues/656)) ([4328565](https://github.com/ecmwf/anemoi-inference/commit/43285650f890686989592ae4ef0ce06683b289c2))

## [0.14.2](https://github.com/ecmwf/anemoi-inference/compare/0.14.1...0.14.2) (2026-11-24)


### Features

* **metadata:** Deprecate grid_indices support ([#657](https://github.com/ecmwf/anemoi-inference/issues/657)) ([a43855a](https://github.com/ecmwf/anemoi-inference/commit/a43855a04eae6e3a65943b4ad866dfc5bb1a6ed5))
* **runner:** Add an option to run bit-reproducible inference ([#660](https://github.com/ecmwf/anemoi-inference/issues/660)) ([2882307](https://github.com/ecmwf/anemoi-inference/commit/2882307d573a272d824a7bfd93210b4748f08eb2))
* **temporal_downscaler:** Option to write intermediate input steps in temporal downscaler ([#655](https://github.com/ecmwf/anemoi-inference/issues/655)) ([a52c406](https://github.com/ecmwf/anemoi-inference/commit/a52c406ddfb8b9bc28eb564d5c2cde2ccb312ce4))


### Bug Fixes

* **outputs/zarr:** Better handling of time estimate for temporal downscaler ([#658](https://github.com/ecmwf/anemoi-inference/issues/658)) ([5b32ad6](https://github.com/ecmwf/anemoi-inference/commit/5b32ad6399db9e9a820a1b053ab70fe1e6e43efd))
* **post-processors:** Include coords and dates in wrapped state ([#663](https://github.com/ecmwf/anemoi-inference/issues/663)) ([09c9c8f](https://github.com/ecmwf/anemoi-inference/commit/09c9c8fc96f74912c0c492add23073fda901eed6))
* **templates:** Log template summary variables as strings ([#666](https://github.com/ecmwf/anemoi-inference/issues/666)) ([d1df717](https://github.com/ecmwf/anemoi-inference/commit/d1df7172f1c35e9ff1fb877231f5693b445d04e5))

## [0.14.1](https://github.com/ecmwf/anemoi-inference/compare/0.14.0...0.14.1) (2026-11-11)


### Features

* **deps:** Remove upper limit on xarray to support zarr3 ([#638](https://github.com/ecmwf/anemoi-inference/issues/638)) ([48c58f9](https://github.com/ecmwf/anemoi-inference/commit/48c58f93bc06ddab489009cdf2b9191a1d01f117))


### Bug Fixes

* **inputs/dummy:** Use checkpoint coordinates ([#643](https://github.com/ecmwf/anemoi-inference/issues/643)) ([a99fe19](https://github.com/ecmwf/anemoi-inference/commit/a99fe197a96d10b540997a840baeaedc67f3bb50))
* **outputs/parallel:** Accumulations were operating on an invalid array ([#649](https://github.com/ecmwf/anemoi-inference/issues/649)) ([52fa3f4](https://github.com/ecmwf/anemoi-inference/commit/52fa3f416a82595fb698913d9c9f1c47d57bb426))
* **templates:** Don't capitalise complex grid specifications ([#640](https://github.com/ecmwf/anemoi-inference/issues/640)) ([16ff130](https://github.com/ecmwf/anemoi-inference/commit/16ff1303a3cd9d141870d38a7aa68df2dc033077))


### Documentation

* Document seed control and ensemble members ([#616](https://github.com/ecmwf/anemoi-inference/issues/616)) ([54410b0](https://github.com/ecmwf/anemoi-inference/commit/54410b0408c9ab9ea145cac24fc9e26ebb5d42f6))

## [0.14.0](https://github.com/ecmwf/anemoi-inference/compare/0.13.0...0.14.0) (2026-11-06)


### ⚠ BREAKING CHANGES

* **config:** stop reading ANEMOI_BASE_SEED ([#617](https://github.com/ecmwf/anemoi-inference/issues/617))

### Features

* **config:** Stop reading ANEMOI_BASE_SEED ([#617](https://github.com/ecmwf/anemoi-inference/issues/617)) ([445130d](https://github.com/ecmwf/anemoi-inference/commit/445130d8da371755a53ee9eb1ff77a216422259e))
* **outputs/parallel:** Add worker maximum timeout parameter ([#631](https://github.com/ecmwf/anemoi-inference/issues/631)) ([3fc6a88](https://github.com/ecmwf/anemoi-inference/commit/3fc6a88d6f81af921ef1fa6ff5955ebeb3c256f8))


### Bug Fixes

* **outputs/zarr:** Accept boolean chunks with zarr 3 ([#621](https://github.com/ecmwf/anemoi-inference/issues/621)) ([12ac213](https://github.com/ecmwf/anemoi-inference/commit/12ac2130c941cc0110d3e51841ec3c4bb8d58a4a))
* **sanitise:** Handle named-dataset metadata layout in the sources check ([#619](https://github.com/ecmwf/anemoi-inference/issues/619)) ([37b5658](https://github.com/ecmwf/anemoi-inference/commit/37b56585c79735322783e66c032684e55ebf2ef0))

## [0.13.0](https://github.com/ecmwf/anemoi-inference/compare/0.12.0...0.13.0) (2026-10-21)

### Release Highlights
#### Easier filtering of output variables
Output variable filtering has been improved with support for a `select` or `drop` operation. Glob patterns are supported, as well as filtering based on the variable's metadata. For more information, see the [documentation](https://anemoi.readthedocs.io/projects/inference/en/latest/inference/configs/outputs.html#variables).

```yaml
output:
  grib:
    path: /path/to/output.grib
    variables:
      select:
        - 2t
        - "z_*"
        - "*_850"
```

#### New default runner: `auto`
The `auto` runner automatically selects the runner based on the `task` defined in the checkpoint metadata. This runner is now the default. Manual selection of the runner is still possible by specifying a different runner in the config.

#### Controlling the seed
The PyTorch seed can now be controlled via the config or CLI, allowing for more reproducible results. If omitted or set to `None`, a random seed will be generated (identical to the old behaviour). The Runner will now also print the seed being used at runtime.

In the config:
```yaml
seed: 42
```

In the CLI:
```bash
anemoi-inference run config.yaml seed=42
```

#### Breaking API change
The signature of `create_input_state()` on all `Input` objects has changed: instead of a single date, this function now takes a list of dates. Calculation of the input offsets has moved outside the function. Users must now provide the exact datetimes for which to prepare the initial state. For example, for a model with 6h stepping and two input steps:

```python
from anemoi.inference.inputs.dataset import DatasetInput
from datetime import datetime, timedelta

initial_date = datetime(2026, 10, 21, 0, 0)
dates = [initial_date - timedelta(hours=6), initial_date]

input_state = DatasetInput(...).create_input_state(dates=dates)
```

#### Technical documentation
Work has started on improving the [technical documentation](https://anemoi.readthedocs.io/projects/inference/en/latest/dev/dev-guide.html) aimed at developers and contributors. Feedback and/or contributions are welcome.

### All Changes

### ⚠ BREAKING CHANGES

* **inputs:** Change date handling for initial conditions ([#583](https://github.com/ecmwf/anemoi-inference/issues/583))

### Features

* Add coordinate_reorder pre-processor to fix input grid point-order mismatch ([#585](https://github.com/ecmwf/anemoi-inference/issues/585)) ([6663ab0](https://github.com/ecmwf/anemoi-inference/commit/6663ab06e0680be87b72c8a7c740538757bf59b5))
* **config:** Add option to set torch seed ([#606](https://github.com/ecmwf/anemoi-inference/issues/606)) ([fc96042](https://github.com/ecmwf/anemoi-inference/commit/fc960428e33fb4349acea37343f616e60f8083cd))
* **config:** Dynamic runner selection using a new AutoFactory  ([#592](https://github.com/ecmwf/anemoi-inference/issues/592)) ([f31c21b](https://github.com/ecmwf/anemoi-inference/commit/f31c21b19bbd5df1f217c47b290edeb7f53e5d3c))
* **inputs/ekd:** Add logging for filter by variable ([#608](https://github.com/ecmwf/anemoi-inference/issues/608)) ([d92d102](https://github.com/ecmwf/anemoi-inference/commit/d92d102dd171bf69af251a050f3b1d35054615e5))
* **inputs:** Change date handling for initial conditions ([#583](https://github.com/ecmwf/anemoi-inference/issues/583)) ([c4bc903](https://github.com/ecmwf/anemoi-inference/commit/c4bc903f83229b18ddfffebcabc0de73b8cb2437))
* **outputs/parallel:** Configurable chunking strategies ([#574](https://github.com/ecmwf/anemoi-inference/issues/574)) ([68d45cd](https://github.com/ecmwf/anemoi-inference/commit/68d45cd70275be19671b77a3bcd8aa8da826f65f))
* **outputs:** Add exclusion option for variables in output  ([#580](https://github.com/ecmwf/anemoi-inference/issues/580)) ([f4de538](https://github.com/ecmwf/anemoi-inference/commit/f4de5384921103aa85b02850bd8a2e2dbd9f00e5))
* **outputs:** Allow for wildcard and MARS variable filtering on outputs ([#604](https://github.com/ecmwf/anemoi-inference/issues/604)) ([9917283](https://github.com/ecmwf/anemoi-inference/commit/991728312f1b734dc4aa5f4a440372cfeb5f1c71))


### Bug Fixes

* **deps:** Pin xarray to last version with zarr2 support ([#594](https://github.com/ecmwf/anemoi-inference/issues/594)) ([b530bcc](https://github.com/ecmwf/anemoi-inference/commit/b530bcc56b0cb097d2a277a5583092cb715cb5bb))
* **inputs/cutout:** Restore fallback to checkpoint metadata ([#579](https://github.com/ecmwf/anemoi-inference/issues/579)) ([b1209af](https://github.com/ecmwf/anemoi-inference/commit/b1209af32c3188e12de9a938e617f0f1fa9a6386))
* **metadata:** Correctly resolve checkpoint variable names in default_namer ([#573](https://github.com/ecmwf/anemoi-inference/issues/573)) ([88c1ec1](https://github.com/ecmwf/anemoi-inference/commit/88c1ec13632c570f246cc2580ce324e45f36a03b))
* **outputs/grib:** Ensure initial state is post processed before template lookup ([#587](https://github.com/ecmwf/anemoi-inference/issues/587)) ([59549b9](https://github.com/ecmwf/anemoi-inference/commit/59549b9f4ca778a7132584fa4b6df7d3631a053b))
* **requests:** Lazy import of grib utils ([#590](https://github.com/ecmwf/anemoi-inference/issues/590)) ([46a226f](https://github.com/ecmwf/anemoi-inference/commit/46a226f78564315911cb88e31c85654ec609cd33))
* **runners/auto:** Fallback to forecaster if task is None ([#603](https://github.com/ecmwf/anemoi-inference/issues/603)) ([9505dd0](https://github.com/ecmwf/anemoi-inference/commit/9505dd0926ec3c5dea9308813cc7859bfdad755a))
* **runners/default:** Add offset-forecaster alias ([#613](https://github.com/ecmwf/anemoi-inference/issues/613)) ([a211386](https://github.com/ecmwf/anemoi-inference/commit/a2113868a0a748e9fed0a5998e7a24dd81e638de))
* **runners/parallel:** Destroy process group once after execution ([#593](https://github.com/ecmwf/anemoi-inference/issues/593)) ([0c0a989](https://github.com/ecmwf/anemoi-inference/commit/0c0a989d4794eded4b4269044774ad19e2114e74))
* **runner:** Support input-only datasets without a decoder ([#605](https://github.com/ecmwf/anemoi-inference/issues/605)) ([4e56a4d](https://github.com/ecmwf/anemoi-inference/commit/4e56a4d9b597e2a6cf1c9ac3347b797b3afeaf69))


### Performance Improvements

* **inputs/ekd:** Filter by date before pre-processing fieldlist ([#583](https://github.com/ecmwf/anemoi-inference/issues/583)) ([c4bc903](https://github.com/ecmwf/anemoi-inference/commit/c4bc903f83229b18ddfffebcabc0de73b8cb2437))


### Documentation

* Add Developer docs ([#584](https://github.com/ecmwf/anemoi-inference/issues/584)) ([c8f12d7](https://github.com/ecmwf/anemoi-inference/commit/c8f12d774012f34e9e8b7c41987b0fa2ab429619))
* Document runner class configurations, including overrides and custom runner classes. ([#600](https://github.com/ecmwf/anemoi-inference/issues/600)) ([1b27b92](https://github.com/ecmwf/anemoi-inference/commit/1b27b92835024403a57913d4b4f2bce56b2b0e65))

## [0.12.0](https://github.com/ecmwf/anemoi-inference/compare/0.11.2...0.12.0) (2026-09-04)


### ⚠ BREAKING CHANGES

* **netcdf output:** Produce netCDF-files that follow CF conventions ([#549](https://github.com/ecmwf/anemoi-inference/issues/549))

### Features

* **netcdf output:** Produce netCDF-files that follow CF conventions ([#549](https://github.com/ecmwf/anemoi-inference/issues/549)) ([29dc717](https://github.com/ecmwf/anemoi-inference/commit/29dc717d8c513d22f658fb911123fa6e171af586))
* Support flexible timestepping ([#560](https://github.com/ecmwf/anemoi-inference/issues/560)) ([52b1483](https://github.com/ecmwf/anemoi-inference/commit/52b1483bfd135a9dcaeaa32469b96c9e6d38f3ba))


### Bug Fixes

* **retrieve:** Ensure we flush/close file we write requests to ([#564](https://github.com/ecmwf/anemoi-inference/issues/564)) ([ec88a85](https://github.com/ecmwf/anemoi-inference/commit/ec88a8540383fa2eedcbe05d9040a5b156b05514))


### Performance Improvements

* **rollout:** Roll prognostics in place ([#566](https://github.com/ecmwf/anemoi-inference/issues/566)) ([d92aaf7](https://github.com/ecmwf/anemoi-inference/commit/d92aaf72f847738c03070ad42215f8f81e51c139))

## [0.11.2](https://github.com/ecmwf/anemoi-inference/compare/0.11.1...0.11.2) (2026-07-30)


### Features

* Add mid processors ([#473](https://github.com/ecmwf/anemoi-inference/issues/473)) ([3f79e43](https://github.com/ecmwf/anemoi-inference/commit/3f79e43a629f07005fe58d43b40ffed7a0cc77cb))
* Create and ship py.typed ([#552](https://github.com/ecmwf/anemoi-inference/issues/552)) ([08ca73b](https://github.com/ecmwf/anemoi-inference/commit/08ca73bcee68f9f0fccee6962e048900a36fbba8))
* **dataset input:** Add use_trajectories option ([#530](https://github.com/ecmwf/anemoi-inference/issues/530)) ([ee35fc0](https://github.com/ecmwf/anemoi-inference/commit/ee35fc01dedf1b172a6801a326d8adc381a77a27))
* **dataset input:** Add warning for preprocessors ([#525](https://github.com/ecmwf/anemoi-inference/issues/525)) ([eaeb36f](https://github.com/ecmwf/anemoi-inference/commit/eaeb36fae30c754a03b8dc0442fc56373b6bedef))
* **grib output:** Allow configuration of missing_value sentinel ([#526](https://github.com/ecmwf/anemoi-inference/issues/526)) ([5aeab45](https://github.com/ecmwf/anemoi-inference/commit/5aeab450af6fc8f8284a09f896f90ddb34d78689))
* **inputs:** Add opendap input source ([#554](https://github.com/ecmwf/anemoi-inference/issues/554)) ([e93b799](https://github.com/ecmwf/anemoi-inference/commit/e93b7997f141dcd450ab3e09301325da21ea84ee))
* **post processors:** Include metadata in wrap_state and refactor forward ([#539](https://github.com/ecmwf/anemoi-inference/issues/539)) ([e0ccb4f](https://github.com/ecmwf/anemoi-inference/commit/e0ccb4fc3077570f2cb675539212b531ea89a471))
* **temporal downscaler:** Enable trajectory datasets ([#519](https://github.com/ecmwf/anemoi-inference/issues/519)) ([68ceb80](https://github.com/ecmwf/anemoi-inference/commit/68ceb80167418efc60a65ce2e52bf3e6f4346233))
* **truth output:** Option to write diagnostics ([#535](https://github.com/ecmwf/anemoi-inference/issues/535)) ([a33adf6](https://github.com/ecmwf/anemoi-inference/commit/a33adf68e093b21a9496011b4b34a2d1843db56d))


### Bug Fixes

* **inputs:** Fdb source ([#538](https://github.com/ecmwf/anemoi-inference/issues/538)) ([ad85686](https://github.com/ecmwf/anemoi-inference/commit/ad85686e697a29d6e88e0c32072d76681b873ab1))
* Invalid use of units config ([#548](https://github.com/ecmwf/anemoi-inference/issues/548)) ([1616a87](https://github.com/ecmwf/anemoi-inference/commit/1616a871ed8d6e5ab85e4e701417e734b6a1d16b))
* **parallel output:** Convert num_writers to integer before validation ([#553](https://github.com/ecmwf/anemoi-inference/issues/553)) ([f0bbf87](https://github.com/ecmwf/anemoi-inference/commit/f0bbf87c344b9afea798d331d60d74addcc30abd))
* **parallel output:** Grib input templates ([#547](https://github.com/ecmwf/anemoi-inference/issues/547)) ([ed7f07c](https://github.com/ecmwf/anemoi-inference/commit/ed7f07c07bbd93efb03a7c53c47fb0a005dd0783))
* **parallel output:** Remove unpicklable state entry and add integration test ([#557](https://github.com/ecmwf/anemoi-inference/issues/557)) ([749554e](https://github.com/ecmwf/anemoi-inference/commit/749554e97bb5199aac2192d02e08f239b0db7ace))
* **parallel output:** Support parallel grib archive requests ([#537](https://github.com/ecmwf/anemoi-inference/issues/537)) ([3b1ca61](https://github.com/ecmwf/anemoi-inference/commit/3b1ca6159f3c70bb7dfe40438d7d3f64b3685dbd))
* **temporal downscaler:** Do not squeeze time dimension ([#550](https://github.com/ecmwf/anemoi-inference/issues/550)) ([e610e85](https://github.com/ecmwf/anemoi-inference/commit/e610e85a2221cd4e9b5598434192d15b1c0816de))

## [0.11.1](https://github.com/ecmwf/anemoi-inference/compare/0.11.0...0.11.1) (2026-06-22)


### Features

* Check units ([#513](https://github.com/ecmwf/anemoi-inference/issues/513)) ([e1b728c](https://github.com/ecmwf/anemoi-inference/commit/e1b728c73b465ae8f75ec71104591a56596fcd1c))
* **outputs:** Parallel writing output ([#501](https://github.com/ecmwf/anemoi-inference/issues/501)) ([92aea07](https://github.com/ecmwf/anemoi-inference/commit/92aea07f6f2d2e710dbc6d0c006a779dffb39711))
* Warn if patch_metadata adds new keys ([#506](https://github.com/ecmwf/anemoi-inference/issues/506)) ([947ecf1](https://github.com/ecmwf/anemoi-inference/commit/947ecf1aeb0775cb1ce9a0bf85a694e4cf931d80)), closes [#452](https://github.com/ecmwf/anemoi-inference/issues/452)


### Bug Fixes

* Change VariableFromMarsVocabulary to Variable.from_dict ([#517](https://github.com/ecmwf/anemoi-inference/issues/517)) ([65ff106](https://github.com/ecmwf/anemoi-inference/commit/65ff1069e1e29bd75d3e42910c95e7b0d131c441))
* **coupling:** Update coupled runner to new multi-dataset design ([#497](https://github.com/ecmwf/anemoi-inference/issues/497)) ([de4cc0d](https://github.com/ecmwf/anemoi-inference/commit/de4cc0decd47dd593d2bb04cf9247e57a216d3cd))
* **inputs/ekd:** Update geography information handling unstructured grids ([#516](https://github.com/ecmwf/anemoi-inference/issues/516)) ([3272509](https://github.com/ecmwf/anemoi-inference/commit/3272509600eb865e8c5aa2a14de7f0da509be6aa))
* **parallel runner:** Reorder configuration steps ([#509](https://github.com/ecmwf/anemoi-inference/issues/509)) ([c361caf](https://github.com/ecmwf/anemoi-inference/commit/c361cafba7f42c292c91e4fca05634cb53c0c735))
* **temporal downscaler:** Patch data requests list of steps ([#512](https://github.com/ecmwf/anemoi-inference/issues/512)) ([1b00efd](https://github.com/ecmwf/anemoi-inference/commit/1b00efd249fcb4d6b0fd09ed604e821d1ff2e657))


### Performance Improvements

* **ekd:** Select datetime before cloning fields ([#505](https://github.com/ecmwf/anemoi-inference/issues/505)) ([9cc8ade](https://github.com/ecmwf/anemoi-inference/commit/9cc8adef94b40288b0da86171f874414879720c3))

## [0.11.0](https://github.com/ecmwf/anemoi-inference/compare/0.10.1...0.11.0) (2026-05-06)


### Features

* Full multi-dataset support ([#463](https://github.com/ecmwf/anemoi-inference/issues/463)) ([adc79b0](https://github.com/ecmwf/anemoi-inference/commit/adc79b0202d50c88a321d18cc87d67892a416315))
* **metadata:** Add input and output shape attributes ([#492](https://github.com/ecmwf/anemoi-inference/issues/492)) ([6954425](https://github.com/ecmwf/anemoi-inference/commit/695442506e3c978855b81a55b037097e4690bacf))
* **patch:** Support for multi-dataset checkpoint patching ([#496](https://github.com/ecmwf/anemoi-inference/issues/496)) ([cbe9249](https://github.com/ecmwf/anemoi-inference/commit/cbe92495ddbf955c689ee4c1f1155e4ef1cf4746))
* **post-processors:** Allow using the filter's forward method in forward_transform_filter ([#491](https://github.com/ecmwf/anemoi-inference/issues/491)) ([c039f14](https://github.com/ecmwf/anemoi-inference/commit/c039f145c3942ac79ed45e61f94d63a1e93b3740))
* Rename interpolator to temporal downscaler ([#488](https://github.com/ecmwf/anemoi-inference/issues/488)) ([524583f](https://github.com/ecmwf/anemoi-inference/commit/524583ff2307123549bb6a7368fdc8bf3a7c250c))


### Bug Fixes

* **cutout input:** Fetch correct coordinates from checkpoint in cutout source ([#483](https://github.com/ecmwf/anemoi-inference/issues/483)) ([1ddb1be](https://github.com/ecmwf/anemoi-inference/commit/1ddb1be4c7f0f99aec7d91a8c93dd4f8441ed39a))


### Performance Improvements

* **forcings:** Skip loading of initial forcings already in input state ([#498](https://github.com/ecmwf/anemoi-inference/issues/498)) ([e540cd2](https://github.com/ecmwf/anemoi-inference/commit/e540cd26de4c80691e5072cf9c8e7d9de6e8e979))
* **post-processors:** Excessive memory copying in post-processing pipeline ([#493](https://github.com/ecmwf/anemoi-inference/issues/493)) ([9ace127](https://github.com/ecmwf/anemoi-inference/commit/9ace127f3916e9ce39d90e78dd458f57b00ded22))


### Miscellaneous Chores

* Bump next release to 0.11.0 ([b23c4c8](https://github.com/ecmwf/anemoi-inference/commit/b23c4c8b6b902845853d038ed1f68be0e08a709a))

## [0.10.1](https://github.com/ecmwf/anemoi-inference/compare/0.10.0...0.10.1) (2026-04-13)


### Features

* Add a MaskValues processor ([#458](https://github.com/ecmwf/anemoi-inference/issues/458)) ([3003f20](https://github.com/ecmwf/anemoi-inference/commit/3003f2092e3ef51dc925fbf2dc5fd01bc66167fb))
* Alter config flow of processor ([#459](https://github.com/ecmwf/anemoi-inference/issues/459)) ([86f85c9](https://github.com/ecmwf/anemoi-inference/commit/86f85c9d639fb4a66c0f9fca587f760e11379ce1))
* **zarr output:** Add support for writing directly to s3-buckets ([#481](https://github.com/ecmwf/anemoi-inference/issues/481)) ([da59b6a](https://github.com/ecmwf/anemoi-inference/commit/da59b6a004d40f227e11f641dad20233becdb467))


### Bug Fixes

* **metadata:** `select_variables` return all variables by default ([#476](https://github.com/ecmwf/anemoi-inference/issues/476)) ([ce65e50](https://github.com/ecmwf/anemoi-inference/commit/ce65e502fb0f093215925261d77d16e4f8eb1924))
* **metadata:** Use inference metadata to get explicit times ([#466](https://github.com/ecmwf/anemoi-inference/issues/466)) ([d97d73b](https://github.com/ecmwf/anemoi-inference/commit/d97d73b8a3f0fa28e0b924c7300741f166a97dcc))
* **patch:** Remove outdated import and assert ckpt type ([#485](https://github.com/ecmwf/anemoi-inference/issues/485)) ([4d1d058](https://github.com/ecmwf/anemoi-inference/commit/4d1d0585cfcc004c8178ffbd0fae8cbe005be655))
* **provenance:** Prevent false warning in environment validation ([#475](https://github.com/ecmwf/anemoi-inference/issues/475)) ([83e199d](https://github.com/ecmwf/anemoi-inference/commit/83e199dcb81c1e9c7d882c1e86abe537883b36ba))
* **provenance:** Remove premature version parse ([#470](https://github.com/ecmwf/anemoi-inference/issues/470)) ([eceeed0](https://github.com/ecmwf/anemoi-inference/commit/eceeed00618790dcaae4689953e895fb12f8e6ce))
* **zarr output:** Change dimension of latitude and longitude ([#479](https://github.com/ecmwf/anemoi-inference/issues/479)) ([0281a24](https://github.com/ecmwf/anemoi-inference/commit/0281a24f7bd64c4c6f48fb868a953b8601a817f4))
* **zarr output:** Missing inner-level post-processor config ([#477](https://github.com/ecmwf/anemoi-inference/issues/477)) ([d345c3e](https://github.com/ecmwf/anemoi-inference/commit/d345c3ec1eb7b84cdde82d6ab278da49fa14cd5d))

## [0.10.0](https://github.com/ecmwf/anemoi-inference/compare/0.9.1...0.10.0) (2026-03-13)


### ⚠ BREAKING CHANGES

* **runners:** Remove single-out interpolator runner in favour of multi-out ([#435](https://github.com/ecmwf/anemoi-inference/issues/435))

### Features

* **inputs:** Add NetCDF input & generalise FieldListInput ([#405](https://github.com/ecmwf/anemoi-inference/issues/405)) ([ee490c6](https://github.com/ecmwf/anemoi-inference/commit/ee490c611a9b3cf31436794dc4eb5ef8a3a60b87))
* Multi out interpolator ([#409](https://github.com/ecmwf/anemoi-inference/issues/409)) ([1f14b07](https://github.com/ecmwf/anemoi-inference/commit/1f14b0795373c1f7e8fd6a8108a54a3474ca1c41))
* Multi step prediction ([#380](https://github.com/ecmwf/anemoi-inference/issues/380)) ([4f194a4](https://github.com/ecmwf/anemoi-inference/commit/4f194a4422495d7e65e2d5a36248997e7f076e8a))
* **runners:** Remove single-out interpolator runner in favour of multi-out ([#435](https://github.com/ecmwf/anemoi-inference/issues/435)) ([451c921](https://github.com/ecmwf/anemoi-inference/commit/451c921a9e1ca27f1df5c81f895fb0455c452898))


### Bug Fixes

* Allow accumulation of negative fields. ([#454](https://github.com/ecmwf/anemoi-inference/issues/454)) ([76c1621](https://github.com/ecmwf/anemoi-inference/commit/76c1621bb24417ab20ef5f3514553e6b0b9e8fc1))
* **grib:** Archive collector hindcasts wrong `date` ([#445](https://github.com/ecmwf/anemoi-inference/issues/445)) ([d963820](https://github.com/ecmwf/anemoi-inference/commit/d963820b97c69e5cc658daf2d532e5a033feacad))
* **grib:** Archive collector wrong `hdate` in mars namespace ([#442](https://github.com/ecmwf/anemoi-inference/issues/442)) ([d181fae](https://github.com/ecmwf/anemoi-inference/commit/d181faec72aa6dacc8f3fb4d7fa552795cba0bd2))
* Netcdf multi out interp ([#447](https://github.com/ecmwf/anemoi-inference/issues/447)) ([830bf18](https://github.com/ecmwf/anemoi-inference/commit/830bf18d8c61809ae329695c415e29602175227b))
* Postproc before open ([#457](https://github.com/ecmwf/anemoi-inference/issues/457)) ([312f0fc](https://github.com/ecmwf/anemoi-inference/commit/312f0fcf40e57a0632d4266a974dfd2fbc41bcb4))
* Remove unsupported trajectory key from dataset configuration ([#438](https://github.com/ecmwf/anemoi-inference/issues/438)) ([14b1137](https://github.com/ecmwf/anemoi-inference/commit/14b1137289213122686ceeafb2b5d57ff141a4d5))
* **retrieve:** Crash when staging dates due to missing date ([#444](https://github.com/ecmwf/anemoi-inference/issues/444)) ([4c32bc0](https://github.com/ecmwf/anemoi-inference/commit/4c32bc0a4e6688c1a189621b63e383fbc4fb6ec0))
* Support new dataloader `dataset_config` for dataset input ([#450](https://github.com/ecmwf/anemoi-inference/issues/450)) ([b9aaee5](https://github.com/ecmwf/anemoi-inference/commit/b9aaee5df86614cad9d8d08b76876a4be4e980db))


### Documentation

* Remove outdated output documentation and document extract postprocessors ([#440](https://github.com/ecmwf/anemoi-inference/issues/440)) ([cc68bfe](https://github.com/ecmwf/anemoi-inference/commit/cc68bfea0f49900f346ffd77cad0b02936140ed0))

## [0.9.1](https://github.com/ecmwf/anemoi-inference/compare/0.9.0...0.9.1) (2026-02-18)


### Features

* Provide YAML file to `patch_metadata` ([#433](https://github.com/ecmwf/anemoi-inference/issues/433)) ([88c8b6a](https://github.com/ecmwf/anemoi-inference/commit/88c8b6a7faf1aae31aeb32163811dc3de3aa7ee2))


### Bug Fixes

* Multi-out-backward-compatibility ([#429](https://github.com/ecmwf/anemoi-inference/issues/429)) ([0a1e518](https://github.com/ecmwf/anemoi-inference/commit/0a1e518a129e7960e60e84885da6bca5a13dec58))
* Time interpolator for grib and forecast data ([#412](https://github.com/ecmwf/anemoi-inference/issues/412)) ([826468e](https://github.com/ecmwf/anemoi-inference/commit/826468ea4e6eb0cb59c995c75d1f2e86c66da328))
* Version provenance information broken  ([#434](https://github.com/ecmwf/anemoi-inference/issues/434)) ([dd830b4](https://github.com/ecmwf/anemoi-inference/commit/dd830b48eafcee4acea3b7568ddf021984ec4cdb))


### Documentation

* Add documentation for output configuration parameters ([#430](https://github.com/ecmwf/anemoi-inference/issues/430)) ([7f47ed5](https://github.com/ecmwf/anemoi-inference/commit/7f47ed56929da70093a084f95253ebe926468410))
* Update forcings configuration documentation ([#431](https://github.com/ecmwf/anemoi-inference/issues/431)) ([55ab74e](https://github.com/ecmwf/anemoi-inference/commit/55ab74e974f9c9fe2c2246cd992415312d7acd9c))

## [0.9.0](https://github.com/ecmwf/anemoi-inference/compare/0.8.3...0.9.0) (2026-01-28)


### ⚠ BREAKING CHANGES

* Remove Python 3.10 support ([#415](https://github.com/ecmwf/anemoi-inference/issues/415))
* **config:** Remove `report_errors`
* **outputs:** Remove `apply_mask`
* **outputs:** Remove `assign_mask`
* **outputs:** Remove `extract_lam`
* **outputs:** Remove `masked`
* **runners:** Remove `crps` runner
* **runners:** Remove `cutout` runner
* **input:** Remove explicit ICON Input
* **parallel runner:** Add cluster environments ([#365](https://github.com/ecmwf/anemoi-inference/issues/365))

### Features

* **config:** Remove `report_errors` ([f3c0256](https://github.com/ecmwf/anemoi-inference/commit/f3c0256f5cc3103438a9bcc9902cfa1b83881089))
* **input:** Remove explicit ICON Input ([f3c0256](https://github.com/ecmwf/anemoi-inference/commit/f3c0256f5cc3103438a9bcc9902cfa1b83881089))
* **multi-dataset:** Support new checkpoints with single dataset name `data` ([#403](https://github.com/ecmwf/anemoi-inference/issues/403)) ([e344f7d](https://github.com/ecmwf/anemoi-inference/commit/e344f7d935f8d09da0ce48209fee100f8872bc24))
* **outputs:** Remove `apply_mask` ([f3c0256](https://github.com/ecmwf/anemoi-inference/commit/f3c0256f5cc3103438a9bcc9902cfa1b83881089))
* **outputs:** Remove `assign_mask` ([f3c0256](https://github.com/ecmwf/anemoi-inference/commit/f3c0256f5cc3103438a9bcc9902cfa1b83881089))
* **outputs:** Remove `extract_lam` ([f3c0256](https://github.com/ecmwf/anemoi-inference/commit/f3c0256f5cc3103438a9bcc9902cfa1b83881089))
* **outputs:** Remove `masked` ([f3c0256](https://github.com/ecmwf/anemoi-inference/commit/f3c0256f5cc3103438a9bcc9902cfa1b83881089))
* **parallel runner:** Add cluster environments ([#365](https://github.com/ecmwf/anemoi-inference/issues/365)) ([3f28150](https://github.com/ecmwf/anemoi-inference/commit/3f281507086e6ca3da614d7df412afe81f39b704))
* Remove Python 3.10 support ([#415](https://github.com/ecmwf/anemoi-inference/issues/415)) ([3cdb3f8](https://github.com/ecmwf/anemoi-inference/commit/3cdb3f870204efae152086dc3ae2471131450671))
* **runners:** Remove `crps` runner ([f3c0256](https://github.com/ecmwf/anemoi-inference/commit/f3c0256f5cc3103438a9bcc9902cfa1b83881089))
* **runners:** Remove `cutout` runner ([f3c0256](https://github.com/ecmwf/anemoi-inference/commit/f3c0256f5cc3103438a9bcc9902cfa1b83881089))


### Bug Fixes

* **grib:** Update builtin templates ([#421](https://github.com/ecmwf/anemoi-inference/issues/421)) ([85367da](https://github.com/ecmwf/anemoi-inference/commit/85367da4c7ebc13d956037af861a28f03b62622f))
* **multi-dataset:** Training dataset metadata ([#418](https://github.com/ecmwf/anemoi-inference/issues/418)) ([12557e8](https://github.com/ecmwf/anemoi-inference/commit/12557e87166de67b29527f001e52ce839019dac2))
* **parallel:** Add priority to clusters ([#408](https://github.com/ecmwf/anemoi-inference/issues/408)) ([3401142](https://github.com/ecmwf/anemoi-inference/commit/340114260c75286e5b81d68b369f02f906283d79))
* Remove deprecated usage in `mock_model` ([#420](https://github.com/ecmwf/anemoi-inference/issues/420)) ([7083a6d](https://github.com/ecmwf/anemoi-inference/commit/7083a6d98fbaa67de175dbe998618a3ad080a5f3))


### Documentation

* Rebuild docs to add quickstart ([#404](https://github.com/ecmwf/anemoi-inference/issues/404)) ([a0b547c](https://github.com/ecmwf/anemoi-inference/commit/a0b547cbc18b2694de825796a4d43d2b533d4921))

## [0.8.3](https://github.com/ecmwf/anemoi-inference/compare/0.8.2...0.8.3) (2025-12-10)


### Features

* **grib:** Control behaviour of negative output steps ([#392](https://github.com/ecmwf/anemoi-inference/issues/392)) ([c814abb](https://github.com/ecmwf/anemoi-inference/commit/c814abb24c2097bc17ad425ffd80cda4bde03781))
* **grib:** Improve template manager ([#383](https://github.com/ecmwf/anemoi-inference/issues/383)) ([5731f0e](https://github.com/ecmwf/anemoi-inference/commit/5731f0ea416b3352c01ed46b2f01da08b8d55105))
* **interpolator:** Default mars request from forecast ([#397](https://github.com/ecmwf/anemoi-inference/issues/397)) ([4be90bd](https://github.com/ecmwf/anemoi-inference/commit/4be90bdd993bcc83859964edc0d1d780c41dfb69))


### Bug Fixes

* **cutout input:** Shape mismatch in Cutout.load_forcings_state ([#395](https://github.com/ecmwf/anemoi-inference/issues/395)) ([e6c3453](https://github.com/ecmwf/anemoi-inference/commit/e6c34536856c3d5e64eef94a072a8e6bcdd00a68))


### Documentation

* **external-graph:** Add warning about change in anemoi-graphs=0.8 ([#396](https://github.com/ecmwf/anemoi-inference/issues/396)) ([8cf5c7f](https://github.com/ecmwf/anemoi-inference/commit/8cf5c7fe1dc9532a5ddef259a3bf919f63698fe2))

## [0.8.2](https://github.com/ecmwf/anemoi-inference/compare/0.8.1...0.8.2) (2025-11-26)


### Features

* Add option to preload checkpoints ([#362](https://github.com/ecmwf/anemoi-inference/issues/362)) ([b9d3a19](https://github.com/ecmwf/anemoi-inference/commit/b9d3a1972d15228eb886b22de36a7bf2f211826e))
* **postprocessor:** Add inverse option in extract mask ([#378](https://github.com/ecmwf/anemoi-inference/issues/378)) ([1e49ba3](https://github.com/ecmwf/anemoi-inference/commit/1e49ba3a810888bf2d8f3c4ec701e4b59b7480b0))
* Rich tables ([#363](https://github.com/ecmwf/anemoi-inference/issues/363)) ([c32ab4f](https://github.com/ecmwf/anemoi-inference/commit/c32ab4f93b6551919ebf7cb1ad05e205ce02cf10))


### Bug Fixes

* Boundary forcings ([#388](https://github.com/ecmwf/anemoi-inference/issues/388)) ([a412434](https://github.com/ecmwf/anemoi-inference/commit/a412434a9bc2d2af94c7130f49de03b0822d9ca6))
* OmegaConf loading differs from yaml ([#374](https://github.com/ecmwf/anemoi-inference/issues/374)) ([05a0739](https://github.com/ecmwf/anemoi-inference/commit/05a0739a06bd4c3d8e53613297c8eef9aa9c3e3a))

## [0.8.1](https://github.com/ecmwf/anemoi-inference/compare/0.8.0...0.8.1) (2025-11-05)


### Features

* Add support for interpolator  (https://github.com/ecmwf/anemoi-inference/pull/335) ([1418990](https://github.com/ecmwf/anemoi-inference/commit/14189907b4f4e3b204b7994f828831b8aa51e9b6))
* **checkpoint,metadata:** Add more variable to index mapping functions ([#364](https://github.com/ecmwf/anemoi-inference/issues/364)) ([60c2d86](https://github.com/ecmwf/anemoi-inference/commit/60c2d8664d20fd9dc2062bcdb6f5417e06fdb674))
* **post-processor:** Add `as_slice` option to `extract_mask` post-processor ([#358](https://github.com/ecmwf/anemoi-inference/issues/358)) ([0ad4d96](https://github.com/ecmwf/anemoi-inference/commit/0ad4d960d878fe250249acac521c62296ab76368))


### Bug Fixes

* Cleanup inputs due to recent merges ([#352](https://github.com/ecmwf/anemoi-inference/issues/352)) ([fd5a070](https://github.com/ecmwf/anemoi-inference/commit/fd5a070e85d81439985aad66555feb596f308acf))
* **dummy input:** Skip `valid_datetime` from metadata ([#359](https://github.com/ecmwf/anemoi-inference/issues/359)) ([fc7a474](https://github.com/ecmwf/anemoi-inference/commit/fc7a47476d4414e3e5590d484c671dc2b9579d62))
* **grib:** Skip `stream` if local extension not present in template ([#367](https://github.com/ecmwf/anemoi-inference/issues/367)) ([7135c09](https://github.com/ecmwf/anemoi-inference/commit/7135c0926308975bcee89304dd0f5cd32446302f))
* **input cutout:** `CutoutInput` improvements and upgrades ([#355](https://github.com/ecmwf/anemoi-inference/issues/355)) ([00c64c0](https://github.com/ecmwf/anemoi-inference/commit/00c64c031c59d7c3a9c0c6fe4823e3fb2753b330)), closes [#356](https://github.com/ecmwf/anemoi-inference/issues/356)
* **plot output:** Plotting metadata needed paramID ([#357](https://github.com/ecmwf/anemoi-inference/issues/357)) ([91a6625](https://github.com/ecmwf/anemoi-inference/commit/91a6625c9a988b961f99bfd598ba40f8326ab0a5))
* **retrieve:** Default input type ([#361](https://github.com/ecmwf/anemoi-inference/issues/361)) ([fd1bbdc](https://github.com/ecmwf/anemoi-inference/commit/fd1bbdcbd58f2375371a25e7898e33201acf66c0))
* Revise project disclaimer and maturity status ([#369](https://github.com/ecmwf/anemoi-inference/issues/369)) ([76b57b9](https://github.com/ecmwf/anemoi-inference/commit/76b57b9b77cb7b82e900978bfe332854a155f231))
* Unify function signature of pre & post processors ([1418990](https://github.com/ecmwf/anemoi-inference/commit/14189907b4f4e3b204b7994f828831b8aa51e9b6))

## [0.8.0](https://github.com/ecmwf/anemoi-inference/compare/0.7.3...0.8.0) (2025-10-15)


### Features

* Add requirements subcommand ([#245](https://github.com/ecmwf/anemoi-inference/issues/245)) ([fd0877c](https://github.com/ecmwf/anemoi-inference/commit/fd0877cd2ca054a3c57804a79dc7e9471a019cba))
* Better support for dynamic forcings and coupling in prepml ([#262](https://github.com/ecmwf/anemoi-inference/issues/262)) ([fd0877c](https://github.com/ecmwf/anemoi-inference/commit/fd0877cd2ca054a3c57804a79dc7e9471a019cba))
* Lazy torch loading ([#277](https://github.com/ecmwf/anemoi-inference/issues/277)) ([fd0877c](https://github.com/ecmwf/anemoi-inference/commit/fd0877cd2ca054a3c57804a79dc7e9471a019cba))
* Replace no grad with inference mode ([#331](https://github.com/ecmwf/anemoi-inference/issues/331)) ([4b7c495](https://github.com/ecmwf/anemoi-inference/commit/4b7c4955d97b49ae232a836bba09773a69e0c807))
* Support empty input files ([#342](https://github.com/ecmwf/anemoi-inference/issues/342)) ([8078a89](https://github.com/ecmwf/anemoi-inference/commit/8078a8975bb6bce2b2404ce4a1a21d3da4ca03cb))


### Bug Fixes

* Consolidate path behaviour on outputs ([#339](https://github.com/ecmwf/anemoi-inference/issues/339)) ([ba8faf1](https://github.com/ecmwf/anemoi-inference/commit/ba8faf1a9a4d9b41bc45174d350cd2c0f767acd8))
* **metadata:** Patching when receiving entry is not a dict ([#338](https://github.com/ecmwf/anemoi-inference/issues/338)) ([ff222e2](https://github.com/ecmwf/anemoi-inference/commit/ff222e212ba571c804b8214e8c1765344a0427e2))
* Netcdf incorrect shape when using extract post-processors ([#346](https://github.com/ecmwf/anemoi-inference/issues/346)) ([95c23ae](https://github.com/ecmwf/anemoi-inference/commit/95c23ae659daae8fb97b9b31e80df72e069c1269)), closes [#341](https://github.com/ecmwf/anemoi-inference/issues/341)
* **parallel runner:** Support base class with main_argument decorator ([#333](https://github.com/ecmwf/anemoi-inference/issues/333)) ([7ec5cce](https://github.com/ecmwf/anemoi-inference/commit/7ec5cce1d83c9be008ad4e64dde9cd16e99a09f1))
* Update cutout due to [#262](https://github.com/ecmwf/anemoi-inference/issues/262) ([#334](https://github.com/ecmwf/anemoi-inference/issues/334)) ([35c1cdb](https://github.com/ecmwf/anemoi-inference/commit/35c1cdbb694e9eb799b0e3ab4c1b37c69abe3ba9))


### Miscellaneous Chores

* Bump 0.8.0 ([ec25c99](https://github.com/ecmwf/anemoi-inference/commit/ec25c99a90cc1036393874f490b0602fe13bda15))

## [0.7.3](https://github.com/ecmwf/anemoi-inference/compare/0.7.2...0.7.3) (2025-09-22)


### Features

* **inspect:** JSON output ([#323](https://github.com/ecmwf/anemoi-inference/issues/323)) ([d475199](https://github.com/ecmwf/anemoi-inference/commit/d475199e6f51e405f30b72a2392d27881aec72ab))


### Bug Fixes

* Inference with single variable ([#328](https://github.com/ecmwf/anemoi-inference/issues/328)) ([6d72b0e](https://github.com/ecmwf/anemoi-inference/commit/6d72b0e6a6c36a72f7cc64efbde3daf239a9dc47))


### Documentation

* Update plot docs ([#327](https://github.com/ecmwf/anemoi-inference/issues/327)) ([a16fe42](https://github.com/ecmwf/anemoi-inference/commit/a16fe4218a15d38c7cfce9dd472eb96d97c7aa9d))

## [0.7.2](https://github.com/ecmwf/anemoi-inference/compare/0.7.1...0.7.2) (2025-08-21)


### Bug Fixes

* Device type in autocast ([#317](https://github.com/ecmwf/anemoi-inference/issues/317)) ([d289aff](https://github.com/ecmwf/anemoi-inference/commit/d289affd5d10491690de3b6a17fd294543edfae9))

## [0.7.1](https://github.com/ecmwf/anemoi-inference/compare/0.7.0...0.7.1) (2025-08-18)


### Features

* **inputs, outputs:** Add and use geography metadata ([#292](https://github.com/ecmwf/anemoi-inference/issues/292)) ([a31f6ad](https://github.com/ecmwf/anemoi-inference/commit/a31f6adc686b114945529e775aed826176e727a7))
* **output, plots:** Use earthkit plots ([#293](https://github.com/ecmwf/anemoi-inference/issues/293)) ([0eea172](https://github.com/ecmwf/anemoi-inference/commit/0eea172edbd50c1cc88c739f894ec88846624ee7))
* **runner:** Dynamically evalute default device from config ([#297](https://github.com/ecmwf/anemoi-inference/issues/297)) ([c08f3e2](https://github.com/ecmwf/anemoi-inference/commit/c08f3e2bbe90b002ed44098798091ec3c2a4c72a))


### Bug Fixes

* Bad copy on string ([#312](https://github.com/ecmwf/anemoi-inference/issues/312)) ([811c5cd](https://github.com/ecmwf/anemoi-inference/commit/811c5cd8657d505bf7accb0e68084177431ae268))
* **grib output:** Skip `timespan` in output keys ([#316](https://github.com/ecmwf/anemoi-inference/issues/316)) ([0551a00](https://github.com/ecmwf/anemoi-inference/commit/0551a00e3045d1279324732342584ca275588138))

## [0.7.0](https://github.com/ecmwf/anemoi-inference/compare/0.6.3...0.7.0) (2025-08-04)


### ⚠ BREAKING CHANGES

* Stop accumulating from start of forecast by default ([#265](https://github.com/ecmwf/anemoi-inference/issues/265))

### Features

* Add logging control to mars ([#268](https://github.com/ecmwf/anemoi-inference/issues/268)) ([e95f184](https://github.com/ecmwf/anemoi-inference/commit/e95f1845beea518064d205303d2be337d6bf5d7f))
* Add Zarr Output ([#275](https://github.com/ecmwf/anemoi-inference/issues/275)) ([6c04b44](https://github.com/ecmwf/anemoi-inference/commit/6c04b44325ae93578471ebb73a30cb153b5bec69))
* Allow for `Runner.run` to return torch ([#263](https://github.com/ecmwf/anemoi-inference/issues/263)) ([77330f7](https://github.com/ecmwf/anemoi-inference/commit/77330f70291474f8a6391389bc5c4e12d90a4f65))
* Extend GribOutput class to write to FileLike Objects ([#269](https://github.com/ecmwf/anemoi-inference/issues/269)) ([b9770e2](https://github.com/ecmwf/anemoi-inference/commit/b9770e25caa5d08b5ceb8b628dc88ebae14ec583))
* Inner-level processors ([#260](https://github.com/ecmwf/anemoi-inference/issues/260)) ([59664cb](https://github.com/ecmwf/anemoi-inference/commit/59664cbf07f3b87d968c46e8033ad92eeb077a89))
* Move anemoi-inference metadata command to anemoi-utils ([#257](https://github.com/ecmwf/anemoi-inference/issues/257)) ([d735be5](https://github.com/ecmwf/anemoi-inference/commit/d735be5d1b7fb0dade64ff20cd51aef9f792fd8a))
* Option to pass extra kwargs to `predict_step` ([#283](https://github.com/ecmwf/anemoi-inference/issues/283)) ([1d9eb02](https://github.com/ecmwf/anemoi-inference/commit/1d9eb02671809f0b5af433adf16e8dc8e451e75f))
* **outputs:** Extend tee to enable postprocessors ([#294](https://github.com/ecmwf/anemoi-inference/issues/294)) ([2684293](https://github.com/ecmwf/anemoi-inference/commit/26842938a158ca64741458c8cf4185f977c4156d))
* **post-processors:** Add `assign_mask` post-processor ([#287](https://github.com/ecmwf/anemoi-inference/issues/287)) ([0313909](https://github.com/ecmwf/anemoi-inference/commit/031390928b33347120750f343ed51fa3049a9c9a))
* **post-processors:** Extraction post-processors ([#285](https://github.com/ecmwf/anemoi-inference/issues/285)) ([7205af1](https://github.com/ecmwf/anemoi-inference/commit/7205af17e01d986c9ac3dc31db7d925cd5d3551c))
* Remove python 3.9 from pyproject.toml ([#290](https://github.com/ecmwf/anemoi-inference/issues/290)) ([0adbddd](https://github.com/ecmwf/anemoi-inference/commit/0adbddd96e5fddac0a43e3cb112dcc32b9ff8539))
* Stop accumulating from start of forecast by default ([#265](https://github.com/ecmwf/anemoi-inference/issues/265)) ([21826fb](https://github.com/ecmwf/anemoi-inference/commit/21826fb13eec4e0d9963ae105a89a7d819ef40f8))
* Temporal interpolation runner ([#227](https://github.com/ecmwf/anemoi-inference/issues/227)) ([74048d9](https://github.com/ecmwf/anemoi-inference/commit/74048d9c976fd658f173e8cfafe1f13ab36fdfee))
* **waves:** Add ability to update `typed_variables` from config ([#202](https://github.com/ecmwf/anemoi-inference/issues/202)) ([c02c45a](https://github.com/ecmwf/anemoi-inference/commit/c02c45aa1329fdc0c660ee2d7eccac2b15bc0514))


### Bug Fixes

* Add area to template lookup dictionary ([#284](https://github.com/ecmwf/anemoi-inference/issues/284)) ([0c5c812](https://github.com/ecmwf/anemoi-inference/commit/0c5c8124667f8f8f36318a517ad42aa4d93a9498))
* Allow input preprocessors to patch data request ([#286](https://github.com/ecmwf/anemoi-inference/issues/286)) ([833cb6f](https://github.com/ecmwf/anemoi-inference/commit/833cb6fd6537be3db4cdaea516e24426bb5611c3))
* Be less helpful ([#295](https://github.com/ecmwf/anemoi-inference/issues/295)) ([a134f78](https://github.com/ecmwf/anemoi-inference/commit/a134f78cbba11aa2d00803edb52ff5f4ddbbdb81))
* Checkpoint patching ([#203](https://github.com/ecmwf/anemoi-inference/issues/203)) ([77b90c0](https://github.com/ecmwf/anemoi-inference/commit/77b90c0f389a2e9fc80d9e65c0a2685a099a4ed6))
* **grib:** Ocean grib encoding ([#282](https://github.com/ecmwf/anemoi-inference/issues/282)) ([b6afaac](https://github.com/ecmwf/anemoi-inference/commit/b6afaac0c360e76f45c1614f74ad44e4655735d3))
* **plot output:** Cast numpy values to float32 ([#288](https://github.com/ecmwf/anemoi-inference/issues/288)) ([3cc6915](https://github.com/ecmwf/anemoi-inference/commit/3cc6915425d52b824ed9a5e365d305444353a27c)), closes [#276](https://github.com/ecmwf/anemoi-inference/issues/276)
* Provenance git dict reference issue ([#259](https://github.com/ecmwf/anemoi-inference/issues/259)) ([2d70411](https://github.com/ecmwf/anemoi-inference/commit/2d704119d4c1467f035e7f4cf0c437b9f2806af0))
* Tensor not detached in debug mode ([#279](https://github.com/ecmwf/anemoi-inference/issues/279)) ([d9efac5](https://github.com/ecmwf/anemoi-inference/commit/d9efac527ecc23604f57c309fa4f1968bdfa078a))
* Use data frequency in interpolator inference to be consistent with training ([#266](https://github.com/ecmwf/anemoi-inference/issues/266)) ([feac2a4](https://github.com/ecmwf/anemoi-inference/commit/feac2a48b0c2faec67b825f9e5c6858fad6eb82c))

## [0.6.3](https://github.com/ecmwf/anemoi-inference/compare/0.6.2...0.6.3) (2025-06-24)


### Features

* Improve external graph runner ([#247](https://github.com/ecmwf/anemoi-inference/issues/247)) ([74c8e20](https://github.com/ecmwf/anemoi-inference/commit/74c8e2072f8609f541f14ae93d36eafc7689a3a8))
* Resolve config with omegaconf ([#252](https://github.com/ecmwf/anemoi-inference/issues/252)) ([19422b2](https://github.com/ecmwf/anemoi-inference/commit/19422b2a0569587a37b4f7054afd21655f570cd4))


### Bug Fixes

* Apply mask to all sources in cutout input. ([#249](https://github.com/ecmwf/anemoi-inference/issues/249)) ([c2152ca](https://github.com/ecmwf/anemoi-inference/commit/c2152ca64a62af565adec89a76427cc053a09e67))
* Apply_mask output ([#254](https://github.com/ecmwf/anemoi-inference/issues/254)) ([cec4072](https://github.com/ecmwf/anemoi-inference/commit/cec407256e719357e04bf30405524725b1905c7b))
* Error combining 3 or plus inputs in cutout ([#256](https://github.com/ecmwf/anemoi-inference/issues/256)) ([eb7afd1](https://github.com/ecmwf/anemoi-inference/commit/eb7afd1b308136017ffc466ca6d8253a1ae4e6a8))

## [0.6.2](https://github.com/ecmwf/anemoi-inference/compare/0.6.1...0.6.2) (2025-06-18)


### Features

* Mars with Nested models ([#236](https://github.com/ecmwf/anemoi-inference/issues/236)) ([75a5e3b](https://github.com/ecmwf/anemoi-inference/commit/75a5e3b6354525b5f337b4b0181103d0311c77c6))
* **parallel:** Make `base_runner` the main argument ([d6863a0](https://github.com/ecmwf/anemoi-inference/commit/d6863a0dd4ca1d4277eab9718c9fd55d31811c74))


### Bug Fixes

* **metadata:** Check if variable exists before patching `constant_fields` ([0ad51bb](https://github.com/ecmwf/anemoi-inference/commit/0ad51bb7d69e48de6bc5a997b2edf6861c61a8e5))

## [0.6.1](https://github.com/ecmwf/anemoi-inference/compare/0.6.0...0.6.1) (2025-06-04)


### Features

* Add `assign_mask` output ([#221](https://github.com/ecmwf/anemoi-inference/issues/221)) ([053e750](https://github.com/ecmwf/anemoi-inference/commit/053e7500fa4263141a2aa810359bffc0388d229f))
* Dynamic parallel runner (run any runner in parallel) ([#242](https://github.com/ecmwf/anemoi-inference/issues/242)) ([2411873](https://github.com/ecmwf/anemoi-inference/commit/241187369380d1cab45b408b1247b86de5d7d293))
* **grib output:** Support string format specification for output filename ([#233](https://github.com/ecmwf/anemoi-inference/issues/233)) ([be00edf](https://github.com/ecmwf/anemoi-inference/commit/be00edf602154d210550319e1de1cccb623b924f))
* Inference with external graph. ([#216](https://github.com/ecmwf/anemoi-inference/issues/216)) ([6765316](https://github.com/ecmwf/anemoi-inference/commit/6765316f3f0935cbe31e8dde441af32c9b06242d))
* Set debug log level on verbosity &gt; 2 ([#239](https://github.com/ecmwf/anemoi-inference/issues/239)) ([532d070](https://github.com/ecmwf/anemoi-inference/commit/532d0709af90b5eb60a6aa5071178091099cca39))


### Bug Fixes

* **grib output:** Respect `write_initial_state` option ([#238](https://github.com/ecmwf/anemoi-inference/issues/238)) ([bab2dbe](https://github.com/ecmwf/anemoi-inference/commit/bab2dbe70f1d7a7739b0228f93dd4632e8f8d41d))
* **output:** Remove open call at each write ([#221](https://github.com/ecmwf/anemoi-inference/issues/221)) ([053e750](https://github.com/ecmwf/anemoi-inference/commit/053e7500fa4263141a2aa810359bffc0388d229f))

## [0.6.0](https://github.com/ecmwf/anemoi-inference/compare/0.5.4...0.6.0) (2025-05-21)


### ⚠ BREAKING CHANGES

* do not set 'eps' key in grib encoding ([#222](https://github.com/ecmwf/anemoi-inference/issues/222))

### Bug Fixes

* **config:** Regression when merging user config with defaults ([ebaf4dc](https://github.com/ecmwf/anemoi-inference/commit/ebaf4dc1423838ca3f09eb54ac026756f97c6cec))
* do not set 'eps' key in grib encoding ([#222](https://github.com/ecmwf/anemoi-inference/issues/222)) ([3b32025](https://github.com/ecmwf/anemoi-inference/commit/3b32025c93d3046cf6294939ac12424cefd506d8))
* **metadata:** Check for empty grid ([#230](https://github.com/ecmwf/anemoi-inference/issues/230)) ([fa9d5a8](https://github.com/ecmwf/anemoi-inference/commit/fa9d5a87c896228aabd16b48baaacd8bad6fff08))
* rename `write_initial_step` on ForwardOutput class ([#231](https://github.com/ecmwf/anemoi-inference/issues/231)) ([19e2e58](https://github.com/ecmwf/anemoi-inference/commit/19e2e580c3ea5e5c94ce2d1f90712daf13d844ec))

## [0.5.4](https://github.com/ecmwf/anemoi-inference/compare/0.5.3...0.5.4) (2025-05-08)


### Features

* Support vscode metadata editor ([#228](https://github.com/ecmwf/anemoi-inference/issues/228)) ([e3dc9bb](https://github.com/ecmwf/anemoi-inference/commit/e3dc9bb520bd3ebec6fa7c70ccdbdfc25a62e2a4))


### Bug Fixes

* boundary forcings inputs ([#226](https://github.com/ecmwf/anemoi-inference/issues/226)) ([02eaa6b](https://github.com/ecmwf/anemoi-inference/commit/02eaa6b4dd2227a049860aa16f89bcb0762a63a3))
* support for netcdf missing values ([#214](https://github.com/ecmwf/anemoi-inference/issues/214)) ([4e78971](https://github.com/ecmwf/anemoi-inference/commit/4e78971e8affcb345c2ec7cd880e2f4d0d5d673a))

## [0.5.3](https://github.com/ecmwf/anemoi-inference/compare/0.5.2...0.5.3) (2025-04-30)


### Features

* **input:** add FDB input class ([#190](https://github.com/ecmwf/anemoi-inference/issues/190)) ([ca6d37f](https://github.com/ecmwf/anemoi-inference/commit/ca6d37f9d15a608b2b63b8ec05544dd051d4d7d2))
* more flexible supporting array path for extract lam ([#219](https://github.com/ecmwf/anemoi-inference/issues/219)) ([edd176f](https://github.com/ecmwf/anemoi-inference/commit/edd176fd75d0700b3a3a5faf247fca23b03ced60))


### Bug Fixes

* Allow for downstream tests to provide checkpoint mocks ([#211](https://github.com/ecmwf/anemoi-inference/issues/211)) ([fbc3399](https://github.com/ecmwf/anemoi-inference/commit/fbc33992844cdda01d91396427ec5b8d220fe28f))
* better error messages ([#213](https://github.com/ecmwf/anemoi-inference/issues/213)) ([746ecfe](https://github.com/ecmwf/anemoi-inference/commit/746ecfe0cb7c8045cea5e7dcaefd68f7943f0c7d))
* extract-lam ([#217](https://github.com/ecmwf/anemoi-inference/issues/217)) ([db81c4c](https://github.com/ecmwf/anemoi-inference/commit/db81c4c0f92a3d3428d4b68f9dce6c4bd5861aaf))
* Inference with crps requires additional arguments in predict_step ([#212](https://github.com/ecmwf/anemoi-inference/issues/212)) ([7917d53](https://github.com/ecmwf/anemoi-inference/commit/7917d5368ba8518bab0f8848c4f4981250af9ab2))

## [0.5.2](https://github.com/ecmwf/anemoi-inference/compare/0.5.1...0.5.2) (2025-04-25)


### Features

* Add version validation if model fails to load ([#194](https://github.com/ecmwf/anemoi-inference/issues/194)) ([bfd890f](https://github.com/ecmwf/anemoi-inference/commit/bfd890f3f656d8e91cacbcb2cd4f5e7c93853879))
* Allow empty config path to run from overrides ([#206](https://github.com/ecmwf/anemoi-inference/issues/206)) ([a5177d3](https://github.com/ecmwf/anemoi-inference/commit/a5177d3fce8abb6d93ad0c9e1b2b4066c8b3fc06))
* Allow hydra-like override of config list elements ([#201](https://github.com/ecmwf/anemoi-inference/issues/201)) ([ff0c607](https://github.com/ecmwf/anemoi-inference/commit/ff0c6077ae49ea4e873bba9575565e1b132cb912))


### Bug Fixes

* Hindcast encoding ([217d81e](https://github.com/ecmwf/anemoi-inference/commit/217d81e966ecba830ded4d9c6f6634e965b824ed))
* Improve Testing Decorators ([#209](https://github.com/ecmwf/anemoi-inference/issues/209)) ([03a7f65](https://github.com/ecmwf/anemoi-inference/commit/03a7f65dc0f983d9194c1471ec10c1e3bb20adc2))


### Documentation

* Fix cutout example ([ff9715c](https://github.com/ecmwf/anemoi-inference/commit/ff9715cec988c011fe58d2c60bd630bf4d746822))

## [0.5.1](https://github.com/ecmwf/anemoi-inference/compare/0.5.0...0.5.1) (2025-04-09)


### Features

* plugin support ([#187](https://github.com/ecmwf/anemoi-inference/issues/187)) ([531e2ad](https://github.com/ecmwf/anemoi-inference/commit/531e2ad1c11b946f8e37448fea9449eb5f798cbd))


### Bug Fixes

* Disable coupled test to fix runners ([8190dc0](https://github.com/ecmwf/anemoi-inference/commit/8190dc0d41d4bedc89f0ebfce82f0237bf96f720))
* naming of pre/post processed fields ([#198](https://github.com/ecmwf/anemoi-inference/issues/198)) ([a082af4](https://github.com/ecmwf/anemoi-inference/commit/a082af43ee214ad956315ef357f5d8d68842a662))
* **netcdf:** Fix context time attributes ([#204](https://github.com/ecmwf/anemoi-inference/issues/204)) ([d6fd430](https://github.com/ecmwf/anemoi-inference/commit/d6fd4304779f074fe2cc3f00d1b777ac7c6f02d8))
* **retrieve:** Patch scda regardless of start date ([b67562a](https://github.com/ecmwf/anemoi-inference/commit/b67562a9325eca223e35818c8b15d6edd87ca465))
* Write correct values at step 0 ([#186](https://github.com/ecmwf/anemoi-inference/issues/186)) ([7923860](https://github.com/ecmwf/anemoi-inference/commit/7923860abd237b463d035a5522975547b54f619d))


### Documentation

* align docs with template ([#195](https://github.com/ecmwf/anemoi-inference/issues/195)) ([f444c52](https://github.com/ecmwf/anemoi-inference/commit/f444c5282f9bdb36bceb9be3316eb49356d8c24e))

## [0.5.0](https://github.com/ecmwf/anemoi-inference/compare/0.4.11...0.5.0) (2025-03-24)


### ⚠ BREAKING CHANGES

* Implement coupling of two or more models ([#76](https://github.com/ecmwf/anemoi-inference/issues/76))

### Features

* Implement coupling of two or more models ([#76](https://github.com/ecmwf/anemoi-inference/issues/76)) ([94e6a7c](https://github.com/ecmwf/anemoi-inference/commit/94e6a7cbc796294d76a05efa1d9281ede0ba0501))
* support for cutout input ([#169](https://github.com/ecmwf/anemoi-inference/issues/169)) ([7f38095](https://github.com/ecmwf/anemoi-inference/commit/7f3809501e8ae8b603fa9dd94d5d224898b7f920))


### Bug Fixes

* Add check for date is None with earthkit-data GRIB input ([#184](https://github.com/ecmwf/anemoi-inference/issues/184)) ([6bfe48f](https://github.com/ecmwf/anemoi-inference/commit/6bfe48fa890311f64edf521be66ac0818b7838a5))
* **grib:** Remove duplicate grib key logic ([#177](https://github.com/ecmwf/anemoi-inference/issues/177)) ([3156e0f](https://github.com/ecmwf/anemoi-inference/commit/3156e0fc9ac38bd2181d12c70f0c6578e632ff4c))
* ParallelRunner without GPU ([#174](https://github.com/ecmwf/anemoi-inference/issues/174)) ([9313155](https://github.com/ecmwf/anemoi-inference/commit/9313155e7bc19b0fce51f6330c98761343ccfb54))
* param id handling at archive JSON output ([#172](https://github.com/ecmwf/anemoi-inference/issues/172)) ([ca3c500](https://github.com/ecmwf/anemoi-inference/commit/ca3c500df8d75c0706e525d5f98173d82af344fc))
* pyproject dependency on ai-models ([#192](https://github.com/ecmwf/anemoi-inference/issues/192)) ([f59d926](https://github.com/ecmwf/anemoi-inference/commit/f59d926f7e6fbe932295178296f5bbefb94bbe61))
* Restore default accumulation behaviour ([#131](https://github.com/ecmwf/anemoi-inference/issues/131)) ([c645fb2](https://github.com/ecmwf/anemoi-inference/commit/c645fb219ed40ea60389affafe0f4f6c3b799ee9))
* unused parameter ([#175](https://github.com/ecmwf/anemoi-inference/issues/175)) ([3d7c507](https://github.com/ecmwf/anemoi-inference/commit/3d7c507b2c0927be21e08819776b4e9b456e39ef))
* use processes in coupling tests ([#193](https://github.com/ecmwf/anemoi-inference/issues/193)) ([30b65df](https://github.com/ecmwf/anemoi-inference/commit/30b65df112c072a887fba02daf0994bcf5b5bc25))


### Documentation

* Docathon ([#183](https://github.com/ecmwf/anemoi-inference/issues/183)) ([cbecfc9](https://github.com/ecmwf/anemoi-inference/commit/cbecfc9198bf462b65402b266d5b3c6c469eb755))

## [0.4.11](https://github.com/ecmwf/anemoi-inference/compare/0.4.10...0.4.11) (2025-03-07)


### Features

* Add metadata --get functionality ([#154](https://github.com/ecmwf/anemoi-inference/issues/154)) ([6821905](https://github.com/ecmwf/anemoi-inference/commit/68219051664a1be955b7ae800e1052eb69feb79c))
* add time and memory profiler to runner ([#143](https://github.com/ecmwf/anemoi-inference/issues/143)) ([a0c4bb4](https://github.com/ecmwf/anemoi-inference/commit/a0c4bb4e1629df3e475772839fe71be94e6b5b9f))
* adding post-processors ([#116](https://github.com/ecmwf/anemoi-inference/issues/116)) ([9e240fa](https://github.com/ecmwf/anemoi-inference/commit/9e240fa536b43c2d405c934965bd6bd2463fd8f1))
* **runner:** Forecast loop step generator ([#168](https://github.com/ecmwf/anemoi-inference/issues/168)) ([cc7fed5](https://github.com/ecmwf/anemoi-inference/commit/cc7fed54aa5f1923da7ef08649b102e2e690a3bf))


### Bug Fixes

* fix pyproject.toml ([#163](https://github.com/ecmwf/anemoi-inference/issues/163)) ([104016b](https://github.com/ecmwf/anemoi-inference/commit/104016b93294fb0f767add1b218929734d740383))
* Post processors ([#164](https://github.com/ecmwf/anemoi-inference/issues/164)) ([c5bd6a9](https://github.com/ecmwf/anemoi-inference/commit/c5bd6a9559c1306bfbbf7aee10a1e681211b1f73))
* Remove `hdate` from variable keys ([#165](https://github.com/ecmwf/anemoi-inference/issues/165)) ([c024ddf](https://github.com/ecmwf/anemoi-inference/commit/c024ddf0dcc5b18acf6e9949b2444b559b00d423))
* **retrieve:** Missing arguments ([8d7b174](https://github.com/ecmwf/anemoi-inference/commit/8d7b174bb45259ed2dda48b11a748323f6ca8afe))
* **retrieve:** Set target from config before extras ([8b22ea7](https://github.com/ecmwf/anemoi-inference/commit/8b22ea73755c05a61d48aa2c7506565df4864f45))
* Rework Truth Output ([#159](https://github.com/ecmwf/anemoi-inference/issues/159)) ([7601c2e](https://github.com/ecmwf/anemoi-inference/commit/7601c2e1d39a42cf5b9d8dee9b7a1a0345fe478a))
* **run:** Add processors to `_run` wrapper ([e4261e7](https://github.com/ecmwf/anemoi-inference/commit/e4261e7346cd95d63036fdd827f094701187c990))
* Update Profiler ([#160](https://github.com/ecmwf/anemoi-inference/issues/160)) ([6cfa021](https://github.com/ecmwf/anemoi-inference/commit/6cfa021ec8cdfc9b18a5bc51a7937759e4c73e28))


### Documentation

* Add validation info ([#151](https://github.com/ecmwf/anemoi-inference/issues/151)) ([f132803](https://github.com/ecmwf/anemoi-inference/commit/f132803fd368ee1148b6ba207570b796fe79e285))
* use new logo ([#142](https://github.com/ecmwf/anemoi-inference/issues/142)) ([9a3a2fb](https://github.com/ecmwf/anemoi-inference/commit/9a3a2fba058422c075d86f9f71cc91a1a68617b6))

## [0.4.10](https://github.com/ecmwf/anemoi-inference/compare/0.4.9...0.4.10) (2025-02-25)


### Features

* Add truth output ([#144](https://github.com/ecmwf/anemoi-inference/issues/144)) ([cfefc21](https://github.com/ecmwf/anemoi-inference/commit/cfefc21743802af3ca19a62cbbeb9e501f49cd5a))
* **output:** allow selecting variables for output ([#118](https://github.com/ecmwf/anemoi-inference/issues/118)) ([3c833e1](https://github.com/ecmwf/anemoi-inference/commit/3c833e19f23eac584c59845070d49778fdf65b9a))
* parallel inference without slurm ([#121](https://github.com/ecmwf/anemoi-inference/issues/121)) ([90d7911](https://github.com/ecmwf/anemoi-inference/commit/90d79111a71963c560e026b67e9625ef195d2fbc))
* **retrieve:** Create runner from config ([#146](https://github.com/ecmwf/anemoi-inference/issues/146)) ([e7283b9](https://github.com/ecmwf/anemoi-inference/commit/e7283b9cf7d4622cabd69a297b4543525cfd479c))


### Bug Fixes

* issue [#127](https://github.com/ecmwf/anemoi-inference/issues/127), command "requests" broken ([#141](https://github.com/ecmwf/anemoi-inference/issues/141)) ([abfb633](https://github.com/ecmwf/anemoi-inference/commit/abfb63377f13cf4afc5bb6dfc8292a0d81afc444))
* prepml staging ([#150](https://github.com/ecmwf/anemoi-inference/issues/150)) ([384c5ee](https://github.com/ecmwf/anemoi-inference/commit/384c5ee59d19f631d8bc621256e86359b8f92aeb))
* Update output printer to avoid range(a, b, 0) ([#138](https://github.com/ecmwf/anemoi-inference/issues/138)) ([7cb2f0d](https://github.com/ecmwf/anemoi-inference/commit/7cb2f0d8e983350448a1c94e11625c740623ae5b))

## 0.4.9 (2025-02-13)

<!-- Release notes generated using configuration in .github/release.yml at main -->



**Full Changelog**: https://github.com/ecmwf/anemoi-inference/compare/0.4.8...0.4.9

## 0.4.8 (2025-02-11)

<!-- Release notes generated using configuration in .github/release.yml at main -->

## What's Changed
### Exciting New Features 🎉
* feat(config): Add `accumulate_from_start_of_forecast` post-processor by @gmertes in https://github.com/ecmwf/anemoi-inference/pull/133
### Other Changes 🔗
* refactor: Rename `accumulations` -> `accumulate_from_start_of_forecast` by @gmertes in https://github.com/ecmwf/anemoi-inference/pull/135
* chore: synced file(s) with ecmwf-actions/reusable-workflows by @DeployDuck in https://github.com/ecmwf/anemoi-inference/pull/136


**Full Changelog**: https://github.com/ecmwf/anemoi-inference/compare/0.4.7...0.4.8

## 0.4.7 (2025-02-10)

<!-- Release notes generated using configuration in .github/release.yml at main -->

## What's Changed
### Exciting New Features 🎉
* feat(retrieve): Add `--use-scda` flag by @gmertes in https://github.com/ecmwf/anemoi-inference/pull/132
### Other Changes 🔗
* chore: synced file(s) with ecmwf-actions/reusable-workflows by @DeployDuck in https://github.com/ecmwf/anemoi-inference/pull/126
* chore: synced file(s) with ecmwf-actions/reusable-workflows by @DeployDuck in https://github.com/ecmwf/anemoi-inference/pull/130


**Full Changelog**: https://github.com/ecmwf/anemoi-inference/compare/0.4.6...0.4.7

## 0.4.6 (2025-02-04)

<!-- Release notes generated using configuration in .github/release.yml at main -->

## What's Changed
### Other Changes 🔗
* chore: synced file(s) with ecmwf-actions/reusable-workflows by @DeployDuck in https://github.com/ecmwf/anemoi-inference/pull/113

## New Contributors
* @DeployDuck made their first contribution in https://github.com/ecmwf/anemoi-inference/pull/113

**Full Changelog**: https://github.com/ecmwf/anemoi-inference/compare/0.4.5...0.4.6

## [0.2.0](https://github.com/ecmwf/anemoi-inference/compare/0.1.9...0.2.0) - Use earthkit-data

### Added
- ci: changelog release updater
- earthkit-data replaces climetlab
- `validate_environment` on Checkpoint [#13](https://github.com/ecmwf/anemoi-inference/pull/13)
- Validate the environment against a checkpoint with `anemoi-inference inspect --validate path.ckpt`
- ci-hpc-config
- Add Condition to store data [#15](https://github.com/ecmwf/anemoi-inference/pull/15)

### Changed
- Fix: diagnostics bug when fields are non-accumulated, remove diagnostics from mars request [#18](https://github.com/ecmwf/anemoi-inference/pull/18)
- ci: updated workflows on PR and releases to use reusable actions
- removed a variable 'prognostic\_fields' to save GPU memory

### Removed
- climetlab


## [0.1.10] Fix missing constants

### Added
- (GH) Added downstream-ci, reathedocs update check and label public pr workflows

### Changed
- Fix missing constant_fields property to query constants in the checkpoint

## [0.1.9] Patch, Move output finalise to ai-models

### Removed
- output finalise in the plugin

## [0.1.8] Patch, Support for output finalise in the plugin

### Added
- Support for output finalise in the plugin

## [0.1.7] Patch, graph utility

### Added
- graph utility

### Changed
- updated dependencies

## [0.1.6] Patch, update dependencies

### Changed
- updated dependencies

## [0.1.5] Patch, inspect cli tool

### Added
- tests
- inspect cli tool

## [0.1.4] Patch, autocast option

### Added
- add autocast option

## [0.1.3] Patch, support ai-models

### Added
- ai-models and AIModelPlugin

## [0.1.2] Patch

### Added
- dependency group all

## [0.1.0] Initial Release

### Added
Initial Implementation of anemoi-inference

## Git Diffs:
[Unreleased]: https://github.com/ecmwf/anemoi-inference/compare/0.1.10...HEAD
[0.1.10]: https://github.com/ecmwf/anemoi-inference/compare/0.1.9...0.1.10
[0.1.9]: https://github.com/ecmwf/anemoi-inference/compare/0.1.8...0.1.9
[0.1.8]: https://github.com/ecmwf/anemoi-inference/compare/0.1.7...0.1.8
[0.1.7]: https://github.com/ecmwf/anemoi-inference/compare/0.1.6...0.1.7
[0.1.6]: https://github.com/ecmwf/anemoi-inference/compare/0.1.5...0.1.6
[0.1.5]: https://github.com/ecmwf/anemoi-inference/compare/0.1.4...0.1.5
[0.1.4]: https://github.com/ecmwf/anemoi-inference/compare/0.1.3...0.1.4
[0.1.3]: https://github.com/ecmwf/anemoi-inference/compare/0.1.2...0.1.3
[0.1.2]: https://github.com/ecmwf/anemoi-inference/compare/0.1.1...0.1.2
[0.1.1]: https://github.com/ecmwf/anemoi-inference/compare/0.1.0...0.1.1
[0.1.0]: https://github.com/ecmwf/anemoi-inference/releases/tag/0.1.0
