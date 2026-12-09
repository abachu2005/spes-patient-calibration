# SPES patient calibration

Research code accompanying *Sparse patient calibration for predicting intracranial responses to single-pulse electrical stimulation*.

The study evaluates whether sparse measurements improve magnitude predictions and discrimination between stimulation sites. The discovery data are from [Zenodo 16939708, version 4](https://doi.org/10.5281/zenodo.16939708). The cortical benchmark uses [OpenNeuro ds004696, version 1.0.1](https://doi.org/10.18112/openneuro.ds004696.v1.0.1).

## Contents

- `reproduction/` contains the archived preprocessing, model fitting, and sensitivity analysis scripts, with synthetic regression tests.
- `performance/scripts/` contains the saved-prediction scoring implementation and tests.
- `performance/results/` contains the aggregate analysis denominators and scoring-output schema.

## Run the scoring tests

Use Python 3.11 and NumPy. From the repository root:

```sh
cd performance/scripts
python -m unittest -v test_rescore
```

To rescore an existing research archive, run `python performance/scripts/rescore.py --root /path/to/research --output /path/to/new/results`. The root must contain the archived prediction arrays, cached targets, and corresponding validation metadata expected by the scorer. The code distribution contains the implementation and aggregate denominators. The public dataset releases provide the recordings.

The analysis environment used NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, h5py 3.16.0, pymef 1.4.8, joblib 1.6.0, and threadpoolctl 3.8.0. Some acquisition scripts use the original study directory conventions and should be reviewed before execution. The plateau script imports the timing snapshot under its historical name, which can be reproduced on Linux with `ln -s ds004696_timing_sensitivity_20261203 reproduction/ds004696_timing_sensitivity` when running that analysis.

Full reconstruction of the discovery waveforms and cortical event-to-recording timing requires upstream metadata beyond these scripts and published dataset links.
