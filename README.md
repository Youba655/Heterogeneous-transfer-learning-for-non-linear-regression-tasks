# Heterogeneous Transfer Learning for Non-Linear Regression Tasks with Application

This repository is the public code release for the Bayesian Heterogeneous Transfer Learning
(HBTL) study on hydrodenitrogenation (HDN). The task is to predict the outlet nitrogen content
of an HDN reactor and to transfer the kinetic knowledge from a source domain (fossil vacuum gas
oil feeds) to a target domain of co-processed feeds (blended with tire pyrolysis oil), which
carries one additional feature and one additional kinetic parameter.

Paper (preprint): https://hal.science/hal-05349994v3

The construction of the kinetic parameters is documented in
[`Public_Data_HDN.pdf`](Public_Data_HDN.pdf), a methodology note that grounds every parameter
and its sampling interval in the open literature, so that reproducible HDN data sets can be
generated without access to proprietary data. A more detailed version, with extensions where
needed, will be posted on HAL later.

This is a preview and example release. The data sets provided here are fully simulated from a
literature-anchored kinetic model, so there is no proprietary data and no proprietary solver.
The ODE solver is an open, compiled LSODE module (Fortran, ODEPACK), built locally from the
sources in `hdn_solver_build/`.

The notebooks here are the code used to reproduce the results reported in the paper and its
companion study. They currently run representative configurations. Running the complete set of
combinations (all dataset replicates, training sizes and cross-validation folds, together with
the main study and the additional scenarios) is being carried out progressively, and the
repository will be updated as those runs are completed.

## The problem and the method

I predict the outlet nitrogen content `N_simul` of an HDN reactor from operating conditions
(temperature, hydrogen partial pressure, liquid hourly space velocity) and feed properties. The
physics is a stiff kinetic ODE, integrated with LSODE and driven by a set of kinetic parameters.
There are eleven shared parameters in the fixed order `k0, Ea, m, n, alpha, b, A0, C0, u, l, v`,
and the target domain adds one feature and one kinetic parameter `p`, which is what makes the
transfer heterogeneous.

The model includes a thermodynamic return factor that must stay within a physically admissible
band. Parameter proposals that leave this band are rejected, which is a hard physical constraint,
so the calibration respects the chemistry rather than fitting blindly.

HBTL calibrates the source by Markov chain Monte Carlo (Metropolis-within-Gibbs) and then models
the target using the source posterior as an informative prior, either as a Gaussian mixture
(a GMM g-prior) or as a single Gaussian. It is compared against baselines (Metropolis-within-Gibbs
with and without an informed initialisation, and L-BFGS-B), and against a pure data-driven transfer
family. The hybrid ODE and PINN families are developed and run in the companion repository.

The study reports a main study together with three ablation scenarios, in which a subset of the
transferred parameters is frozen or the prior and bounds are changed. Each scenario has its own
simulated data sets.

## What is inside

Notebooks:

- `Kinetic_parameters_literature.ipynb` builds the literature-anchored kinetic parameters (their
  values, bounds and the physical return-factor band) and writes `kinetic_parameters_literature.pkl`.
- `Data_sets_simulation.ipynb` simulates the source and target data sets for the main study and
  the three ablation scenarios, together with the overlap matrices.
- `HBTL.ipynb` performs the source calibration and the target modelling with HBTL (GMM and
  single-Gaussian priors) and the competing baselines (Metropolis-within-Gibbs, its informed
  variant, and L-BFGS-B).
- `Data_driven_HTL.ipynb` holds the pure data-driven transfer baselines. The hybrid ODE and PINN
  method families live in the companion repository.
- `Create_Solver_compile.ipynb` is a step-by-step build of the open LSODE (Fortran, ODEPACK)
  solver into `hdn_solver_build/`, that is, how the compiled module shipped here was produced.

Data and supporting files:

- `Public_Data_HDN.pdf`, the methodology note: the source and target kinetic ODEs and the
  literature grounding of every parameter and its sampling interval (Table 1), with references.
- `kinetic_parameters_literature.pkl`, the shared kinetic parameters with their literature-anchored
  values, bounds and return-factor band.
- `hdn_solver_build/`, the open LSODE solver: the Fortran sources (`hdn_rhs.f`, `opkd*.f`) and the
  compiled module (`hdn_solver.*.pyd`), reached from Python through `python_files/utils.py`.
- `Simulated_datasets/`, the simulated source and target data sets, keeping only the columns the
  model uses.
- `python_files/`, the supporting modules (`utils.py`, `MCMC_LBFGSB_functions.py`,
  `Simulation_functions.py`, `Plot_functions.py`, `Data_driven_NN_HTL.py`, `ks_optimized.py`).

## Getting started

Run the notebooks with the repository root as the working directory.

There is no `requirements` file, as this is a research environment. The main packages are
`numpy pandas scipy scikit-learn torch optuna kennard_stone pathos dill matplotlib seaborn`.

The compiled solver `hdn_solver_build/hdn_solver.cp312-win_amd64.pyd` targets Windows and
CPython 3.12. On another platform or Python version, rebuild it from the Fortran sources in
`hdn_solver_build/` (ODEPACK together with `hdn_rhs.f`).

Recommended order:

1. `Kinetic_parameters_literature.ipynb` produces `kinetic_parameters_literature.pkl`.
2. `Data_sets_simulation.ipynb` generates the simulated source and target data sets.
3. `HBTL.ipynb` runs the source calibration, then the target modelling and the baselines.
4. `Data_driven_HTL.ipynb` runs the pure data-driven transfer baselines.

## Relation to the companion repository

The compiled LSODE solver and the literature-anchored kinetic parameters released here are reused
by the companion repository "Combining Physics-Informed Machine Learning and Heterogeneous
Transfer Learning" (Chemical Engineering Journal paper,
DOI [`10.1016/j.cej.2026.183501`](https://doi.org/10.1016/j.cej.2026.183501)). That repository
downloads the solver, the parameters and the source calibration from here, so this repository is
the single source of truth for both. The hybrid ODE and PINN method families compared in the study
are developed and run in that companion repository, not here.

## Contact

For any question about the method, contact Youba Abed (abedyouba17@gmail.com).
