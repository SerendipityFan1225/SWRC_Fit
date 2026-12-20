# SWRC Fit V0.3.0 — Robust losses and WLS

## Implemented combinations

- Multi-start TRF + Linear (legacy default)
- Multi-start TRF + Soft-L1
- Multi-start TRF + Huber
- Multi-start TRF + Cauchy
- DE–TRF + Linear / Soft-L1 / Huber / Cauchy
- WLS + Linear
- WLS + Soft-L1 (with Multi-start TRF or DE–TRF)

The loss and weighting settings are independent of the optimizer and model.

## Objective definition

For the residual vector passed to the optimizer, SciPy's `least_squares` cost
convention is used:

`cost = 0.5 * f_scale**2 * sum(rho((r / f_scale)**2))`

For WLS, raw residuals are transformed as:

`r_w = sqrt(w_i) * (theta_pred_i - theta_obs_i)`

Input weights must be finite and strictly positive. They are normalized by
their arithmetic mean, preserving relative weights and preventing arbitrary
global scaling.

## Robust scale

For robust losses, `f_scale` can be supplied manually or estimated once before
optimization using the normal-consistent MAD of the initial weighted residuals.
The resolved value is fixed for all starts and for both DE and TRF stages.

## Reporting and information criteria

SSE, RMSE, MAE, MBE and R² are always computed from raw, unweighted residuals.
The optimization `objective_cost` is reported separately. For robust or WLS
fits, conventional Gaussian-residual AIC/AICc/BIC fields are set unavailable
and the GUI selects RMSE as the default ranking metric. This avoids treating a
robust objective or arbitrary relative weights as a Gaussian likelihood.

## WLS data input

CSV/XLSX import has an optional weight-column selector. If WLS is selected,
a weight column must have been imported. The weight column must not be the
suction or water-content column. Each selected weight must be positive.

## Project compatibility

Project schema V3 stores optional observation weights and fit settings. Schema
V1 and V2 projects are migrated to `loss=linear`, `weighting=none`, and no
weights. Existing model definitions and parameter-space constraints are not
changed by this release.

## Tests

The V0.3.0 test suite covers the robust loss formulas against SciPy's
`least_squares` cost, robust TRF, robust DE–TRF objective consistency, WLS
validation and normalization, WLS + Soft-L1, weighted-data import, project
round-trip, and schema V2 migration.
