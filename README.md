# Numerical experiment for the uniform stopping-time characterization

This repository contains only the numerical code for the formal characterization experiment. It intentionally excludes the paper's LaTeX source, figures, and generated numerical output.

## Model

The benchmark process is an Ornstein--Uhlenbeck diffusion

```text
dX_t = kappa (theta - X_t) dt + sigma dW_t,
```

with the linear stopping reward `g(x)=x`. For each Lagrange multiplier `lambda`, the script solves the penalized optimal stopping problem by a monotone semi-Lagrangian scheme using the exact OU one-step transition, Gauss--Hermite quadrature, and linear interpolation. It then computes the dual envelope over `lambda`, the outer horizon candidate, and the compatibility diagnostics discussed in the paper.

The code should be viewed as a numerical exploration of the formal dual characterization, not as a proof that the pointwise dual candidates solve the original uniform stopping-time problem.

## Install

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python src/uniform_stopping_experiment.py
```

Generated files are written under `outputs/` and are ignored by Git. The repository itself therefore contains no generated graphs or numerical output.

## Main numerical parameters

The default benchmark uses

```text
T = 1.0
kappa = 2.0
theta = 0.0
sigma = 0.7
x0 = 0.2
state grid = [-3, 3]
Nx = 601
Nt = 400
Gauss--Hermite nodes = 11
```

These values are defined near the top of `src/uniform_stopping_experiment.py` and can be changed directly.

## Output

A full run produces:

- dual-objective and outer-envelope figures;
- the pointwise horizon and compatibility diagnostic;
- a stopping-boundary diagnostic;
- numerical summary and grid-refinement CSV files;
- metadata and compressed arrays for reproducibility.

All such outputs remain outside version control through `.gitignore`.
