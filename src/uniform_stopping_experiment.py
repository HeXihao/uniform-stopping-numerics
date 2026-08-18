from pathlib import Path
import json

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import roots_hermite
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / 'outputs' / 'figures'
RESULTS_DIR = ROOT / 'outputs' / 'data'
FIG_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Benchmark parameters
T = 1.0
kappa = 2.0
theta = 0.0
sigma = 0.7
x0 = 0.2
xmin, xmax = -3.0, 3.0
Nx, Nt, Mgh = 601, 400, 11

dt = T / Nt
times = np.linspace(0.0, T, Nt + 1)
xgrid = np.linspace(xmin, xmax, Nx)

# Fine grid where the relevant dual minimizers lie; coarser farther out.
lambdas = np.unique(np.concatenate([
    np.arange(0.0, 0.401, 0.001),
    np.arange(0.405, 1.001, 0.005),
    np.arange(1.01, 4.001, 0.01),
]))


def build_transition_matrix(x, dt_local, n_gh=Mgh):
    """Monotone Gauss-Hermite/linear-interpolation OU transition matrix."""
    nx = len(x)
    h = x[1] - x[0]
    nodes, weights = roots_hermite(n_gh)
    weights = weights / np.sqrt(np.pi)
    a = np.exp(-kappa * dt_local)
    step_sd = sigma * np.sqrt((1.0 - a * a) / (2.0 * kappa))
    means = theta + (x - theta) * a

    rows, cols, data = [], [], []
    base = np.arange(nx)
    for z, w in zip(nodes, weights):
        y = means + np.sqrt(2.0) * step_sd * z
        y = np.clip(y, x[0], x[-1])
        pos = (y - x[0]) / h
        j = np.minimum(np.floor(pos).astype(int), nx - 2)
        frac = pos - j

        rows.extend(base)
        cols.extend(j)
        data.extend(w * (1.0 - frac))

        rows.extend(base)
        cols.extend(j + 1)
        data.extend(w * frac)

    return csr_matrix((data, (rows, cols)), shape=(nx, nx))


P = build_transition_matrix(xgrid, dt)
h = xgrid[1] - xgrid[0]
pos0 = (x0 - xmin) / h
i0 = int(np.floor(pos0))
f0 = pos0 - i0


def interp_x0(values):
    return (1.0 - f0) * values[i0] + f0 * values[i0 + 1]


# Solve all penalized obstacle problems simultaneously.
U = xgrid[:, None] + lambdas[None, :]
Ux = np.empty((Nt + 1, len(lambdas)))
Ux[Nt] = interp_x0(U)
for n in range(Nt - 1, -1, -1):
    continuation = P @ U
    U = np.maximum(xgrid[:, None], continuation)
    Ux[n] = interp_x0(U)


def dual_envelope(beta):
    objective = Ux - beta * lambdas[None, :]
    envelope = objective.min(axis=1)
    minimizers = objective.argmin(axis=1)
    return envelope, minimizers


def outer_candidate(beta):
    envelope, minimizers = dual_envelope(beta)
    nstar = int(np.argmax(envelope))
    ell = int(minimizers[nstar])
    return {
        'beta': float(beta),
        'envelope': envelope,
        'nstar': nstar,
        't_hat': float(times[nstar]),
        'q_hat': float(T - times[nstar]),
        'lambda_hat': float(lambdas[ell]),
        'value_hat': float(envelope[nstar]),
    }


def solve_single_policy(lam):
    """Minimal discrete stopping rule and its terminal-survival probability."""
    value = xgrid + lam
    stop = np.zeros((Nt, Nx), dtype=bool)
    boundary = np.full(Nt + 1, np.nan)

    for n in range(Nt - 1, -1, -1):
        continuation = P @ value
        stop[n] = xgrid >= continuation - 1e-12
        idx = np.flatnonzero(stop[n])
        if idx.size:
            boundary[n] = xgrid[idx[0]]
        value = np.maximum(xgrid, continuation)

    terminal_prob = np.ones(Nx)
    p_at_x0 = np.empty(Nt + 1)
    p_at_x0[Nt] = interp_x0(terminal_prob)
    for n in range(Nt - 1, -1, -1):
        continuation_prob = P @ terminal_prob
        terminal_prob = np.where(stop[n], 0.0, continuation_prob)
        p_at_x0[n] = interp_x0(terminal_prob)

    # Forward stopping-time law from x0.
    mass = np.zeros(Nx)
    mass[i0] = 1.0 - f0
    mass[i0 + 1] = f0
    stop_law = np.zeros(Nt + 1)
    for n in range(Nt):
        stop_law[n] = mass[stop[n]].sum()
        continuing_mass = mass.copy()
        continuing_mass[stop[n]] = 0.0
        mass = np.asarray(continuing_mass @ P).ravel()
    stop_law[Nt] = mass.sum()

    return {
        'stop': stop,
        'boundary': boundary,
        'p_terminal_by_start': p_at_x0,
        'stop_law': stop_law,
    }


# Representative levels.
betas = [0.20, 0.40, 0.55, 0.60, 0.80]
summary = []
for beta in betas:
    row = outer_candidate(beta)
    if row['q_hat'] > 1.0 - 1e-12:
        policy = solve_single_policy(row['lambda_hat'])
        terminal_mass = float(policy['p_terminal_by_start'][0])
    elif row['q_hat'] < 1e-12:
        terminal_mass = 1.0
    else:
        terminal_mass = float('nan')
    row['selected_policy_terminal_mass'] = terminal_mass
    summary.append(row)

# Locate the endpoint crossover, which the full grid confirms is the only switch.
beta_grid = np.linspace(0.0, 1.0, 20001)
full_horizon_values = np.array([
    np.min(Ux[0] - beta * lambdas) for beta in beta_grid
])
switch_idx = np.flatnonzero(np.diff(np.sign(full_horizon_values - x0)))
if switch_idx.size:
    i = int(switch_idx[0])
    b1, b2 = beta_grid[i], beta_grid[i + 1]
    y1 = full_horizon_values[i] - x0
    y2 = full_horizon_values[i + 1] - x0
    beta_c = float(b1 - y1 * (b2 - b1) / (y2 - y1))
else:
    beta_c = float('nan')
u_c = 1.0 - beta_c

# Check whether an interior time ever maximizes on the numerical grid.
interior_outer_maximizer = False
pointwise_envelope = np.empty_like(beta_grid)
pointwise_q = np.empty_like(beta_grid)
for j, beta in enumerate(beta_grid):
    env, _ = dual_envelope(beta)
    nstar = int(np.argmax(env))
    if nstar not in (0, Nt):
        interior_outer_maximizer = True
    pointwise_envelope[j] = env[nstar]
    pointwise_q[j] = T - times[nstar]

pointwise_upper_bound = float(np.trapezoid(pointwise_envelope, beta_grid))

# The two-point law implied by the pointwise candidate inverse CDF.
mean_XT = theta + (x0 - theta) * np.exp(-kappa * T)
p0_candidate = u_c
candidate_two_point_uniform_value = float(
    p0_candidate * x0
    + (1.0 - p0_candidate)
    * (p0_candidate * x0 + (1.0 - p0_candidate) * mean_XT)
)

# Calibrated levelwise policy for beta=0.40.
row40 = outer_candidate(0.40)
policy40 = solve_single_policy(row40['lambda_hat'])
policy40_terminal_mass = float(policy40['p_terminal_by_start'][0])
policy40_cdf = np.cumsum(policy40['stop_law'])
idx40 = int(np.argmin(np.abs(lambdas - row40['lambda_hat'])))
policy40_unpenalized_reward = float(
    Ux[0, idx40] - row40['lambda_hat'] * policy40_terminal_mass
)
mixing_weight_040 = float(
    (0.40 - policy40_terminal_mass) / (1.0 - policy40_terminal_mass)
)
feasible_mixed_reward_040 = float(
    (1.0 - mixing_weight_040) * policy40_unpenalized_reward
    + mixing_weight_040 * mean_XT
)
candidate_fixed_horizon_reward = float(
    p0_candidate * x0 + (1.0 - p0_candidate) * mean_XT
)

# -----------------------------
# Figures
# -----------------------------
plt.figure(figsize=(6.4, 4.2))
for beta in [0.20, 0.40, 0.55, 0.80]:
    dual = Ux[0] - beta * lambdas
    mask = lambdas <= 0.55
    plt.plot(lambdas[mask], dual[mask], label=rf'$\beta={beta:.2f}$')
    j = int(np.argmin(dual))
    plt.scatter([lambdas[j]], [dual[j]], s=28)
plt.xlabel(r'Lagrange multiplier $\lambda$')
plt.ylabel(r'$u^\lambda(0,x_0)-\beta\lambda$')
plt.title(r'Dual objectives at $x_0=0.2$')
plt.legend(frameon=False)
plt.tight_layout()
for ext in ('pdf', 'png'):
    plt.savefig(FIG_DIR / f'fig_dual_objectives.{ext}', dpi=220 if ext == 'png' else None,
                bbox_inches='tight')
plt.close()

plt.figure(figsize=(6.4, 4.2))
for beta in betas:
    row = outer_candidate(beta)
    plt.plot(times, row['envelope'], label=rf'$\beta={beta:.2f}$')
    plt.scatter([row['t_hat']], [row['value_hat']], s=28)
plt.xlabel(r'Starting time $t$')
plt.ylabel(r'Dual envelope $\overline{V}_\beta(t,x_0)$')
plt.title(r'Outer maximization of the dual envelope')
plt.legend(frameon=False, ncol=2)
plt.tight_layout()
for ext in ('pdf', 'png'):
    plt.savefig(FIG_DIR / f'fig_outer_dual_envelope.{ext}', dpi=220 if ext == 'png' else None,
                bbox_inches='tight')
plt.close()

u_plot = np.linspace(0.0, 0.999, 1000)
q_plot = np.where(u_plot < u_c, 0.0, T)
plt.figure(figsize=(6.4, 4.2))
plt.step(u_plot, q_plot, where='post',
         label=r'$\widehat q_{1-u}=T-\widehat t_{1-u}$')
plt.axvline(u_c, linestyle='--', label=rf'$u_c\approx {u_c:.3f}$')
plt.xlabel(r'CDF level $u$')
plt.ylabel(r'Pointwise horizon $\widehat q_{1-u}$')
plt.ylim(-0.04, 1.04)
plt.title('Pointwise dual horizon')
plt.legend(frameon=False)
plt.tight_layout()
for ext in ('pdf', 'png'):
    plt.savefig(FIG_DIR / f'fig_pointwise_horizon.{ext}', dpi=220 if ext == 'png' else None,
                bbox_inches='tight')
plt.close()

# Compatibility diagnostic: a calibrated levelwise policy versus the law implied by the pointwise horizon.
candidate_cdf = np.where(times < T, u_c, 1.0)
plt.figure(figsize=(6.4, 4.2))
plt.step(times, policy40_cdf, where='post',
         label=rf'CDF of $\tau^{{\widehat{{\lambda}}}}$ at $\beta=0.40$')
plt.step(times, candidate_cdf, where='post', linestyle='--',
         label=r'two-point CDF implied by $\widehat q_{1-u}$')
plt.xlabel(r'Stopping time $s$')
plt.ylabel(r'Cumulative probability')
plt.ylim(-0.02, 1.02)
plt.title('Compatibility diagnostic')
plt.legend(frameon=False)
plt.tight_layout()
for ext in ('pdf', 'png'):
    plt.savefig(FIG_DIR / f'fig_compatibility_diagnostic.{ext}', dpi=220 if ext == 'png' else None,
                bbox_inches='tight')
plt.close()

# Optional boundary diagnostic.
valid = np.isfinite(policy40['boundary'])
plt.figure(figsize=(6.4, 4.2))
plt.plot(times[valid], policy40['boundary'][valid],
         label=rf'$b^{{\lambda}}(t)$, $\lambda={row40["lambda_hat"]:.3f}$')
plt.plot(times, np.full_like(times, x0), linestyle='--', label=rf'$x_0={x0:.1f}$')
plt.xlabel(r'Time $t$')
plt.ylabel(r'State level $x$')
plt.title(r'Penalized stopping boundary at $\beta=0.40$')
plt.legend(frameon=False)
plt.tight_layout()
for ext in ('pdf', 'png'):
    plt.savefig(FIG_DIR / f'fig_penalized_boundary.{ext}', dpi=220 if ext == 'png' else None,
                bbox_inches='tight')
plt.close()

# Grid-refinement calculations.
def grid_refinement(nt_local, nx_local, beta=0.40):
    dt_local = T / nt_local
    t_local = np.linspace(0.0, T, nt_local + 1)
    x_local = np.linspace(xmin, xmax, nx_local)
    p_local = build_transition_matrix(x_local, dt_local)
    h_local = x_local[1] - x_local[0]
    pos = (x0 - xmin) / h_local
    i = int(np.floor(pos))
    f = pos - i
    lam_local = np.arange(0.0, 0.401, 0.001)
    values = x_local[:, None] + lam_local[None, :]
    at_x0 = np.empty((nt_local + 1, len(lam_local)))
    at_x0[nt_local] = (1.0 - f) * values[i] + f * values[i + 1]
    for n in range(nt_local - 1, -1, -1):
        values = np.maximum(x_local[:, None], p_local @ values)
        at_x0[n] = (1.0 - f) * values[i] + f * values[i + 1]
    objective = at_x0 - beta * lam_local[None, :]
    env = objective.min(axis=1)
    nstar = int(np.argmax(env))
    ell = int(np.argmin(objective[nstar]))
    return {
        'Nt': nt_local,
        'Nx': nx_local,
        'value': float(env[nstar]),
        't_hat': float(t_local[nstar]),
        'lambda_hat': float(lam_local[ell]),
    }

refinement = [
    grid_refinement(100, 301),
    grid_refinement(200, 401),
    grid_refinement(400, 601),
    grid_refinement(800, 801),
]

# Data files.
with (RESULTS_DIR / 'numerical_summary.csv').open('w', encoding='utf-8') as fh:
    fh.write('beta,t_hat,q_hat,lambda_hat,dual_value,selected_policy_terminal_mass\n')
    for row in summary:
        fh.write(
            f"{row['beta']:.6f},{row['t_hat']:.6f},{row['q_hat']:.6f},"
            f"{row['lambda_hat']:.6f},{row['value_hat']:.10f},"
            f"{row['selected_policy_terminal_mass']:.10f}\n"
        )

with (RESULTS_DIR / 'grid_refinement.csv').open('w', encoding='utf-8') as fh:
    fh.write('Nt,Nx,dual_value,t_hat,lambda_hat\n')
    for row in refinement:
        fh.write(
            f"{row['Nt']},{row['Nx']},{row['value']:.10f},"
            f"{row['t_hat']:.6f},{row['lambda_hat']:.6f}\n"
        )

metadata = {
    'parameters': {
        'T': T, 'kappa': kappa, 'theta': theta, 'sigma': sigma, 'x0': x0,
        'xmin': xmin, 'xmax': xmax, 'Nx': Nx, 'Nt': Nt,
        'GaussHermiteNodes': Mgh,
    },
    'beta_c': beta_c,
    'u_c': u_c,
    'pointwise_dual_upper_bound': pointwise_upper_bound,
    'candidate_fixed_horizon_reward': candidate_fixed_horizon_reward,
    'candidate_two_point_uniform_value': candidate_two_point_uniform_value,
    'trivial_stop_now_value': x0,
    'beta_040_unpenalized_reward': policy40_unpenalized_reward,
    'beta_040_mixing_weight': mixing_weight_040,
    'beta_040_feasible_mixed_reward': feasible_mixed_reward_040,
    'mean_XT': mean_XT,
    'beta_040_lambda': row40['lambda_hat'],
    'beta_040_terminal_mass': policy40_terminal_mass,
    'interior_outer_maximizer_found': interior_outer_maximizer,
}
(RESULTS_DIR / 'numerical_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')

# Save arrays needed for exact reproduction/diagnostics.
np.savez_compressed(
    RESULTS_DIR / 'numerical_arrays.npz',
    times=times,
    xgrid=xgrid,
    lambdas=lambdas,
    Ux=Ux,
    beta_grid=beta_grid,
    pointwise_envelope=pointwise_envelope,
    pointwise_q=pointwise_q,
    policy40_stop_law=policy40['stop_law'],
    policy40_cdf=policy40_cdf,
    policy40_boundary=policy40['boundary'],
)

print(json.dumps(metadata, indent=2))
print('Summary:')
for row in summary:
    print(row['beta'], row['t_hat'], row['q_hat'], row['lambda_hat'], row['value_hat'], row['selected_policy_terminal_mass'])
print('Refinement:')
for row in refinement:
    print(row)
