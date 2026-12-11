# Tutorials

Each tutorial is a sequence of tool calls, written as `tool(arguments)`. A client issues the same calls.
`load_template(name)` replays complete versions of these set-ups.

## 1. Poisson equation (LBVP)

Solve lap(u) = f on [0, 2π] × [0, 1], periodic in x, with u = 0 at both walls, and compare with the exact
solution u = sin(x) sin(πy).

```
create_domain(coordinates="cartesian", names=["x", "y"])
add_basis(name="xb", kind="RealFourier", coordinate="x", size=32, bounds=[0, "2*pi"], dealias=1)
add_basis(name="yb", kind="ChebyshevT", coordinate="y", size=32, bounds=[0, 1], dealias=1)
create_field(name="u", bases=["xb", "yb"])
create_field(name="f", bases=["xb", "yb"])
add_taus(variable="u", basis="yb", count=2, formulation="second_order")
set_field(name="f", expression="-(1 + pi**2)*np.sin(x)*np.sin(pi*y)")
create_problem(kind="LBVP", variables=["u", "tau_u1", "tau_u2"])
add_equation(equation="lap(u) + lift2_yb(tau_u1, -1) + lift2_yb(tau_u2, -2) = f")
add_equation(equation="u(y=0) = 0")
add_equation(equation="u(y=1) = 0")
solve_lbvp()
compute_error(expression="u", exact="np.sin(x)*np.sin(pi*y)")      # linf_error below 1e-10
plot_field(expression="u")
```

## 2. Onset of Rayleigh-Bénard convection (EVP)

```
load_template(name="rayleigh_benard_onset")      # Ra = 1707.76, kx = 3.117, no-slip walls
solve_evp(group=[1, None], sparse=True, n_modes=10, target=0, sort="imag", entry_cutoff=0)
evp_drift_filter()
plot_eigenmode(index=<index of the first eigenvalue>, variable="b")
```

The largest growth rate Im(ω) is about zero: 1707.76 is the critical Rayleigh number. Change `Rayleigh` with
`set_parameter` in a rebuilt session to scan above and below onset.

## 3. Rayleigh-Bénard convection (IVP) as an MPI run

```
load_template(name="rayleigh_benard_2d")         # 256 x 64 modes, Ra = 2e6, outputs every 0.25 time units
advance(steps=200)                               # quick in-process check: dt, max Re, no NaN
check_resolution(expression="b")
start_run(n_procs=4, label="Ra 2e6")             # the full run to t = 50
get_run_status(run_id=...)                       # state, iteration, sim_time, max Re
plot_output(source=run_id, handler="snapshots", task="buoyancy")
plot_output_series(source=run_id, handler="scalars", tasks=["KE"])
```

## 4. Lane-Emden equation in a ball (NLBVP)

```
load_template(name="lane_emden_ball")
solve_nlbvp(tolerance=1e-10, ncc_cutoff=1e-3)
evaluate(expression="f(r=0)")                    # 6.896848619... for n = 3
plot_field(expression="f")
```

## 5. Shallow water on the sphere

```
load_template(name="shallow_water_sphere")       # balanced Galewsky jet + perturbation
advance(steps=200, dt=0.1666)
plot_field(expression="-div(skew(u))", title="vorticity")
```

## Exporting the work

`export_script()` writes a standalone Dedalus script for any of these sessions to `workspace/scripts/`. It runs
with `python script.py` or `mpiexec -n 4 python script.py`.
