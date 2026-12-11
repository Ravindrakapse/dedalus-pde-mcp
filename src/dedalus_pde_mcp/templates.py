"""Ready-made problems written as sequences of tool calls.

Each template is exactly what a client would send, so loading one both builds a working
session and shows the pattern. Most follow the official Dedalus examples (same equations
and boundary conditions), some at smaller resolution so they run quickly in-process.
"""

from __future__ import annotations

from typing import Any

Step = tuple[str, dict[str, Any]]

TEMPLATES: dict[str, dict[str, Any]] = {}


def _t(name: str, kind: str, description: str, steps: list[Step], next_steps: str) -> None:
    TEMPLATES[name] = {"name": name, "problem": kind, "description": description, "steps": steps, "next": next_steps}


_t(
    "poisson_2d",
    "LBVP",
    "Poisson equation lap(u) = f on a periodic-by-bounded box (Fourier x Chebyshev); Dirichlet at y=0, "
    "Neumann at y=Ly; random smooth forcing. Mirrors examples/lbvp_2d_poisson.",
    [
        ("create_domain", {"coordinates": "cartesian", "names": ["x", "y"], "dtype": "float64"}),
        ("set_parameter", {"name": "Lx", "value": "2*pi"}),
        ("set_parameter", {"name": "Ly", "value": "pi"}),
        (
            "add_basis",
            {
                "name": "xbasis",
                "kind": "RealFourier",
                "coordinate": "x",
                "size": 256,
                "bounds": [0, "Lx"],
                "dealias": 1.0,
            },
        ),
        (
            "add_basis",
            {
                "name": "ybasis",
                "kind": "ChebyshevT",
                "coordinate": "y",
                "size": 128,
                "bounds": [0, "Ly"],
                "dealias": 1.0,
            },
        ),
        ("create_field", {"name": "u", "bases": ["xbasis", "ybasis"]}),
        ("create_field", {"name": "f", "bases": ["xbasis", "ybasis"]}),
        ("create_field", {"name": "g", "bases": ["xbasis"]}),
        ("create_field", {"name": "h", "bases": ["xbasis"]}),
        ("add_taus", {"variable": "u", "basis": "ybasis", "count": 2, "formulation": "second_order"}),
        ("fill_random", {"name": "f", "scale": 1.0, "seed": 40, "distribution": "normal", "low_pass_scales": 0.25}),
        ("set_field", {"name": "g", "expression": "0.025*np.sin(8*x)"}),
        ("set_field", {"name": "h", "expression": "0"}),
        ("create_problem", {"kind": "LBVP", "variables": ["u", "tau_u1", "tau_u2"]}),
        ("add_equation", {"equation": "lap(u) + lift2_ybasis(tau_u1, -1) + lift2_ybasis(tau_u2, -2) = f"}),
        ("add_equation", {"equation": "u(y=0) = g"}),
        ("add_equation", {"equation": "dy(u)(y=Ly) = h"}),
    ],
    "solve_lbvp, then plot_field('u').",
)

_t(
    "waves_on_a_string",
    "EVP",
    "Eigenmodes of u'' + lambda u = 0 on [0, 1] with u = 0 at both ends (Legendre). Exact eigenvalues (n pi)^2. "
    "Mirrors examples/evp_1d_waves_on_a_string.",
    [
        ("create_domain", {"coordinates": "cartesian", "names": ["x"], "dtype": "complex128"}),
        (
            "add_basis",
            {"name": "xbasis", "kind": "Legendre", "coordinate": "x", "size": 128, "bounds": [0, 1], "dealias": 1.0},
        ),
        ("create_field", {"name": "u", "bases": ["xbasis"]}),
        ("add_taus", {"variable": "u", "basis": "xbasis", "count": 2, "formulation": "first_order"}),
        ("create_problem", {"kind": "EVP", "variables": ["u", "tau_u1", "tau_u2"], "eigenvalue": "s"}),
        ("add_equation", {"equation": "s*u + div(grad_u) + lift_xbasis(tau_u2) = 0"}),
        ("add_equation", {"equation": "u(x=0) = 0"}),
        ("add_equation", {"equation": "u(x=1) = 0"}),
    ],
    "solve_evp(sort='abs'), evp_drift_filter, plot_eigenmode(index, 'u').",
)

_t(
    "kdv_burgers",
    "IVP",
    "KdV-Burgers equation u_t - a u_xx - b u_xxx = -u u_x on a periodic domain from a sech-like front. "
    "Mirrors examples/ivp_1d_kdv_burgers.",
    [
        ("create_domain", {"coordinates": "cartesian", "names": ["x"], "dtype": "float64"}),
        ("set_parameter", {"name": "Lx", "value": 10}),
        ("set_parameter", {"name": "a", "value": 1e-4}),
        ("set_parameter", {"name": "b", "value": 2e-4}),
        (
            "add_basis",
            {
                "name": "xbasis",
                "kind": "RealFourier",
                "coordinate": "x",
                "size": 1024,
                "bounds": [0, "Lx"],
                "dealias": 1.5,
            },
        ),
        ("create_field", {"name": "u", "bases": ["xbasis"]}),
        ("set_field", {"name": "u", "expression": "np.log(1 + np.cosh(20)**2/np.cosh(20*(x - 0.2*Lx))**2) / (2*20)"}),
        ("create_problem", {"kind": "IVP", "variables": ["u"]}),
        ("add_equation", {"equation": "dt(u) - a*dx(dx(u)) - b*dx(dx(dx(u))) = - u*dx(u)"}),
        ("build_solver", {"timestepper": "SBDF2"}),
        ("configure_ivp", {"stop_sim_time": 10}),
        ("add_output", {"handler": "snapshots", "tasks": [{"expression": "u", "name": "u"}], "sim_dt": 0.05}),
    ],
    "advance(dt=2e-3, until_sim_time=10), then plot_output('session', 'snapshots', 'u') or plot_field('u').",
)

_t(
    "rayleigh_benard_2d",
    "IVP",
    "2D Rayleigh-Benard convection (Boussinesq), no-slip walls, Ra = 2e6, Pr = 1, Fourier x Chebyshev, "
    "first-order tau formulation. Mirrors examples/ivp_2d_rayleigh_benard (resolution 256 x 64).",
    [
        ("create_domain", {"coordinates": "cartesian", "names": ["x", "z"], "dtype": "float64"}),
        ("set_parameter", {"name": "Lx", "value": 4}),
        ("set_parameter", {"name": "Lz", "value": 1}),
        ("set_parameter", {"name": "Rayleigh", "value": 2e6}),
        ("set_parameter", {"name": "Prandtl", "value": 1}),
        ("set_parameter", {"name": "kappa", "value": "(Rayleigh * Prandtl)**(-1/2)"}),
        ("set_parameter", {"name": "nu", "value": "(Rayleigh / Prandtl)**(-1/2)"}),
        (
            "add_basis",
            {
                "name": "xbasis",
                "kind": "RealFourier",
                "coordinate": "x",
                "size": 256,
                "bounds": [0, "Lx"],
                "dealias": 1.5,
            },
        ),
        (
            "add_basis",
            {
                "name": "zbasis",
                "kind": "ChebyshevT",
                "coordinate": "z",
                "size": 64,
                "bounds": [0, "Lz"],
                "dealias": 1.5,
            },
        ),
        ("create_field", {"name": "p", "bases": ["xbasis", "zbasis"]}),
        ("create_field", {"name": "b", "bases": ["xbasis", "zbasis"]}),
        ("create_field", {"name": "u", "bases": ["xbasis", "zbasis"], "tensor": "vector"}),
        ("add_taus", {"variable": "p", "basis": "zbasis", "formulation": "gauge"}),
        ("add_taus", {"variable": "b", "basis": "zbasis", "count": 2, "formulation": "first_order"}),
        ("add_taus", {"variable": "u", "basis": "zbasis", "count": 2, "formulation": "first_order"}),
        (
            "create_problem",
            {"kind": "IVP", "variables": ["p", "b", "u", "tau_p", "tau_b1", "tau_b2", "tau_u1", "tau_u2"]},
        ),
        ("add_equation", {"equation": "trace(grad_u) + tau_p = 0"}),
        ("add_equation", {"equation": "dt(b) - kappa*div(grad_b) + lift_zbasis(tau_b2) = - u@grad(b)"}),
        ("add_equation", {"equation": "dt(u) - nu*div(grad_u) + grad(p) - b*ez + lift_zbasis(tau_u2) = - u@grad(u)"}),
        ("add_equation", {"equation": "b(z=0) = Lz"}),
        ("add_equation", {"equation": "u(z=0) = 0"}),
        ("add_equation", {"equation": "b(z=Lz) = 0"}),
        ("add_equation", {"equation": "u(z=Lz) = 0"}),
        ("add_equation", {"equation": "integ(p) = 0"}),
        ("fill_random", {"name": "b", "scale": 1e-3, "seed": 42, "distribution": "normal"}),
        ("set_field", {"name": "b", "expression": "z*(Lz - z)", "operation": "multiply"}),
        ("set_field", {"name": "b", "expression": "Lz - z", "operation": "add"}),
        ("build_solver", {"timestepper": "RK222"}),
        ("configure_ivp", {"stop_sim_time": 50}),
        (
            "configure_cfl",
            {
                "velocity": "u",
                "initial_dt": 0.125,
                "max_dt": 0.125,
                "safety": 0.5,
                "threshold": 0.05,
                "cadence": 10,
                "max_change": 1.5,
                "min_change": 0.5,
            },
        ),
        ("add_flow_property", {"expression": "np.sqrt(u@u)/nu", "name": "Re"}),
        (
            "add_output",
            {
                "handler": "snapshots",
                "sim_dt": 0.25,
                "max_writes": 50,
                "tasks": [
                    {"expression": "b", "name": "buoyancy"},
                    {"expression": "-div(skew(u))", "name": "vorticity"},
                ],
            },
        ),
        (
            "add_output",
            {"handler": "scalars", "sim_dt": 0.1, "tasks": [{"expression": "integ(0.5*u@u)", "name": "KE"}]},
        ),
    ],
    "advance for a few hundred steps in-process, or start_run(n_procs=4) for the full run to t = 50.",
)

_t(
    "rayleigh_benard_onset",
    "EVP",
    "Linear stability of Rayleigh-Benard convection between no-slip walls at kx = 3.117; Ra = 1707.76 is "
    "the critical value, so the largest growth rate Im(omega) should be ~0. Mirrors examples/evp_1d_rayleigh_benard.",
    [
        ("create_domain", {"coordinates": "cartesian", "names": ["x", "z"], "dtype": "complex128"}),
        ("set_parameter", {"name": "kx", "value": 3.117}),
        ("set_parameter", {"name": "Rayleigh", "value": 1707.76}),
        ("set_parameter", {"name": "Prandtl", "value": 1}),
        ("set_parameter", {"name": "kappa", "value": "(Rayleigh * Prandtl)**(-1/2)"}),
        ("set_parameter", {"name": "nu", "value": "(Rayleigh / Prandtl)**(-1/2)"}),
        (
            "add_basis",
            {
                "name": "xbasis",
                "kind": "ComplexFourier",
                "coordinate": "x",
                "size": 4,
                "bounds": [0, "2*pi/kx"],
                "dealias": 1.0,
            },
        ),
        (
            "add_basis",
            {"name": "zbasis", "kind": "ChebyshevT", "coordinate": "z", "size": 64, "bounds": [0, 1], "dealias": 1.0},
        ),
        ("create_field", {"name": "p", "bases": ["xbasis", "zbasis"]}),
        ("create_field", {"name": "b", "bases": ["xbasis", "zbasis"]}),
        ("create_field", {"name": "u", "bases": ["xbasis", "zbasis"], "tensor": "vector"}),
        ("add_taus", {"variable": "p", "basis": "zbasis", "formulation": "gauge"}),
        ("add_taus", {"variable": "b", "basis": "zbasis", "count": 2, "formulation": "first_order"}),
        ("add_taus", {"variable": "u", "basis": "zbasis", "count": 2, "formulation": "first_order"}),
        (
            "create_problem",
            {
                "kind": "EVP",
                "variables": ["p", "b", "u", "tau_p", "tau_b1", "tau_b2", "tau_u1", "tau_u2"],
                "eigenvalue": "omega",
            },
        ),
        ("define_substitution", {"name": "dt", "expression": "-1j*omega*A", "args": ["A"]}),
        ("add_equation", {"equation": "trace(grad_u) + tau_p = 0"}),
        ("add_equation", {"equation": "dt(b) - kappa*div(grad_b) + lift_zbasis(tau_b2) - ez@u = 0"}),
        ("add_equation", {"equation": "dt(u) - nu*div(grad_u) + grad(p) - b*ez + lift_zbasis(tau_u2) = 0"}),
        ("add_equation", {"equation": "b(z=0) = 0"}),
        ("add_equation", {"equation": "u(z=0) = 0"}),
        ("add_equation", {"equation": "b(z=1) = 0"}),
        ("add_equation", {"equation": "u(z=1) = 0"}),
        ("add_equation", {"equation": "integ(p) = 0"}),
    ],
    "solve_evp(group=[1, None], sparse=True, n_modes=10, target=0, sort='imag', entry_cutoff=0): group [1, None] is "
    "the Fourier mode with wavenumber kx; then plot_eigenmode(index, 'b').",
)

_t(
    "lane_emden_ball",
    "NLBVP",
    "Lane-Emden equation lap(f) = -f^n in the unit ball (n = 3), solved by Newton iteration; the radius "
    "R = f(0)^((n-1)/2) should be 6.896848619. Mirrors examples/nlbvp_ball_lane_emden.",
    [
        ("create_domain", {"coordinates": "spherical", "dtype": "float64"}),
        ("set_parameter", {"name": "n", "value": 3.0}),
        ("add_basis", {"name": "ball", "kind": "Ball", "shape": [1, 1, 64], "radius": 1, "dealias": 2.0}),
        ("create_field", {"name": "f", "bases": ["ball"]}),
        ("add_taus", {"variable": "f", "basis": "ball", "count": 1, "formulation": "plain"}),
        ("set_field", {"name": "f", "expression": "5**(2/(n-1)) * (1 - r**2)**2"}),
        ("create_problem", {"kind": "NLBVP", "variables": ["f", "tau_f"]}),
        ("add_equation", {"equation": "lap(f) + lift_ball(tau_f) = - f**n"}),
        ("add_equation", {"equation": "f(r=1) = 0"}),
    ],
    "solve_nlbvp(tolerance=1e-10, ncc_cutoff=1e-3), then evaluate('f(r=0)').",
)

_t(
    "pipe_flow",
    "EVP",
    "Linear stability of Hagen-Poiseuille pipe flow (disk cross-section, axial wavenumber kz = 1, azimuthal "
    "mode m = 5, Re = 1e4). Mirrors examples/evp_disk_pipe_flow.",
    [
        ("create_domain", {"coordinates": "polar", "names": ["phi", "r"], "dtype": "complex128"}),
        ("set_parameter", {"name": "Re", "value": 1e4}),
        ("set_parameter", {"name": "kz", "value": 1}),
        ("add_basis", {"name": "disk", "kind": "Disk", "shape": [12, 64], "radius": 1, "dealias": 1.0}),
        ("create_field", {"name": "u", "bases": ["disk"], "tensor": "vector"}),
        ("create_field", {"name": "w", "bases": ["disk"]}),
        ("create_field", {"name": "p", "bases": ["disk"]}),
        ("create_field", {"name": "w0", "bases": ["disk.radial_basis"]}),
        ("set_field", {"name": "w0", "expression": "1 - r**2"}),
        ("add_taus", {"variable": "u", "basis": "disk", "count": 1, "formulation": "plain"}),
        ("add_taus", {"variable": "w", "basis": "disk", "count": 1, "formulation": "plain"}),
        ("add_taus", {"variable": "p", "basis": "disk", "formulation": "gauge"}),
        ("create_problem", {"kind": "EVP", "variables": ["u", "w", "p", "tau_u", "tau_w", "tau_p"], "eigenvalue": "s"}),
        ("define_substitution", {"name": "dt", "expression": "s*A", "args": ["A"]}),
        ("define_substitution", {"name": "dz", "expression": "1j*kz*A", "args": ["A"]}),
        ("add_equation", {"equation": "div(u) + dz(w) + tau_p = 0"}),
        (
            "add_equation",
            {"equation": "dt(u) + w0*dz(u) + grad(p) - (1/Re)*(lap(u) + dz(dz(u))) + lift_disk(tau_u) = 0"},
        ),
        (
            "add_equation",
            {"equation": "dt(w) + w0*dz(w) + u@grad(w0) + dz(p) - (1/Re)*(lap(w) + dz(dz(w))) + lift_disk(tau_w) = 0"},
        ),
        ("add_equation", {"equation": "u(r=1) = 0"}),
        ("add_equation", {"equation": "w(r=1) = 0"}),
        ("add_equation", {"equation": "integ(p) = 0"}),
    ],
    "solve_evp(group=[5, None], sort='real'); the least stable mode has the largest real part.",
)

_t(
    "shallow_water_sphere",
    "IVP",
    "Galewsky barotropically unstable jet on the rotating sphere (shallow water, SphereBasis), balanced height "
    "from an LBVP, then a perturbed IVP. Mirrors examples/ivp_sphere_shallow_water at half resolution.",
    [
        ("create_domain", {"coordinates": "s2", "names": ["phi", "theta"], "dtype": "float64"}),
        ("set_parameter", {"name": "meter", "value": "1/6.37122e6"}),
        ("set_parameter", {"name": "hour", "value": 1}),
        ("set_parameter", {"name": "second", "value": "hour/3600"}),
        ("set_parameter", {"name": "R", "value": "6.37122e6*meter"}),
        ("set_parameter", {"name": "Omega", "value": "7.292e-5/second"}),
        ("set_parameter", {"name": "nu", "value": "1e5*meter**2/second/32**2"}),
        ("set_parameter", {"name": "g", "value": "9.80616*meter/second**2"}),
        ("set_parameter", {"name": "H", "value": "1e4*meter"}),
        ("set_parameter", {"name": "umax", "value": "80*meter/second"}),
        ("set_parameter", {"name": "lat0", "value": "pi/7"}),
        ("set_parameter", {"name": "lat1", "value": "pi/2 - lat0"}),
        ("set_parameter", {"name": "en", "value": "np.exp(-4/(lat1 - lat0)**2)"}),
        ("add_basis", {"name": "sphere", "kind": "Sphere", "shape": [128, 64], "radius": "R", "dealias": 1.5}),
        ("create_field", {"name": "u", "bases": ["sphere"], "tensor": "vector"}),
        ("create_field", {"name": "h", "bases": ["sphere"]}),
        ("create_field", {"name": "c"}),
        ("define_substitution", {"name": "zcross", "expression": "MulCosine(skew(A))", "args": ["A"]}),
        (
            "set_field",
            {
                "name": "u",
                "component": 0,
                "expression": "np.where(((pi/2 - theta) > lat0)*((pi/2 - theta) < lat1), "
                "umax/en*np.exp(1/np.minimum(((pi/2 - theta) - lat0)*((pi/2 - theta) - lat1), -1e-12)), 0) + 0*phi",
            },
        ),
        ("create_problem", {"kind": "LBVP", "variables": ["h", "c"]}),
        ("add_equation", {"equation": "g*lap(h) + c = - div(u@grad(u) + 2*Omega*zcross(u))"}),
        ("add_equation", {"equation": "ave(h) = 0"}),
        ("solve_lbvp", {}),
        (
            "set_field",
            {
                "name": "h",
                "operation": "add",
                "expression": (
                    "120*meter*np.cos(pi/2 - theta)*np.exp(-(phi/(1/3))**2)"
                    "*np.exp(-((pi/4 - (pi/2 - theta))/(1/15))**2)"
                ),
            },
        ),
        ("create_problem", {"kind": "IVP", "variables": ["u", "h"]}),
        ("add_equation", {"equation": "dt(u) + nu*lap(lap(u)) + g*grad(h) + 2*Omega*zcross(u) = - u@grad(u)"}),
        ("add_equation", {"equation": "dt(h) + nu*lap(lap(h)) + H*div(u) = - div(h*u)"}),
        ("build_solver", {"timestepper": "RK222"}),
        ("configure_ivp", {"stop_sim_time": 360}),
        (
            "add_output",
            {
                "handler": "snapshots",
                "sim_dt": 1,
                "max_writes": 10,
                "tasks": [{"expression": "h", "name": "height"}, {"expression": "-div(skew(u))", "name": "vorticity"}],
            },
        ),
    ],
    "advance(dt=600*second ~ 0.1667 hour) for some steps or start_run; plot_field('-div(skew(u))') shows the jet.",
)


def list_templates() -> list[dict[str, Any]]:
    return [
        {"name": t["name"], "problem": t["problem"], "description": t["description"], "n_steps": len(t["steps"])}
        for t in TEMPLATES.values()
    ]
