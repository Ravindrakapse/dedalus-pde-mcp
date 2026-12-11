"""Reference text served as MCP resources."""

WORKFLOW = """\
# Workflow

1. create_domain: coordinates (cartesian x/y/z, polar phi/r, s2 phi/theta, spherical phi/theta/r) and dtype.
   Cartesian domains get unit vectors e<name> (ex, ez) and derivative helpers d<name> (dx, dz).
2. set_parameter for constants (numbers or expressions of earlier parameters, e.g. "(Rayleigh*Prandtl)**(-1/2)").
3. add_basis per cartesian coordinate (RealFourier/ComplexFourier periodic; ChebyshevT/Legendre bounded),
   or one curvilinear basis (Disk, Annulus, Sphere, Shell, Ball). dealias=1.5 for quadratic nonlinearities.
4. create_field for every unknown (scalar/vector/tensor) and for non-constant coefficients.
5. add_taus for each unknown along each bounded direction (see dedalus://tau-guide). Pressure-like variables
   use formulation="gauge".
6. set_field / fill_random for initial conditions, forcing and coefficient fields (grid expressions in the
   coordinates, numpy functions, parameters).
7. create_problem (IVP, LBVP, NLBVP, EVP) listing all variables INCLUDING tau fields, then add_equation once per
   variable: PDEs, boundary conditions such as "u(z=0) = 0", and gauges such as "integ(p) = 0".
8. Solve: solve_lbvp | solve_nlbvp | solve_evp (+ evp_drift_filter) | build_solver + configure_ivp +
   configure_cfl + add_output + advance (in-process) or start_run (background MPI run).
9. Check and look: check_resolution, evaluate, point_values, compute_error, plot_field, plot_spectrum,
   plot_eigenmode, plot_history, plot_output.
10. export_script writes a standalone Dedalus script that reproduces the session.

Errors come back as JSON {error, message, suggestion}. load_template shows complete worked examples.
"""

TAU_GUIDE = """\
# Boundary conditions with the generalized tau method

Dedalus imposes boundary conditions by adding tau terms: extra unknowns (tau fields) multiplied into the
equations through a Lift operator. Rules of thumb:

* One tau field per boundary condition, per variable, along each bounded (Chebyshev/Legendre/radial) direction.
  A second-order equation in z with conditions at z=0 and z=Lz needs two taus.
* Tau fields live on the bases of the variable minus the bounded one (e.g. on xbasis for a field on
  xbasis x zbasis). On curvilinear domains they live on the boundary: disk.edge, ball.surface,
  annulus.outer_edge, shell.outer_surface.
* Every tau field must be listed as a problem variable, and the number of equations must equal the
  number of variables (each boundary condition is one equation).
* Periodic directions (Fourier) and the sphere surface need no taus.

add_taus builds all of this for you:

* formulation="first_order" (count=2): creates tau_<v>1, tau_<v>2, lift_<basis>, and grad_<v> = grad(v) +
  e_z*lift(tau_<v>1). Write the Laplacian as div(grad_<v>) (or trace(grad_u) for the divergence of a velocity)
  and add "+ lift_<basis>(tau_<v>2)" to the equation of v. This is the formulation of the official examples.
* formulation="second_order" (count=2): creates lift2_<basis>(A, n); add
  "+ lift2_<basis>(tau_<v>1, -1) + lift2_<basis>(tau_<v>2, -2)" to the equation of v.
* formulation="plain": creates taus and lift_<basis>; add "+ lift_<basis>(tau_<v>)" (disk/ball, one boundary).
* formulation="gauge": creates a constant tau_<v> for a pressure-like variable; add "+ tau_<v>" to the
  incompressibility equation and the equation "integ(<v>) = 0".

Typical failures: "singular matrix" (missing gauge, wrong number of taus, conflicting boundary conditions such as
pure Neumann without a gauge), "equation count mismatch", "IVP LHS must be linear" (move nonlinear terms right).
"""

OPERATORS = """\
# Operators usable in equations and expressions

Differential: grad(A), div(A), lap(A), curl(A), dt(A) (IVP only), d<coord>(A) for cartesian coordinates
(dx, dy, dz) or Differentiate(A, coord).
Tensor algebra: A@B (dot product), cross(A, B), skew(A) (2D rotation by 90 degrees), trace(T), transpose(T)
or trans(T), comp(A, index=..., coord=...), radial(A), angular(A), azimuthal(A), MulCosine(A) (multiply by
cos(theta) on the sphere).
Integrals and averages: integ(A), integ(A, 'x'), ave(A).
Interpolation (boundary values, slices): A(z=0), A(r=1), dz(A)(z=Lz), radial(u(r=1)).
Tau terms: lift_<basis>(tau), lift2_<basis>(tau, n), Lift(tau, basis, n).
Pointwise functions: sin, cos, tan, exp, log, sqrt, sinh, cosh, tanh, arctan, abs, sign, erf, ... (bare names)
and numpy functions as np.<name>.
Constants: parameters, pi, unit vectors ex/ey/ez (cartesian), the eigenvalue (EVP), t (IVP time).

Grid expressions (set_field, compute_error) use the coordinate names as arrays (x, z, phi, theta, r), parameters,
pi, numpy functions (np.sin, np.exp, np.where, ...) and comparisons for masks.

Not allowed anywhere: imports, attribute access other than np.<name>/d3.<name>, names starting with an
underscore, string literals, lambdas, comprehensions, subscripts.
"""

BASES = """\
# Choosing bases

| Geometry | create_domain | add_basis kinds | Boundaries |
|---|---|---|---|
| periodic line/box | cartesian | RealFourier (float64) or ComplexFourier (complex128) | none |
| bounded interval | cartesian | ChebyshevT (default choice), ChebyshevU, Legendre, Jacobi(a, b) | 2 ends |
| channel/box | cartesian | Fourier in periodic directions + one Chebyshev direction | walls |
| disk | polar (phi, r) | Disk, shape [Nphi, Nr], radius | r = radius |
| annulus | polar | Annulus, shape [Nphi, Nr], radii [Ri, Ro] | r = Ri, Ro |
| sphere surface | s2 (phi, theta) | Sphere, shape [Nphi, Ntheta], radius | none |
| ball | spherical (phi, theta, r) | Ball, shape [Nphi, Ntheta, Nr], radius | r = radius |
| spherical shell | spherical | Shell, shape [Nphi, Ntheta, Nr], radii | r = Ri, Ro |

Use dealias=1.5 (3/2 rule) for quadratic nonlinearities, 1.0 for linear problems, 2.0 for cubic.
For linear eigenvalue problems use dtype complex128. To study one wavenumber k in a periodic direction use
ComplexFourier with size 4 and bounds [0, 2*pi/k], and pick the mode with solve_evp(group=[1, None]).
(With size 2 that mode is the Nyquist mode: eigenvalues are right but grid transforms drop it, so eigenmode
plots come out empty.)
Resolution is adequate when check_resolution reports coefficients decaying by ~6+ decades.
"""

TIMESTEPPERS = """\
# Timesteppers (IVP)

IMEX Runge-Kutta: RK111, RK222 (good default), RK443 (higher accuracy, larger stable steps), RKSMR, RKGFY.
Multistep: SBDF1-4 (SBDF2 common for stiff diffusive problems), CNAB1-2, MCNAB2, CNLF2.
Linear terms on the left-hand side are implicit; the right-hand side (nonlinear terms) is explicit.
Use configure_cfl with the velocity field for advective problems, or a fixed dt in advance.
"""

ALL = {
    "workflow": WORKFLOW,
    "tau-guide": TAU_GUIDE,
    "operators": OPERATORS,
    "bases": BASES,
    "timesteppers": TIMESTEPPERS,
}
