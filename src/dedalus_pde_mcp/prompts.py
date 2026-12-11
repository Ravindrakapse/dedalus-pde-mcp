"""MCP prompts: starting points for common studies."""

from __future__ import annotations

from mcp.server import MCPServer


def register(server: MCPServer) -> None:
    @server.prompt(title="Convection study")
    def setup_convection(rayleigh: str = "1e6", prandtl: str = "1", geometry: str = "2D box") -> str:
        """Set up and run a Rayleigh-Benard convection simulation."""
        return (
            f"Set up Rayleigh-Benard convection in a {geometry} with Ra = {rayleigh} and Pr = {prandtl} using the "
            "dedalus tools. Start from load_template('rayleigh_benard_2d') and adapt parameters and resolution with "
            "set_parameter / add_basis (or rebuild for another geometry: annulus, shell, ball). Before a long run, "
            "advance about 200 steps, check check_resolution('b') and plot_field('b'); then start_run with several "
            "MPI processes and monitor get_run_status. Report the Reynolds number and kinetic energy trends and show "
            "the final buoyancy field."
        )

    @server.prompt(title="Linear stability analysis")
    def setup_linear_stability(flow: str = "plane Poiseuille flow", parameter: str = "Reynolds number") -> str:
        """Set up a linear stability (eigenvalue) analysis."""
        return (
            f"Analyse the linear stability of {flow} as a function of the {parameter} with the dedalus tools. Use "
            "create_domain(dtype='complex128'), a ComplexFourier basis of size 4 per periodic direction (select the "
            "wavenumber with group=[1, None]), a Chebyshev or radial basis for the bounded direction and add_taus "
            "for every boundary condition. Write d/dt as a substitution of the eigenvalue (define_substitution). Use "
            "solve_evp, confirm the leading eigenvalues with evp_drift_filter, plot the leading eigenmode, and scan "
            "the parameter to locate the critical value. load_template('rayleigh_benard_onset') and 'pipe_flow' show "
            "the pattern."
        )

    @server.prompt(title="Poisson problem")
    def setup_poisson(region: str = "rectangle periodic in x", forcing: str = "a smooth random field") -> str:
        """Solve a Poisson / Helmholtz boundary value problem."""
        return (
            f"Solve a Poisson problem on a {region} with forcing {forcing} using the dedalus tools: create the "
            "domain and bases, the unknown and forcing fields, add_taus(formulation='second_order') along the bounded "
            "direction, an LBVP with the boundary conditions, solve_lbvp, then check_resolution and plot_field. If an "
            "exact solution is known, report compute_error. load_template('poisson_2d') shows the pattern."
        )

    @server.prompt(title="Debug a blow-up")
    def debug_blowup() -> str:
        """Diagnose a simulation that produced NaN/Inf."""
        return (
            "The time stepping blew up. Diagnose it with the dedalus tools: get_solver_status, plot_history (dt and "
            "flow properties), check_resolution on the main fields at the last finite state, and get_problem_info. "
            "Typical causes: CFL safety too high or max_dt too large, missing dealiasing (dealias=1.5) for nonlinear "
            "terms, insufficient resolution (coefficient tails above 1e-3), a wrong sign on a diffusion term, or "
            "boundary conditions inconsistent with the initial state. Propose the smallest change that fixes it and "
            "test it."
        )

    @server.prompt(title="Resolution study")
    def resolution_study(field: str = "b") -> str:
        """Check that results do not depend on resolution."""
        return (
            f"Run a resolution study for field {field!r}: record check_resolution('{field}') and a key diagnostic, "
            "then rebuild with the bounded-direction size increased by 1.5x and repeat. Report how the diagnostic and "
            "the coefficient tail change; for eigenvalue problems use evp_drift_filter."
        )
