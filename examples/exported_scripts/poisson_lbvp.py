"""Generated Dedalus script (dedalus-pde-mcp session export)."""

import json
import logging
import time
import numpy as np
import dedalus.public as d3
from dedalus.core.problems import parseables as dedalus_operators

# bare operator names (grad, lap, integ, ...) as used in equation strings
globals().update({k: v for k, v in dedalus_operators.items() if k != 'abs'})
logger = logging.getLogger(__name__)
OUTPUT_DIR = '.'
pi = np.pi

# create_domain
coords = d3.CartesianCoordinates('x', 'y')
dist = d3.Distributor(coords, dtype=np.float64)
ex, ey = coords.unit_vector_fields(dist)
dx = lambda A: d3.Differentiate(A, coords['x'])
dy = lambda A: d3.Differentiate(A, coords['y'])

# add_basis
xb = d3.RealFourier(coords['x'], size=32, bounds=(0.0, 2*pi), dealias=1.0)

# add_basis
yb = d3.ChebyshevT(coords['y'], size=32, bounds=(0.0, 1.0), dealias=1.0)

# create_field
u = dist.Field(name='u', bases=(xb, yb))

# create_field
f = dist.Field(name='f', bases=(xb, yb))

# add_taus
tau_u1 = dist.Field(name='tau_u1', bases=xb)
tau_u2 = dist.Field(name='tau_u2', bases=xb)
lift2_yb = lambda A, n: d3.Lift(A, yb.derivative_basis(2), n)

# set_field
f.change_scales(1.0)
x, y = dist.local_grids(xb, yb)
pi = np.pi
f['g'] = -(1 + pi**2)*np.sin(x)*np.sin(pi*y)

# create_problem
problem = d3.LBVP([u, tau_u1, tau_u2], namespace=locals())

# add_equation
problem.add_equation('lap(u) + lift2_yb(tau_u1, -1) + lift2_yb(tau_u2, -2) = f')

# add_equation
problem.add_equation('u(y=0) = 0')

# add_equation
problem.add_equation('u(y=1) = 0')

# build_solver
solver = problem.build_solver()

# solve_lbvp
solver.solve()

