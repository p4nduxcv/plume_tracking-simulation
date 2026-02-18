from phi.torch.flow import *
import numpy as np


# --- STANDALONE PHYSICS FUNCTION (Faster & Stable) ---
# We define this outside the class so @jit_compile doesn't get confused by 'self'
@jit_compile
def run_physics_step(v, s, inflow, dt=1.0):
    s += resample(inflow, to=s) * 0.5
    s = advect.mac_cormack(s, v, dt)
    v = advect.semi_lagrangian(v, v, dt)
    v, _ = fluid.make_incompressible(v)
    return v, s


# --- THE ENVIRONMENT CLASS ---
class OceanEnv:
    def __init__(self, size=100):
        self.domain = Box(x=size, y=size)

        # Initialize Grids
        self.velocity = StaggeredGrid(0, extrapolation.BOUNDARY, x=size, y=size, bounds=self.domain)
        self.smoke = CenteredGrid(0, extrapolation.BOUNDARY, x=size, y=size, bounds=self.domain)
        self.inflow = Sphere(x=size // 2, y=10, radius=5)

    def update(self):
        # Call the standalone function
        self.velocity, self.smoke = run_physics_step(self.velocity, self.smoke, self.inflow)

    def get_concentration_at(self, x, y):
        # Extract data safely
        data = self.smoke.values.numpy('y,x')

        # Clip to ensure we don't crash
        x = int(np.clip(x, 0, data.shape[1] - 1))
        y = int(np.clip(y, 0, data.shape[0] - 1))

        return data[y, x]