# glueball_collision_still.py
# QCD Analog: Glueball Collision (Final Field Snapshot)

import numpy as np
import matplotlib.pyplot as plt

# Grid and field parameters
Nx, Ny = 300, 300
dt = 0.05
damping = 0.95
lambda_fixed = 1.5
n_fixed = 2.17
twist_amplitude = 0.5
injection_radius = 8.0
timesteps = 150

# Initialize twist field and velocity
phi = np.zeros((Nx, Ny))
velocity = np.zeros((Nx, Ny))

# Position two glueballs on opposite sides of the grid
cx1, cy1 = Nx // 3, Ny // 2
cx2, cy2 = 2 * Nx // 3, Ny // 2

# Inject both glueballs into the field (no animation, no velocity)
for i in range(Nx):
    for j in range(Ny):
        r1 = (i - cx1)**2 + (j - cy1)**2
        r2 = (i - cx2)**2 + (j - cy2)**2
        phi[i, j] += np.exp(-r1 / injection_radius) * twist_amplitude
        phi[i, j] += np.exp(-r2 / injection_radius) * twist_amplitude

# Evolve the system (they interact naturally due to nonlinearity)
for t in range(timesteps):
    new_phi = phi.copy()
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            laplacian = (
                phi[i+1, j] + phi[i-1, j] + phi[i, j+1] + phi[i, j-1] - 4 * phi[i, j]
            )
            force = -np.sign(phi[i, j]) * lambda_fixed * n_fixed * abs(phi[i, j])**(n_fixed - 1)
            acceleration = laplacian + force
            velocity[i, j] = damping * (velocity[i, j] + dt * acceleration)
            new_phi[i, j] += velocity[i, j]
    phi = new_phi.copy()

# Display final state
plt.figure(figsize=(6, 6), dpi=300)
plt.imshow(phi, cmap='inferno', origin='lower')
plt.title("Glueball Collision – Final Snapshot", fontsize=12)
plt.axis('off')
plt.colorbar(label='Twist Field Intensity')
plt.tight_layout()
plt.show()
