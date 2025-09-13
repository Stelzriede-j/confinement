# glueball_test.py
# QCD Behavior Test: Glueball Formation via Symmetric Field Excitation

import numpy as np
import matplotlib.pyplot as plt

# Grid and field parameters
Nx, Ny = 100, 100
dt = 0.05
damping = 0.95
lambda_fixed = 1.5
n_fixed = 2.17
twist_amplitude = 0.5      # stronger central pulse
injection_radius = 8.0     # compact excitation
timesteps = 150

# Initialize twist field and velocity
phi = np.zeros((Nx, Ny))
velocity = np.zeros((Nx, Ny))

# Center of the grid
cx, cy = Nx // 2, Ny // 2

# Inject a symmetric radial pulse at t = 0
for i in range(Nx):
    for j in range(Ny):
        r2 = (i - cx)**2 + (j - cy)**2
        phi[i, j] += np.exp(-r2 / injection_radius) * twist_amplitude

# Evolve the field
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
    phi = new_phi

# Plot final field snapshot
plt.figure(figsize=(6, 6))
plt.imshow(phi, cmap='inferno', origin='lower')
plt.title("Glueball Test: Final Field Snapshot", fontsize=12)
plt.axis('off')
plt.colorbar(label='Twist Field Intensity')
plt.tight_layout()
plt.show()
