
# chiral_symmetry_breaking.py
# QCD Analog: Chiral Symmetry Breaking via Asymmetric Damping

import numpy as np
import matplotlib.pyplot as plt

# Grid and field parameters
Nx, Ny = 100, 100
dt = 0.05
damping_left = 0.95        # Slightly higher damping on left side
damping_right = 0.90       # Slightly lower damping on right side
lambda_fixed = 1.5
n_fixed = 2.17
twist_amplitude = 0.3
injection_radius = 10.0
timesteps = 150

# Initialize twist field and velocity
phi = np.zeros((Nx, Ny))
velocity = np.zeros((Nx, Ny))

# Inject a symmetric central pulse
cx, cy = Nx // 2, Ny // 2
for i in range(Nx):
    for j in range(Ny):
        r2 = (i - cx)**2 + (j - cy)**2
        phi[i, j] += np.exp(-r2 / injection_radius) * twist_amplitude

# Evolve field with asymmetric damping to induce symmetry breaking
for t in range(timesteps):
    new_phi = phi.copy()
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            laplacian = (
                phi[i+1, j] + phi[i-1, j] + phi[i, j+1] + phi[i, j-1] - 4 * phi[i, j]
            )
            force = -np.sign(phi[i, j]) * lambda_fixed * n_fixed * abs(phi[i, j])**(n_fixed - 1)
            acceleration = laplacian + force

            # Asymmetric damping left vs. right
            damping = damping_left if i < Nx // 2 else damping_right
            velocity[i, j] = damping * (velocity[i, j] + dt * acceleration)
            new_phi[i, j] += velocity[i, j]
    phi = new_phi.copy()

# Plot the final state
plt.figure(figsize=(6, 6))
plt.imshow(phi, cmap='inferno', origin='lower')
plt.title("Chiral Symmetry Breaking: Final Field Snapshot", fontsize=12)
plt.axis('off')
plt.colorbar(label='Twist Field Intensity')
plt.tight_layout()
plt.show()
