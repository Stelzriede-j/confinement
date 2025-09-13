# chiral_symmetry_energy_split.py
# QCD Analog: Chiral Symmetry Breaking with Left vs. Right Energy Comparison

import numpy as np
import matplotlib.pyplot as plt

# Grid and model parameters
Nx, Ny = 100, 100
dt = 0.05
damping_left = 0.95
damping_right = 0.90
lambda_fixed = 1.5
n_fixed = 2.17
twist_amplitude = 0.3
injection_radius = 10.0
timesteps = 150

# Initialize field and velocity
phi = np.zeros((Nx, Ny))
velocity = np.zeros((Nx, Ny))

# Inject a symmetric twist pulse
cx, cy = Nx // 2, Ny // 2
for i in range(Nx):
    for j in range(Ny):
        r2 = (i - cx)**2 + (j - cy)**2
        phi[i, j] += np.exp(-r2 / injection_radius) * twist_amplitude

# Evolve the field with asymmetric damping
for t in range(timesteps):
    new_phi = phi.copy()
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            laplacian = (
                phi[i+1, j] + phi[i-1, j] + phi[i, j+1] + phi[i, j-1] - 4 * phi[i, j]
            )
            force = -np.sign(phi[i, j]) * lambda_fixed * n_fixed * abs(phi[i, j])**(n_fixed - 1)
            acceleration = laplacian + force
            damping = damping_left if i < Nx // 2 else damping_right
            velocity[i, j] = damping * (velocity[i, j] + dt * acceleration)
            new_phi[i, j] += velocity[i, j]
    phi = new_phi.copy()

# Compute energy split
left_phi = phi[:Nx//2, :]
right_phi = phi[Nx//2:, :]

E_left = np.sum(0.5 * left_phi**2 + lambda_fixed * np.abs(left_phi)**n_fixed)
E_right = np.sum(0.5 * right_phi**2 + lambda_fixed * np.abs(right_phi)**n_fixed)

# Plot result
plt.figure(figsize=(6, 4))
plt.bar(["Left Side", "Right Side"], [E_left, E_right], color=["blue", "red"])
plt.title("Energy Distribution After Chiral Symmetry Breaking", fontsize=12)
plt.ylabel("Total Field Energy", fontsize=10)
plt.tight_layout()
plt.show()

print("E_left =", E_left)
print("E_right =", E_right)
