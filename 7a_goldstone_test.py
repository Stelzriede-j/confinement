# goldstone_mode_test.py
# QCD Analog: Goldstone Mode Detection After Symmetry Breaking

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
timesteps = 100

# Initialize field
phi = np.zeros((Nx, Ny))
velocity = np.zeros((Nx, Ny))

# Symmetric central twist injection
cx, cy = Nx // 2, Ny // 2
for i in range(Nx):
    for j in range(Ny):
        r2 = (i - cx)**2 + (j - cy)**2
        phi[i, j] += np.exp(-r2 / injection_radius) * twist_amplitude

# Phase 1: Chiral symmetry breaking via asymmetric damping
for t in range(timesteps):
    new_phi = phi.copy()
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            laplacian = (
                phi[i+1, j] + phi[i-1, j] + phi[i, j+1] + phi[i, j-1] - 4 * phi[i, j]
            )
            force = -np.sign(phi[i, j]) * lambda_fixed * n_fixed * abs(phi[i, j])**(n_fixed - 1)
            damping = damping_left if i < Nx // 2 else damping_right
            acceleration = laplacian + force
            velocity[i, j] = damping * (velocity[i, j] + dt * acceleration)
            new_phi[i, j] += velocity[i, j]
    phi = new_phi.copy()

# Phase 2: Inject a traveling wave as perturbation (Goldstone excitation)
perturb_amplitude = 0.02
wavelength = 10  # ← adjust this to modulate the mode frequency
for i in range(Nx):
    phi[i, Ny//2] += perturb_amplitude * np.sin(2 * np.pi * i / wavelength)

# Phase 3: Evolve and track center-line oscillations over time
ripples = []
timesteps_post = 100
for t in range(timesteps_post):
    new_phi = phi.copy()
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            laplacian = (
                phi[i+1, j] + phi[i-1, j] + phi[i, j+1] + phi[i, j-1] - 4 * phi[i, j]
            )
            force = -np.sign(phi[i, j]) * lambda_fixed * n_fixed * abs(phi[i, j])**(n_fixed - 1)
            velocity[i, j] = damping * (velocity[i, j] + dt * (laplacian + force))
            new_phi[i, j] += velocity[i, j]
    phi = new_phi.copy()
    ripples.append(phi[Nx//2, :].copy())

# Plot final ripple evolution
plt.figure(figsize=(8, 4), dpi=150)
plt.imshow(ripples, cmap='inferno', aspect='auto')
plt.title("Goldstone Mode Oscillations (Center Row Over Time)", fontsize=13)
plt.xlabel("Y Position")
plt.ylabel("Timestep")
plt.colorbar(label="Field Amplitude")
plt.tight_layout()
plt.show()
