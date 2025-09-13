# 7c_goldstone_analysis.py
# Goldstone Mode Full Field Evolution, Analysis, and Visualization

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.fft import fft, fftfreq

# ------------------------
# Phase 1: Initialize Field
# ------------------------

# Grid and model parameters
Nx, Ny = 100, 100
dt = 0.05
damping_left = 0.95
damping_right = 0.90
lambda_fixed = 1.5
n_fixed = 2.17
twist_amplitude = 0.3
injection_radius = 10.0
timesteps_symmetry = 100

# Initialize field and velocity arrays
phi = np.zeros((Nx, Ny))
velocity = np.zeros((Nx, Ny))

# Symmetric central twist injection
cx, cy = Nx // 2, Ny // 2
for i in range(Nx):
    for j in range(Ny):
        r2 = (i - cx)**2 + (j - cy)**2
        phi[i, j] += np.exp(-r2 / injection_radius) * twist_amplitude

# ------------------------
# Phase 2: Chiral Symmetry Breaking via Asymmetric Damping
# ------------------------

for t in range(timesteps_symmetry):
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

# ------------------------
# Phase 3: Inject Goldstone Perturbation
# ------------------------

perturb_amplitude = 0.02
wavelength = 10  # You can adjust this to change the ripple frequency
for i in range(Nx):
    phi[i, Ny//2] += perturb_amplitude * np.sin(2 * np.pi * i / wavelength)

# ------------------------
# Phase 4: Evolve Field and Track Ripples
# ------------------------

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
            damping = damping_left if i < Nx // 2 else damping_right
            acceleration = laplacian + force
            velocity[i, j] = damping * (velocity[i, j] + dt * acceleration)
            new_phi[i, j] += velocity[i, j]
    phi = new_phi.copy()
    ripples.append(phi[Nx//2, :].copy())

ripples = np.array(ripples)

# ------------------------
# Phase 5: Diagnostics & Plots
# ------------------------

# 1. 3D Surface Plot of Goldstone Ripples
x = np.linspace(0, Ny-1, Ny)
t = np.linspace(0, timesteps_post-1, timesteps_post)
X, T = np.meshgrid(x, t)

fig = plt.figure(figsize=(12, 7))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(T, X, ripples, cmap='viridis', edgecolor='none')

ax.set_title("Goldstone Mode Propagation — 3D Surface", fontsize=15)
ax.set_xlabel("Time Step", fontsize=12)
ax.set_ylabel("Y Position", fontsize=12)
ax.set_zlabel("Field Amplitude", fontsize=12)
fig.colorbar(surf, shrink=0.5, aspect=10, label='Amplitude')

ax.view_init(elev=30, azim=-60)
plt.tight_layout()
plt.show()

# ------------------------

# 2. Total Energy vs Time Plot
energy_over_time = []

for snap in ripples:
    grad_phi = np.gradient(snap)
    vel_sq = np.zeros_like(snap)  # (Approximate; could be improved if velocity field saved)
    energy_density = 0.5 * (vel_sq + grad_phi**2)
    total_energy = np.sum(energy_density)
    energy_over_time.append(total_energy)

plt.figure(figsize=(8,5))
plt.plot(range(len(energy_over_time)), energy_over_time, 'r-', linewidth=2)
plt.title("Total Goldstone Mode Energy vs. Time", fontsize=14)
plt.xlabel("Time Step", fontsize=12)
plt.ylabel("Total Energy", fontsize=12)
plt.grid(True)
plt.tight_layout()
plt.show()

# ------------------------

# 3. FFT Spectrum at Final Time
final_snapshot = ripples[-1, :]
fft_vals = np.abs(fft(final_snapshot))
freqs = fftfreq(Ny, d=1)

positive_mask = freqs > 0

plt.figure(figsize=(8,5))
plt.plot(freqs[positive_mask], fft_vals[positive_mask], 'b-', linewidth=2)
plt.title("Goldstone Mode Spectrum (k-space)", fontsize=14)
plt.xlabel("Wave Number (k)", fontsize=12)
plt.ylabel("Amplitude", fontsize=12)
plt.grid(True)
plt.tight_layout()
plt.show()
