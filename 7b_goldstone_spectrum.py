# 7b_goldstone_spectrum.py
# Constructive QCD Analog: Goldstone Mode Spectrum via Wavelength Sweep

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
timesteps_symmetry = 100
timesteps_osc = 100
perturb_amplitude = 0.02
wavelengths = np.arange(3, 30, 2)

mode_max = []
mode_min = []

# Helper: 2D Laplacian operator
def laplacian(f):
    return (
        np.roll(f, 1, axis=0) + np.roll(f, -1, axis=0) +
        np.roll(f, 1, axis=1) + np.roll(f, -1, axis=1) - 4 * f
    )

for wl in wavelengths:
    phi = np.zeros((Nx, Ny))
    velocity = np.zeros((Nx, Ny))

    # Inject symmetric twist seed
    x = np.arange(Nx).reshape(-1, 1)
    y = np.arange(Ny).reshape(1, -1)
    r2 = (x - Nx//2)**2 + (y - Ny//2)**2
    phi += np.exp(-r2 / injection_radius) * twist_amplitude

    # Phase 1: break chiral symmetry with damping asymmetry
    for t in range(timesteps_symmetry):
        lap = laplacian(phi)
        force = -np.sign(phi) * lambda_fixed * n_fixed * np.abs(phi)**(n_fixed - 1)
        acc = lap + force

        damping = np.where(np.arange(Nx).reshape(-1, 1) < Nx//2, damping_left, damping_right)
        velocity = damping * (velocity + dt * acc)
        phi += velocity

    # Phase 2: inject Goldstone mode via sinusoidal center-row ripple
    for i in range(Nx):
        phi[i, Ny//2] += perturb_amplitude * np.sin(2 * np.pi * i / wl)

    # Phase 3: evolve and track amplitude survival
    max_trace, min_trace = [], []
    for t in range(timesteps_osc):
        lap = laplacian(phi)
        force = -np.sign(phi) * lambda_fixed * n_fixed * np.abs(phi)**(n_fixed - 1)
        acc = lap + force
        velocity = damping * (velocity + dt * acc)
        phi += velocity

        center_row = phi[Nx//2, :]
        max_trace.append(np.max(center_row))
        min_trace.append(np.min(center_row))

    mode_max.append(np.max(max_trace))
    mode_min.append(np.min(min_trace))

# Plot resulting massless Goldstone spectrum
plt.figure(figsize=(10, 5), dpi=150)
plt.plot(wavelengths, mode_max, 'o-', label='Max Amplitude')
plt.plot(wavelengths, mode_min, 'o-', label='Min Amplitude')
plt.axhline(0, color='gray', linestyle='--')
plt.title("Goldstone Mode Spectrum — Amplitude vs. Wavelength", fontsize=14)
plt.xlabel("Wavelength (λ)", fontsize=12)
plt.ylabel("Oscillation Amplitude", fontsize=12)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
