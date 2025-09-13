# flux_tube_fragmentation.py
# QCD Analog: Simulating Flux Tube Fragmentation in a Twist-Compression Field

import numpy as np
import matplotlib.pyplot as plt

# Grid and field parameters
Nx, Ny = 100, 100
dt = 0.05
damping = 0.95
lambda_fixed = 1.5
n_fixed = 2.17
twist_amplitude = 0.5
injection_radius = 8.0
timesteps = 200

# Start with two twist zones close together, and slowly pull them apart
start_sep = 10
end_sep = 60
separation_schedule = np.linspace(start_sep, end_sep, timesteps)

# Initialize twist field and velocity field
phi = np.zeros((Nx, Ny))
velocity = np.zeros((Nx, Ny))

# Evolve the system with increasing separation
for t in range(timesteps):
    # Determine current horizontal separation
    sep = int(separation_schedule[t])
    cx1, cx2 = Nx // 2 - sep // 2, Nx // 2 + sep // 2
    cy = Ny // 2

    # Re-inject twist zones at new positions to simulate pulling
    for i in range(Nx):
        for j in range(Ny):
            r1 = (i - cx1)**2 + (j - cy)**2
            r2 = (i - cx2)**2 + (j - cy)**2
            phi[i, j] += 0.015 * np.exp(-r1 / injection_radius) * twist_amplitude
            phi[i, j] += 0.015 * np.exp(-r2 / injection_radius) * twist_amplitude

    # Update the twist field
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

# Plot the final state
plt.figure(figsize=(6, 6))
plt.imshow(phi, cmap='inferno', origin='lower')
plt.title("Flux Tube Fragmentation: Final Field Snapshot", fontsize=12)
plt.axis('off')
plt.colorbar(label='Twist Field Intensity')
plt.tight_layout()
plt.show()
