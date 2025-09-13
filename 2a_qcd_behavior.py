import numpy as np
import matplotlib.pyplot as plt

#~ QCD Test: Flux Tube and String Tension Simulation

# Simulation grid
Nx, Ny = 100, 100
dt = 0.05
damping = 0.95
lambda_fixed = 1.5
n_fixed = 2.17
twist_amplitude = 0.125
injection_radius = 10.0
timesteps = 100

# Distances to test between two twist seeds
separations = [10, 20, 30, 40, 50]
energies = []

# Test at each separation
for sep in separations:
    # Re-initialize twist field
    phi = np.zeros((Nx, Ny))
    velocity = np.zeros((Nx, Ny))

    # Define two symmetric centers, increasing separation
    center1 = (Nx // 2 - sep // 2, Ny // 2)
    center2 = (Nx // 2 + sep // 2, Ny // 2)

    # Inject twist once at t=0
    for cx, cy in [center1, center2]:
        for i in range(Nx):
            for j in range(Ny):
                r2 = (i - cx)**2 + (j - cy)**2
                phi[i, j] += np.exp(-r2 / injection_radius) * twist_amplitude

    # Evolve field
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

    # Energy in the region *between* the two centers
    x1, x2 = sorted([center1[0], center2[0]])
    band = phi[x1:x2+1, :]  # vertical band between centers
    E_twist = 0.5 * band**2
    E_comp = lambda_fixed * np.abs(band)**n_fixed
    E_total = np.sum(E_twist + E_comp)
    energies.append(E_total)

# Plot energy vs. separation
plt.figure(figsize=(8, 5))
plt.plot(separations, energies, 'o-', linewidth=2)
plt.title("QCD Analog Test: String Tension (Flux Tube Energy vs. Separation)", fontsize=13)
plt.xlabel("Separation Distance Between Twist Zones", fontsize=11)
plt.ylabel("Total Field Energy Between Zones", fontsize=11)
plt.grid(True)
plt.tight_layout()
plt.show()
