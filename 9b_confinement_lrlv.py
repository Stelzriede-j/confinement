# Improved version of COM + energy tracking:
# - Intensity-weighted COM
# - Includes kinetic + approximate field energy (phi² and compression)

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

# Grid settings
Nx, Ny = 200, 200
dt = 0.01
timesteps = 600
twist_amplitude = 0.9
sigma = 5.0
field_memory = False
reaction_strength = 0.05
lambda_fixed = 1.5
n_fixed = 2.17

class Glueball:
    def __init__(self, x, y, vx, vy, amplitude, spin=1, phase=0.0):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.amplitude = amplitude
        self.spin = spin
        self.phase = phase
        self.L_history = []
        self.A_history = []
        self.energy_history = []
        self.com_history = []

    def step(self, fx=0.0, fy=0.0):
        self.vx += fx * dt
        self.vy += fy * dt
        self.x += self.vx * dt
        self.y += self.vy * dt

    def apply_to_field(self, phi_real, phi_imag, region_mask):
        ix, iy = int(self.x), int(self.y)
        for dx in range(-3 * int(sigma), 3 * int(sigma)):
            for dy in range(-3 * int(sigma), 3 * int(sigma)):
                x = ix + dx
                y = iy + dy
                if 0 <= x < Nx and 0 <= y < Ny:
                    r2 = dx**2 + dy**2
                    envelope = self.amplitude * np.exp(-r2 / (2 * sigma**2))
                    theta = self.phase + self.spin * np.arctan2(dy, dx)
                    phi_real[x, y] += envelope * np.cos(theta)
                    phi_imag[x, y] += envelope * np.sin(theta)
                    region_mask[x, y] = True

    def compute_LRLV(self, fx, fy):
        r = np.array([self.x, self.y])
        v = np.array([self.vx, self.vy])
        F = np.array([fx, fy])
        L = r[0]*v[1] - r[1]*v[0]
        self.L_history.append(L)

        r_norm = np.linalg.norm(r)
        v_cross_L = np.array([-v[1]*L, v[0]*L])
        mu = np.linalg.norm(F)
        if r_norm != 0:
            A = v_cross_L - mu * (r / r_norm)
        else:
            A = np.zeros(2)
        self.A_history.append(A)

    def compute_energy_and_com(self, phi_real, phi_imag, mask):
        amplitude_sq = phi_real**2 + phi_imag**2
        twist_energy = amplitude_sq[mask]
        compression_energy = lambda_fixed * np.abs(np.sqrt(amplitude_sq[mask]))**n_fixed
        potential_energy = np.sum(twist_energy + compression_energy)
        kinetic_energy = 0.5 * (self.vx**2 + self.vy**2)
        total_energy = potential_energy + kinetic_energy
        self.energy_history.append(total_energy)

        # Intensity-weighted COM
        X, Y = np.meshgrid(np.arange(Nx), np.arange(Ny), indexing='ij')
        mass = amplitude_sq[mask]
        if np.sum(mass) > 0:
            com_x = np.sum(X[mask] * mass) / np.sum(mass)
            com_y = np.sum(Y[mask] * mass) / np.sum(mass)
        else:
            com_x, com_y = self.x, self.y
        self.com_history.append((com_x, com_y))

# Initialize glueballs
glueballs = [
    Glueball(x=60, y=Ny // 2 + 5, vx=+28.0, vy=0.0, amplitude=twist_amplitude, spin=+1),
    Glueball(x=140, y=Ny // 2 - 5, vx=-28.0, vy=0.0, amplitude=twist_amplitude, spin=-1)
]

# Run simulation and collect diagnostics
data_log = []

for t in range(timesteps):
    phi_real = np.zeros((Nx, Ny))
    phi_imag = np.zeros((Nx, Ny))
    masks = [np.zeros((Nx, Ny), dtype=bool) for _ in glueballs]

    for i, gb in enumerate(glueballs):
        gb.apply_to_field(phi_real, phi_imag, masks[i])

    grad_x = (np.roll(phi_real, -1, axis=0) - np.roll(phi_real, 1, axis=0)) / 2
    grad_y = (np.roll(phi_real, -1, axis=1) - np.roll(phi_real, 1, axis=1)) / 2

    timestep_data = {"t": t}

    for i, gb in enumerate(glueballs):
        ix, iy = int(gb.x), int(gb.y)
        if 1 <= ix < Nx - 1 and 1 <= iy < Ny - 1:
            fx = -grad_x[ix, iy] * reaction_strength
            fy = -grad_y[ix, iy] * reaction_strength
        else:
            fx = fy = 0.0

        gb.compute_LRLV(fx, fy)
        gb.compute_energy_and_com(phi_real, phi_imag, masks[i])
        gb.step(fx, fy)

        # Log diagnostics
        cx, cy = gb.com_history[-1]
        timestep_data[f"COM_{i+1}_x"] = cx
        timestep_data[f"COM_{i+1}_y"] = cy
        timestep_data[f"Energy_{i+1}"] = gb.energy_history[-1]
        timestep_data[f"L_{i+1}"] = gb.L_history[-1]

    # Compute inter-glueball distance
    c1x, c1y = glueballs[0].com_history[-1]
    c2x, c2y = glueballs[1].com_history[-1]
    dx = c1x - c2x
    dy = c1y - c2y
    distance = np.sqrt(dx**2 + dy**2)
    timestep_data["Distance"] = distance

    data_log.append(timestep_data)

# Present updated diagnostics
# Convert to DataFrame
df = pd.DataFrame(data_log)

# Show summary in terminal (first 20 rows)
#print("\n=== GLUEBALL DIAGNOSTICS SNAPSHOT ===")
#print(df.head(20).to_string(index=False))

# Save diagnostics to CSV
df.to_csv("glueball_diagnostics.csv", index=False)
print("\n[✔] Full diagnostic log saved as 'glueball_diagnostics.csv'")

# Show quick preview in terminal
print("\n=== GLUEBALL DIAGNOSTICS SNAPSHOT ===")
print(df[["t", "Distance", "Energy_1", "Energy_2", "L_1", "L_2"]].tail(10).to_string(index=False))

# Plot diagnostics
import matplotlib.pyplot as plt

fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
fig.suptitle("Glueball Diagnostics", fontsize=14)

# Plot 1: Distance over time
axs[0].plot(df["t"], df["Distance"], color='darkorange', label='Distance')
axs[0].set_ylabel("Distance")
axs[0].legend()

# Plot 2: Energy over time
axs[1].plot(df["t"], df["Energy_1"], label='Energy 1', color='blue')
axs[1].plot(df["t"], df["Energy_2"], label='Energy 2', color='green')
axs[1].set_ylabel("Energy")
axs[1].legend()

# Plot 3: Angular momentum over time
axs[2].plot(df["t"], df["L_1"], label='L 1', color='red')
axs[2].plot(df["t"], df["L_2"], label='L 2', color='purple')
axs[2].set_ylabel("Angular Momentum")
axs[2].set_xlabel("Timestep")
axs[2].legend()

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

