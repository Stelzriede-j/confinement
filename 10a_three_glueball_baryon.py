# 10a_three_glueball_baryon.py
# Twist-Compression QCD Analog: Baryon Simulation with 3 Glueballs

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.ndimage import gaussian_filter
import pandas as pd

# Grid and time parameters
Nx, Ny = 200, 200
dt = 0.01
timesteps = 600
sigma = 5.0
reaction_strength = 0.05

# Field model constants
lambda_fixed = 1.5
n_fixed = 2.17
twist_amplitude = 0.9

# === Glueball Class with Diagnostics ===
class Glueball:
    def __init__(self, x, y, vx, vy, amplitude, spin=1, phase=0.0, label='G'):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.amplitude = amplitude
        self.spin = spin
        self.phase = phase
        self.label = label
        self.com_history = []
        self.energy_history = []

    def step(self, fx=0.0, fy=0.0):
        self.vx += fx * dt
        self.vy += fy * dt
        self.x += self.vx * dt
        self.y += self.vy * dt

    def apply_to_field(self, phi_real, phi_imag, mask):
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
                    mask[x, y] = True

    def compute_COM_energy(self, phi_real, phi_imag, mask):
        amplitude_sq = phi_real**2 + phi_imag**2
        mass = amplitude_sq[mask]
        X, Y = np.meshgrid(np.arange(Nx), np.arange(Ny), indexing='ij')
        if np.sum(mass) > 0:
            com_x = np.sum(X[mask] * mass) / np.sum(mass)
            com_y = np.sum(Y[mask] * mass) / np.sum(mass)
        else:
            com_x, com_y = self.x, self.y
        self.com_history.append((com_x, com_y))

        twist_energy = mass
        compression_energy = lambda_fixed * np.abs(np.sqrt(mass))**n_fixed
        potential_energy = np.sum(twist_energy + compression_energy)
        kinetic_energy = 0.5 * (self.vx**2 + self.vy**2)
        total_energy = potential_energy + kinetic_energy
        self.energy_history.append(total_energy)

# === Initialize 3 glueballs in triangular baryon layout (converging toward center) ===
radius = 15
center_x, center_y = Nx // 2, Ny // 2
angles = [0, 2*np.pi/3, 4*np.pi/3]
vel_magnitude = 8.0  # Adjust for convergence speed

glueballs = []

for i, theta in enumerate(angles):
    # Position at triangle vertex
    x = center_x + radius * np.cos(theta)
    y = center_y + radius * np.sin(theta)

    # Velocity aimed toward center
    vx = center_x - x
    vy = center_y - y
    norm = np.sqrt(vx**2 + vy**2)
    vx *= vel_magnitude / norm
    vy *= vel_magnitude / norm

    # Label, spin, and phase settings
    spin = [+1, +1, +1][i]
    phase = [0.0, 0.5, -0.5][i]
    label = f'G{i+1}'

    glueballs.append(Glueball(x, y, vx, vy, twist_amplitude, spin, phase, label))

# === Simulation Setup ===
phi_real_accum = np.zeros((Nx, Ny))
phi_imag_accum = np.zeros((Nx, Ny))
frames = []
diagnostics = []

# === Main Loop ===
for t in range(timesteps):
    phi_real = np.zeros((Nx, Ny))
    phi_imag = np.zeros((Nx, Ny))
    masks = [np.zeros((Nx, Ny), dtype=bool) for _ in glueballs]

    for i, gb in enumerate(glueballs):
        gb.apply_to_field(phi_real, phi_imag, masks[i])

    phi_real_accum = phi_real.copy()
    phi_imag_accum = phi_imag.copy()

    grad_x = (np.roll(phi_real_accum, -1, axis=0) - np.roll(phi_real_accum, 1, axis=0)) / 2
    grad_y = (np.roll(phi_real_accum, -1, axis=1) - np.roll(phi_real_accum, 1, axis=1)) / 2

    for i, gb in enumerate(glueballs):
        ix, iy = int(gb.x), int(gb.y)
        fx = -grad_x[ix, iy] * reaction_strength if 1 <= ix < Nx - 1 and 1 <= iy < Ny - 1 else 0.0
        fy = -grad_y[ix, iy] * reaction_strength if 1 <= ix < Nx - 1 and 1 <= iy < Ny - 1 else 0.0
        gb.step(fx, fy)
        gb.compute_COM_energy(phi_real, phi_imag, masks[i])

    # Save field frame for animation
    amplitude_field = np.sqrt(phi_real_accum**2 + phi_imag_accum**2)
    smoothed = gaussian_filter(amplitude_field, sigma=1.0)
    frames.append(smoothed.copy())

    # Track triangle side lengths
    c1 = glueballs[0].com_history[-1]
    c2 = glueballs[1].com_history[-1]
    c3 = glueballs[2].com_history[-1]
    d12 = np.linalg.norm(np.array(c1) - np.array(c2))
    d23 = np.linalg.norm(np.array(c2) - np.array(c3))
    d31 = np.linalg.norm(np.array(c3) - np.array(c1))

    diagnostics.append({
        't': t,
        'G1_energy': glueballs[0].energy_history[-1],
        'G2_energy': glueballs[1].energy_history[-1],
        'G3_energy': glueballs[2].energy_history[-1],
        'd12': d12,
        'd23': d23,
        'd31': d31
    })

# === Export Diagnostics ===
df = pd.DataFrame(diagnostics)
df.to_csv("three_glueball_diagnostics.csv", index=False)
print("\n📊 Sample diagnostics:")
print(df.tail(12).to_string(index=False))

# === Plot Diagnostics ===
fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
axs[0].plot(df['t'], df['G1_energy'], label='G1')
axs[0].plot(df['t'], df['G2_energy'], label='G2')
axs[0].plot(df['t'], df['G3_energy'], label='G3')
axs[0].set_ylabel("Energy")
axs[0].legend()
axs[0].grid(True)

axs[1].plot(df['t'], df['d12'], label='d12')
axs[1].plot(df['t'], df['d23'], label='d23')
axs[1].plot(df['t'], df['d31'], label='d31')
axs[1].set_ylabel("Distance")
axs[1].set_xlabel("Timestep")
axs[1].legend()
axs[1].grid(True)

plt.tight_layout()
plt.show()

# === Animate ===
fig, ax = plt.subplots(figsize=(6, 6))
im = ax.imshow(frames[0], cmap='inferno', origin='lower')
ax.axis('off')
ax.set_title("3-Glueball Baryon Confinement Simulation")

def update(frame):
    im.set_array(frame)
    return [im]

ani = animation.FuncAnimation(fig, update, frames=frames, interval=30, blit=True)
ani.save("three_glueball_baryon.mp4", fps=30, dpi=150)
plt.show()
