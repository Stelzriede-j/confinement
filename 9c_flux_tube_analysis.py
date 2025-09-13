
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.ndimage import gaussian_filter
import pandas as pd

# Grid and field parameters
Nx, Ny = 200, 200
dt = 0.01
timesteps = 600
twist_amplitude = 0.9
sigma = 5.0
reaction_strength = 0.05
lambda_fixed = 1.5
n_fixed = 2.17
snapshot_times = [50, 55, 60, 65, 75, 80, 85, 90, 95, 100, 105, 110, 115, 125, 130]

class Glueball:
    def __init__(self, x, y, vx, vy, amplitude, spin=1, phase=0.0):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.amplitude = amplitude
        self.spin = spin
        self.phase = phase

    def step(self, fx=0.0, fy=0.0):
        self.vx += fx * dt
        self.vy += fy * dt
        self.x += self.vx * dt
        self.y += self.vy * dt

    def apply_to_field(self, phi_real, phi_imag):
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

glueballs = [
    Glueball(x=80, y=Ny // 2 + 3, vx=+12.0, vy=0.0, amplitude=twist_amplitude, spin=+1),
    Glueball(x=110, y=Ny // 2 - 3, vx=-12.0, vy=0.0, amplitude=twist_amplitude, spin=-1)
]

frames = []
phi_real_accum = np.zeros((Nx, Ny))
phi_imag_accum = np.zeros((Nx, Ny))
diagnostics = []

for t in range(timesteps):
    phi_real = np.zeros((Nx, Ny))
    phi_imag = np.zeros((Nx, Ny))

    for gb in glueballs:
        gb.apply_to_field(phi_real, phi_imag)

    phi_real_accum += phi_real
    phi_imag_accum += phi_imag

    grad_x = (np.roll(phi_real_accum, -1, axis=0) - np.roll(phi_real_accum, 1, axis=0)) / 2
    grad_y = (np.roll(phi_real_accum, -1, axis=1) - np.roll(phi_real_accum, 1, axis=1)) / 2

    for gb in glueballs:
        ix, iy = int(gb.x), int(gb.y)
        if 1 <= ix < Nx - 1 and 1 <= iy < Ny - 1:
            fx = -grad_x[ix, iy] * reaction_strength
            fy = -grad_y[ix, iy] * reaction_strength
        else:
            fx = fy = 0.0
        gb.step(fx, fy)

    amplitude_field = np.sqrt(phi_real_accum**2 + phi_imag_accum**2)
    smoothed = gaussian_filter(amplitude_field, sigma=1.0)
    frames.append(smoothed.copy())

    if t in snapshot_times:
        plt.imsave(f"tube_snapshot_{t}.png", smoothed, cmap="inferno")
        print(f"[✔] Saved: tube_snapshot_{t}.png")

    cx, cy = Nx // 2, Ny // 2
    region = smoothed[cx-2:cx+3, cy-2:cy+3]
    tension = np.mean(region)

    dx = glueballs[0].x - glueballs[1].x
    dy = glueballs[0].y - glueballs[1].y
    distance = np.sqrt(dx**2 + dy**2)

    diagnostics.append({
        "timestep": t,
        "midpoint_tension": tension,
        "glueball_distance": distance
    })

df = pd.DataFrame(diagnostics)
df.to_csv("flux_tube_diagnostics.csv", index=False)
print("[✔] Diagnostics saved to 'flux_tube_diagnostics.csv'")
