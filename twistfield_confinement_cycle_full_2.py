
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.ndimage import gaussian_filter
import pandas as pd

# Grid and simulation settings
Nx, Ny = 200, 200
dt = 0.01
timesteps = 600
twist_amplitude = 0.0
sigma = 5.0
reaction_strength = 0.05
lambda_fixed = 0
n_fixed = 2.17
snapshot_times = [90, 100, 110]

class Glueball:
    def __init__(self, x, y, vx, vy, amplitude, spin=1, phase=0.0):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.amplitude = amplitude
        self.spin = spin
        self.phase = phase
        self.com_history = []
        self.energy_history = []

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

    def compute_COM_and_energy(self, phi_real, phi_imag, mask):
        amplitude_sq = phi_real**2 + phi_imag**2
        mass = amplitude_sq[mask]

        # Grid coordinates (masked)
        X, Y = np.meshgrid(np.arange(Nx), np.arange(Ny), indexing='ij')
        X_masked = X[mask]
        Y_masked = Y[mask]

        # Compute center of mass
        if np.sum(mass) > 0:
            com_x = np.sum(X_masked * mass) / np.sum(mass)
            com_y = np.sum(Y_masked * mass) / np.sum(mass)
        else:
            com_x, com_y = self.x, self.y  # fallback to current position

        self.com_history.append((com_x, com_y))

        # Compute energy (same masked region)
        twist_energy = mass
        compression_energy = lambda_fixed * np.abs(np.sqrt(mass))**n_fixed
        potential_energy = np.sum(twist_energy + compression_energy)
        kinetic_energy = 0.5 * (self.vx**2 + self.vy**2)
        total_energy = potential_energy + kinetic_energy
        self.energy_history.append(total_energy)


# Initialize glueballs
glueballs = [
    Glueball(x=80, y=Ny // 2 + 3, vx=+12.0, vy=0.0, amplitude=twist_amplitude, spin=+1),
    Glueball(x=110, y=Ny // 2 - 3, vx=-12.0, vy=0.0, amplitude=twist_amplitude, spin=-1)
]

# Simulation loop
frames = []
phi_real_accum = np.zeros((Nx, Ny))
phi_imag_accum = np.zeros((Nx, Ny))
diagnostics = []
masks = [np.zeros((Nx, Ny), dtype=bool) for _ in glueballs]

for t in range(timesteps):
    phi_real = np.zeros((Nx, Ny))
    phi_imag = np.zeros((Nx, Ny))

    for i, gb in enumerate(glueballs):
        gb.apply_to_field(phi_real, phi_imag)
        # Reset and populate glueball-specific mask
        masks[i][:] = False
        ix, iy = int(gb.x), int(gb.y)
        for dx in range(-3 * int(sigma), 3 * int(sigma)):
            for dy in range(-3 * int(sigma), 3 * int(sigma)):
                x = ix + dx
                y = iy + dy
                if 0 <= x < Nx and 0 <= y < Ny:
                    masks[i][x, y] = True


    #phi_real_accum += phi_real
    #phi_imag_accum += phi_imag

    # Disable field memory accumulation
    phi_real_accum = phi_real.copy()
    phi_imag_accum = phi_imag.copy()

    grad_x = (np.roll(phi_real_accum, -1, axis=0) - np.roll(phi_real_accum, 1, axis=0)) / 2
    grad_y = (np.roll(phi_real_accum, -1, axis=1) - np.roll(phi_real_accum, 1, axis=1)) / 2

    for i, gb in enumerate(glueballs):
        ix, iy = int(gb.x), int(gb.y)
        fx = -grad_x[ix, iy] * reaction_strength if 1 <= ix < Nx-1 and 1 <= iy < Ny-1 else 0.0
        fy = -grad_y[ix, iy] * reaction_strength if 1 <= ix < Nx-1 and 1 <= iy < Ny-1 else 0.0
        gb.step(fx, fy)
        gb.compute_COM_and_energy(phi_real, phi_imag, masks[i])

    amplitude_field = np.sqrt(phi_real_accum**2 + phi_imag_accum**2)
    smoothed = gaussian_filter(amplitude_field, sigma=1.0)
    frames.append(smoothed.copy())

    if t in snapshot_times:
        plt.imsave(f"tube_snapshot_{t}.png", smoothed, cmap="inferno")

    cx, cy = Nx // 2, Ny // 2
    region = smoothed[cx-2:cx+3, cy-2:cy+3]
    tension = np.mean(region)

    c1x, c1y = glueballs[0].com_history[-1]
    c2x, c2y = glueballs[1].com_history[-1]
    dx = c1x - c2x
    dy = c1y - c2y
    distance = np.sqrt(dx**2 + dy**2)

    diagnostics.append({
        "timestep": t,
        "midpoint_tension": tension,
        "glueball_distance": distance,
        "COM_1_x": glueballs[0].com_history[-1][0],
        "COM_1_y": glueballs[0].com_history[-1][1],
        "COM_2_x": glueballs[1].com_history[-1][0],
        "COM_2_y": glueballs[1].com_history[-1][1],
        "Energy_1": glueballs[0].energy_history[-1],
        "Energy_2": glueballs[1].energy_history[-1],
    })


def run_confinement_sim(config):
    # Unpack config
    twist_amplitude = config["twist_amplitude"]
    vx1 = config["vx1"]
    vx2 = config["vx2"]
    spin1 = config["spin1"]
    spin2 = config["spin2"]

    # Re-initialize glueballs
    gb1 = Glueball(x=80, y=Ny // 2 + 3, vx=vx1, vy=0.0, amplitude=twist_amplitude, spin=spin1)
    gb2 = Glueball(x=110, y=Ny // 2 - 3, vx=vx2, vy=0.0, amplitude=twist_amplitude, spin=spin2)
    glueballs = [gb1, gb2]

    phi_real_accum = np.zeros((Nx, Ny))
    phi_imag_accum = np.zeros((Nx, Ny))
    midpoint_tension = 0.0

    for t in range(600):
        phi_real = np.zeros((Nx, Ny))
        phi_imag = np.zeros((Nx, Ny))

        for gb in glueballs:
            gb.apply_to_field(phi_real, phi_imag)

        phi_real_accum = phi_real.copy()
        phi_imag_accum = phi_imag.copy()

        grad_x = (np.roll(phi_real_accum, -1, axis=0) - np.roll(phi_real_accum, 1, axis=0)) / 2
        grad_y = (np.roll(phi_real_accum, -1, axis=1) - np.roll(phi_real_accum, 1, axis=1)) / 2

        for gb in glueballs:
            ix, iy = int(gb.x), int(gb.y)
            if 1 <= ix < Nx - 1 and 1 <= iy < Ny - 1:
                fx = -grad_x[ix, iy] * 0.05
                fy = -grad_y[ix, iy] * 0.05
            else:
                fx = fy = 0.0
            gb.step(fx=fx, fy=fy)

        amplitude_field = np.sqrt(phi_real_accum**2 + phi_imag_accum**2)
        cx, cy = Nx // 2, Ny // 2
        midpoint_tension = np.mean(amplitude_field[cx-2:cx+3, cy-2:cy+3])

    # Distance and energy diagnostics
    dx = gb1.x - gb2.x
    dy = gb1.y - gb2.y
    distance = np.sqrt(dx**2 + dy**2)

    energy = (
        0.5 * (gb1.vx**2 + gb1.vy**2 + gb2.vx**2 + gb2.vy**2)
    )

    return {
        "final_distance": distance,
        "final_tension": midpoint_tension,
        "final_energy": energy
    }


# Save diagnostics
df = pd.DataFrame(diagnostics)
df.to_csv("glueball_confinement_diagnostics.csv", index=False)

# Plot diagnostics
fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
fig.suptitle("Glueball Confinement Diagnostics", fontsize=14)

axs[0].plot(df["timestep"], df["glueball_distance"], label='Distance', color='orange')
axs[1].plot(df["timestep"], df["Energy_1"], label='Energy 1', color='blue')
axs[1].plot(df["timestep"], df["Energy_2"], label='Energy 2', color='green')
axs[2].plot(df["timestep"], df["midpoint_tension"], label='Midpoint Tension', color='red')

axs[0].set_ylabel("Distance")
axs[1].set_ylabel("Energy")
axs[2].set_ylabel("Tension")
axs[2].set_xlabel("Timestep")

for ax in axs: ax.legend(), ax.grid(True)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("glueball_confinement_diagnostics.png", dpi=150)

# Create and save animation
fig, ax = plt.subplots(figsize=(6, 6))
im = ax.imshow(frames[0], cmap='inferno', origin='lower')
ax.axis('off')
ax.set_title("TwistField Confinement Cycle (Animated)", fontsize=12)

def update(frame):
    im.set_array(frame)
    return [im]

ani = animation.FuncAnimation(fig, update, frames=frames, interval=30, blit=True)
ani.save("glueball_confinement_animation.mp4", fps=30, dpi=150)
plt.show()
