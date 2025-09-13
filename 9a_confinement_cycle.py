
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.ndimage import gaussian_filter

# Grid and simulation settings
Nx, Ny = 250, 250
dt = 0.01
timesteps = 300
twist_amplitude = 0.9
sigma = 5.0
field_memory = True
reaction_strength = 0.05  # glueball acceleration in response to field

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

# Initialize glueballs with spin and phase
glueballs = [
    Glueball(x=80, y=Ny // 2 + 3, vx=+12.0, vy=0.0, amplitude=twist_amplitude, spin=+1, phase=0.0),
    Glueball(x=110, y=Ny // 2 - 3, vx=-12.0, vy=0.0, amplitude=twist_amplitude, spin=-1, phase=0.0)
]

# Simulation
frames = []
phi_real_accum = np.zeros((Nx, Ny))
phi_imag_accum = np.zeros((Nx, Ny))

for t in range(timesteps):
    phi_real = np.zeros((Nx, Ny))
    phi_imag = np.zeros((Nx, Ny))

    for gb in glueballs:
        gb.apply_to_field(phi_real, phi_imag)

    # Disable field memory accumulation
    phi_real_accum = phi_real.copy()
    phi_imag_accum = phi_imag.copy()

    # Compute force field from gradients of real component
    grad_x = (np.roll(phi_real_accum, -1, axis=0) - np.roll(phi_real_accum, 1, axis=0)) / 2
    grad_y = (np.roll(phi_real_accum, -1, axis=1) - np.roll(phi_real_accum, 1, axis=1)) / 2

    for gb in glueballs:
        ix, iy = int(gb.x), int(gb.y)
        if 1 <= ix < Nx - 1 and 1 <= iy < Ny - 1:
            fx = -grad_x[ix, iy] * reaction_strength
            fy = -grad_y[ix, iy] * reaction_strength
            gb.step(fx=fx, fy=fy)
        else:
            gb.step()

    amplitude_field = np.sqrt(phi_real_accum**2 + phi_imag_accum**2)
    smoothed = gaussian_filter(amplitude_field, sigma=1.0)
    frames.append(smoothed.copy())

# Animate
fig, ax = plt.subplots(figsize=(6, 6))
im = ax.imshow(frames[0], cmap='inferno', origin='lower')
ax.axis('off')
ax.set_title("Glueball Collider", fontsize=12)

def update(frame):
    im.set_array(frame)
    return [im]

ani = animation.FuncAnimation(fig, update, frames=frames, interval=30, blit=True)

# Save video
ani.save("glueball_teaser.mp4", fps=30, dpi=250, extra_args=['-vcodec', 'libx264'])
# Show Video
plt.show()
