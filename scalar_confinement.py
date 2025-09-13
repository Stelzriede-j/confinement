# Minimal scalar "twist‑compression" confinement demo
#
# ▸ 2‑D complex field φ on an N×N periodic lattice
# ▸ Two “glueballs” modelled as Gaussian sources that
#   feel the self‑generated compression force  F = −∇(|φ|^n)
# ▸ Field memory kept and updated by a Laplacian‑diffusion step
# ▸ Diagnostics: blob distance, per‑blob compression energy,
#   midpoint tension, total (field+kinetic) energy.
#
# You can run this cell as‑is.  Tweak N, n_steps, lap_coef, etc.
# for smoother or faster runs.  Runtime on typical laptop: < 5 s.

import numpy as np
import matplotlib.pyplot as plt

# ---------------- user‑tweakable parameters ----------------
N          = 96          # lattice size  (NxN)
n_steps    = 500         # time steps
dt         = 0.05        # blob integrator step
dx         = 1.0         # lattice spacing
kappa      = 1.0         # nonlinear scale
lam        = 1.0         # λ in  (|φ|/κ)^n  potential
expo       = 2.5         # exponent n  (>2 gives super‑linear compression)
lap_coef   = 0.02        # Laplacian weight   (smaller = more stable)
decay      = 0.998       # mild damping to keep φ bounded (≈1)
blob_mass  = 20.0        # inertial mass of each blob
blob_sigma = 2.0         # width of Gaussian blob source
# -----------------------------------------------------------

# Pre‑compute Laplacian in Fourier space  (spectral method)
kx = 2*np.pi*np.fft.fftfreq(N, d=dx)
ky = kx.copy()
K2 = kx[:,None]**2 + ky[None,:]**2
lap_factor = 1 + lap_coef * (-K2)   # multiplicative factor in k‑space

def gaussian_blob(x0, y0, sigma):
    """Return a periodic Gaussian centred at (x0,y0)."""
    xs = np.arange(N)
    ys = xs.copy()
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    dx2 = np.minimum((X-x0)%N, (x0-X)%N)**2
    dy2 = np.minimum((Y-y0)%N, (y0-Y)%N)**2
    return np.exp(-(dx2+dy2)/(2*sigma**2))

# Initial blob positions & velocities
pos = np.array([[N*0.25, N*0.50],
                [N*0.75, N*0.50]], dtype=float)
vel = np.zeros_like(pos)

# Persistent complex field
phi = np.zeros((N, N), dtype=np.complex128)

# Diagnostics storage
dist_hist, E1_hist, E2_hist, tension, etot_hist = ([] for _ in range(5))

for _ in range(n_steps):
    # --- add moving Gaussian sources
    for p in pos:
        phi += gaussian_blob(*p, blob_sigma)

    # --- propagate field via Laplacian (diffusive wave step)
    phi_k = np.fft.fft2(phi)
    phi   = np.fft.ifft2(lap_factor * phi_k)
    phi  *= decay                        # weak damping

    # --- compute nonlinear compression potential & gradient
    absphi    = np.abs(phi)
    potential = lam * (absphi / kappa) ** expo   # V = λ|φ|^n
    # finite‑difference gradient  (central diff)
    grad_x = (np.roll(potential, -1, axis=0) - np.roll(potential, 1, axis=0)) / (2*dx)
    grad_y = (np.roll(potential, -1, axis=1) - np.roll(potential, 1, axis=1)) / (2*dx)

    # --- update blob velocities via compression force
    for i in range(2):
        w = gaussian_blob(*pos[i], blob_sigma)
        Fx = -np.sum(grad_x * w)
        Fy = -np.sum(grad_y * w)
        vel[i] += np.array([Fx, Fy]) * dt / blob_mass

    # --- Euler step for blob positions  (periodic BC)
    pos += vel * dt
    pos %= N

    # --- diagnostics
    # distance (shortest periodic)
    dx_vec = np.minimum((pos[0]-pos[1])%N, (pos[1]-pos[0])%N)
    dist   = np.linalg.norm(dx_vec)
    dist_hist.append(dist)

    # per‑blob compression energy
    w1 = gaussian_blob(*pos[0], blob_sigma)
    w2 = gaussian_blob(*pos[1], blob_sigma)
    E1_hist.append(np.sum(potential * w1))
    E2_hist.append(np.sum(potential * w2))

    # midpoint tension proxy
    mid   = (pos[0] + dx_vec/2) % N
    mx,my = int(mid[0])%N, int(mid[1])%N
    tension.append(absphi[mx,my])

    # total energy = field + kinetic
    field_E = np.sum(0.5*absphi**2 + potential)
    kinetic = 0.5*blob_mass * np.sum(vel**2)
    etot_hist.append(field_E + kinetic)

# ---------------- plots
fig, axs = plt.subplots(4, 1, figsize=(6, 8), sharex=True)
axs[0].plot(dist_hist, color="orange")
axs[0].set_ylabel("Distance")

axs[1].plot(E1_hist, label="E₁")
axs[1].plot(E2_hist, label="E₂", alpha=0.7)
axs[1].set_ylabel("Per‑blob E")
axs[1].legend()

axs[2].plot(tension, color="crimson")
axs[2].set_ylabel("Mid‑tube |φ|")

axs[3].plot(etot_hist, color="grey")
axs[3].set_ylabel("Total E")
axs[3].set_xlabel("Step")

fig.suptitle("Scalar twist‑compression confinement (field memory on)")
fig.tight_layout()
plt.show()
