
import numpy as np
import matplotlib.pyplot as plt

# Parameters
N = 3                 # SU(N) group
L = 6                 # lattice size
beta = 2.2            # gauge coupling
lam = 0.5             # twist-compression strength
n_exp = 2.0           # compression exponent
sweeps = 200          # number of Monte Carlo sweeps
seed = 42
np.random.seed(seed)

# Random SU(N) generator using QR decomposition
def random_su_n_matrix(N):
    Z = np.random.randn(N, N) + 1j * np.random.randn(N, N)
    Q, R = np.linalg.qr(Z)
    d = np.diag(R)
    Q *= d / np.abs(d)
    det = np.linalg.det(Q)
    return Q / det**(1/N)

# Plaquette computation
def compute_plaquette(U, x, y, mu, nu):
    Lx = Ly = L
    xp, yp = (x + 1) % Lx, (y + 1) % Ly
    U1 = U[x, y, mu]
    U2 = U[(x + (mu == 0)) % L, (y + (mu == 1)) % L, nu]
    U3 = np.conj(U[(x + (nu == 0)) % L, (y + (nu == 1)) % L, mu].T)
    U4 = np.conj(U[x, y, nu].T)
    return U1 @ U2 @ U3 @ U4

# Local action change ΔS
def local_action_change(U, x, y, mu, U_new, beta, lam, n):
    delta_S = 0.0
    for nu in [0, 1]:
        if nu == mu:
            continue
        P_old = compute_plaquette(U, x, y, mu, nu)
        S_old = beta * np.real(np.trace(np.eye(N) - P_old))
        C_old = lam * (np.real(np.trace(np.eye(N) - P_old)))**(n/2)

        U_old = U[x, y, mu]
        U[x, y, mu] = U_new
        P_new = compute_plaquette(U, x, y, mu, nu)
        S_new = beta * np.real(np.trace(np.eye(N) - P_new))
        C_new = lam * (np.real(np.trace(np.eye(N) - P_new)))**(n/2)

        U[x, y, mu] = U_old
        delta_S += (S_new + C_new) - (S_old + C_old)
    return delta_S

# Metropolis update
def metropolis_update(U, beta, lam, n):
    for x in range(L):
        for y in range(L):
            for mu in range(2):
                U_old = U[x, y, mu]
                H = random_su_n_matrix(N)
                U_new = H @ U_old
                dS = local_action_change(U, x, y, mu, U_new, beta, lam, n)
                if np.random.rand() < np.exp(-dS):
                    U[x, y, mu] = U_new

# Initialization
U = np.zeros((L, L, 2), dtype=np.object_)
for x in range(L):
    for y in range(L):
        for mu in range(2):
            U[x, y, mu] = random_su_n_matrix(N)

# Energy tracker
energy_trace = []

# Monte Carlo loop
for sweep in range(sweeps):
    metropolis_update(U, beta, lam, n_exp)
    E_total = 0
    for x in range(L):
        for y in range(L):
            for mu in range(2):
                for nu in range(2):
                    if nu == mu:
                        continue
                    P = compute_plaquette(U, x, y, mu, nu)
                    E_wilson = np.real(np.trace(np.eye(N) - P))
                    E_compress = (np.real(np.trace(np.eye(N) - P)))**(n_exp/2)
                    E_total += beta * E_wilson + lam * E_compress
    energy_trace.append(E_total / (L * L))

# Plot energy trace
plt.plot(energy_trace, label='Total Action')
plt.xlabel("Sweep")
plt.ylabel("Avg. Action per Site")
plt.title("SU(N) Twist Compression Lattice Evolution")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("twist_compression_evolution.png", dpi=150)
plt.show()
