import numpy as np
import matplotlib.pyplot as plt

# =============================
# Parameter settings
# =============================
a = 2.0         # Lattice constant
b = 0.5        # Half-width of the rectangular potential (total width = 2b, with 2b < a)
N = 30          # Plane wave basis cutoff: m = -N, ..., N

#Strength of the potential (depth = -V0)
V0=2            # finit depth
#V0=0             # free electron

# =============================
# Select a eigenstate for plot  
# =============================

#--k point to be selected
#k_target = np.pi / a # Boundary point
k_target = 0   # Gamma point
#k_target = np.pi /(2*a) # middle point

#--Band index to be selected
#state_index = 0 # lowest band

state_index = 2 # second lowest band




# List of basis indices
m_list = np.arange(-N, N+1)
num_basis = len(m_list)

# Discretization of k in the Brillouin zone (here from -π/a to π/a)
num_k = 50
k_vals = np.linspace(-np.pi/a, np.pi/a, num_k)

# =============================
# Definition of the reciprocal lattice vectors: G_m = 2π m / a
# =============================
def G(m):
    return 2 * np.pi * m / a

# =============================
# Definition of the Fourier components of the rectangular potential
# (Within a unit cell of period a, the potential is a rectangular well centered at the origin,
#  with width 2b and depth -V0.)
#
# The Fourier expansion coefficient is given by
#   V(G) = (1/a)∫_{-a/2}^{a/2} V(x) exp(-iGx) dx
# For simplicity, we absorb the normalization constant so that:
#   V(G = 0) = -2 V0 b, and for G ≠ 0:
#       V(G) = -V0 * 2 sin(G b) / G.
#
# For basis indices m and m', with G = 2π(m' - m)/a, we have
#   V(G_{m'} - G_m) = -V0 * 2 sin(|m' - m| π b / a) / (|m' - m| π / a)
# (For m' = m, the limit gives -2V0 b.)
# =============================
def V_fourier(m_prime, m):
    diff = abs(m_prime - m)
    if diff < 1e-12:
        return -2 * V0 * b
    else:
        return -V0 * 2 * np.sin(diff * np.pi * b / a) / (diff * np.pi / a)

# =============================
# Solve the eigenvalue problem for each k value
# =============================
# Array to store the eigenvalues (energy bands) for each k
bands = np.zeros((num_k, num_basis))

# Loop over k values
for ik, k in enumerate(k_vals):
    # Construct the Hamiltonian matrix H_{m', m} = (|k+G_m|^2) δ_{m', m} + V(G_{m'}-G_m)
    H = np.zeros((num_basis, num_basis))
    for i, m_prime in enumerate(m_list):
        for j, m in enumerate(m_list):
            if i == j:
                # Diagonal term: kinetic energy and the self-term V(0)
                H[i, j] = (k + G(m))**2 + V_fourier(m, m)
            else:
                # Off-diagonal term: potential term
                H[i, j] = V_fourier(m_prime, m)

    # Solve the eigenvalue problem H c = ε c
    eigvals, eigvecs = np.linalg.eigh(H)
    # Save the eigenvalues (energy bands) for this k
    bands[ik, :] = eigvals

# =============================
# Plot the band structure
# =============================
plt.figure(figsize=(8, 6))
# Plot each band
for band in range(num_basis):
    plt.plot(k_vals, bands[:, band], 'b-', lw=1)

plt.xlabel(r'$k$')
plt.ylabel('Energy')
plt.title('Band Structure')
plt.grid(True)
plt.ylim(-10,40)
plt.xticks([-np.pi/a, 0, np.pi/a], [r'$-\pi/a$', r'$0$', r'$\pi/a$'])
plt.show()

# =============================
# Eigenvalue calculation at k = π/a (single calculation)
# =============================

# Construct the Hamiltonian H_{m', m} = (|k+G_m|^2) δ_{m', m} + V_fourier(m', m)
H = np.zeros((num_basis, num_basis))
for i, m_prime in enumerate(m_list):
    for j, m in enumerate(m_list):
        if i == j:
            H[i, j] = (k_target + G(m))**2 + V_fourier(m, m)
        else:
            H[i, j] = V_fourier(m_prime, m)

# Solve the eigenvalue problem
eigvals, eigvecs = np.linalg.eigh(H)

# Normalize the eigenvectors (np.linalg.eigh already returns normalized vectors,
# but we explicitly enforce normalization)
#for i in range(eigvecs.shape[1]):
#    eigvecs[:, i] = eigvecs[:, i] / np.linalg.norm(eigvecs[:, i])

# Select the eigenvector corresponding to the chosen state index
coeffs = eigvecs[:, state_index]

# =============================
# Reconstruct the wavefunction in real space
# ψ(x) = Σ_m c_m exp[i (k_target + G(m)) x]
# The unit cell is taken to be centered at the origin: [-a/2, a/2]
# =============================
num_x = 400
x_vals = np.linspace(-2*a, 2*a, num_x)
psi = np.zeros(num_x, dtype=complex)
for im, m in enumerate(m_list):
    psi += coeffs[im] * np.exp(1j * (k_target + G(m)) * x_vals)

# =============================
# Define the rectangular potential V_rect(x) in real space
# =============================
#def V_rect(x):
#    # For a numpy array x, return -V0 where |x| < b and 0 elsewhere
#    Vx = np.zeros_like(x)
#    Vx[np.abs(x) < b] = -V0
#    return Vx

def V_rect(x, a, b, V0):
    """
    Returns a periodic potential with period a.
    Within each period (centered at 0), V(x) = -V0 for |x_mod| < b and 0 otherwise.
    
    Parameters:
      x : numpy array of positions
      a : period of the potential
      b : half-width of the rectangular well (within one period)
      V0: depth of the well
      
    Returns:
      Vx: numpy array of the potential evaluated at positions x
    """
    # Map x into the interval [-a/2, a/2)
    x_mod = (x + a/2) % a - a/2
    Vx = np.zeros_like(x)
    Vx[np.abs(x_mod) < b] = -V0
    return Vx

Vx = V_rect(x_vals,a,b,V0)

# =============================
# Plot the results
# =============================
plt.figure(figsize=(10, 12))

# (1) Plot the real and imaginary parts of the wavefunction
plt.subplot(3, 1, 1)
plt.plot(x_vals, np.real(psi), 'r-', label='Real part')
plt.plot(x_vals, np.imag(psi), 'b--', label='Imaginary part')
plt.xlabel('x')
plt.ylabel(r'$\psi(x)$')
plt.title(f'Eigenstate Band {state_index} at k={k_target*(a/np.pi)} ($\pi$/a unit)')
plt.legend()
plt.grid(True)

# (2) Plot the probability density
plt.subplot(3, 1, 2)
plt.plot(x_vals, np.abs(psi)**2, 'k-', label=r'$|\psi(x)|^2$')
plt.xlabel('x')
plt.ylabel('Probability Density')
plt.title('Probability Density')
plt.legend()
plt.ylim(0, 3)
plt.grid(True)

# (3) Plot the rectangular potential
plt.subplot(3, 1, 3)
plt.plot(x_vals, Vx, 'm-', lw=2, label='Rectangular Potential')
plt.xlabel('x')
plt.ylabel('V(x)')
plt.title(r'Rectangular Potential: Width = $2b$, Depth = $-V_0$')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

