#!/usr/bin/env python3
import math
import cmath
import numpy as np
import matplotlib.pyplot as plt

def cal_h(kx, ky, kz):
    """
    Compute the 8x8 Hamiltonian eigenvalues for a given k = (kx,ky,kz)
    based on an 8-band tight-binding model (Diamond Si).
    Atom1 (s,px,py,pz) x Atom2 (s,px,py,pz)
    """

    es = 0.0    # 0.0
    ep = 7.2    # 7.2
    tss = -8.13 # -8.13 
    tsp = 5.88  # 5.88
    tpp1 = 1.71 # 1.71
    tpp2 = 7.51 # 7.51


    # Define the nearest neighbors from the origin atom (0,0,0)
    tau1 = (1/4,  1/4,  1/4)
    tau2 = (1/4, -1/4, -1/4)
    tau3 = (-1/4, 1/4, -1/4)
    tau4 = (-1/4,-1/4,  1/4)

    # Compute the phase factors using these tau
    ph1 = cmath.exp(1j * (kx*tau1[0] + ky*tau1[1] + kz*tau1[2]))
    ph2 = cmath.exp(1j * (kx*tau2[0] + ky*tau2[1] + kz*tau2[2]))
    ph3 = cmath.exp(1j * (kx*tau3[0] + ky*tau3[1] + kz*tau3[2]))
    ph4 = cmath.exp(1j * (kx*tau4[0] + ky*tau4[1] + kz*tau4[2]))


    g0 = (ph1 + ph2 + ph3 + ph4) / 4.0
    g1 = (ph1 + ph2 - ph3 - ph4) / 4.0
    g2 = (ph1 - ph2 + ph3 - ph4) / 4.0
    g3 = (ph1 - ph2 - ph3 + ph4) / 4.0

    H = np.zeros((8, 8), dtype=complex)
    # Set on-site energies
    H[0, 0] = es
    H[1, 1] = ep
    H[2, 2] = ep
    H[3, 3] = ep
    H[4, 4] = es
    H[5, 5] = ep
    H[6, 6] = ep
    H[7, 7] = ep

    # Off-diagonal matrix elements
    H[0, 4] = g0 * tss
    H[0, 5] = g1 * tsp
    H[0, 6] = g2 * tsp
    H[0, 7] = g3 * tsp
    H[1, 4] = -g1 * tsp
    H[1, 5] = g0 * tpp1
    H[1, 6] = g3 * tpp2
    H[1, 7] = g2 * tpp2
    H[2, 4] = -g2 * tsp
    H[2, 5] = g3 * tpp2
    H[2, 6] = g0 * tpp1
    H[2, 7] = g1 * tpp2
    H[3, 4] = -g3 * tsp
    H[3, 5] = g2 * tpp2
    H[3, 6] = g1 * tpp2
    H[3, 7] = g0 * tpp1

    # Enforce Hermiticity: lower block is the conjugate transpose of the upper block
    H[4:8, 0:4] = H[0:4, 4:8].conjugate().T

    return np.linalg.eigh(H)

def generate_k_path_custom(kpoints):
    """
    Generate a k-path from a list of high-symmetry points with associated segment point counts.
    Each entry in kpoints is a tuple: (k_point, n_points) where k_point is a numpy array of shape (3,)
    and n_points indicates the number of interpolation points from this point to the next.
    
    Returns:
      k_path: (N x 3) array of k-points along the path.
      tick_positions: list of cumulative distances corresponding to the high-symmetry points.
    """
    k_path = []
    tick_positions = []
    cum_dist = 0.0
    
    # Start with the first high-symmetry point
    first_point = np.array(kpoints[0][0], dtype=np.float64)
    k_path.append(first_point)
    tick_positions.append(0.0)
    
    # Loop over segments
    for i in range(len(kpoints) - 1):
        start = np.array(kpoints[i][0], dtype=np.float64)
        end   = np.array(kpoints[i+1][0], dtype=np.float64)
        n_points = int(kpoints[i][1])
        # Interpolate points (excluding the endpoint)
        for t in np.linspace(0, 1, n_points, endpoint=False):
            k = (1 - t) * start + t * end
            dk = np.linalg.norm(k - k_path[-1])
            cum_dist += dk
            k_path.append(k)
        # Add the endpoint
        dk = np.linalg.norm(end - k_path[-1])
        cum_dist += dk
        k_path.append(end)
        tick_positions.append(cum_dist)
    return np.array(k_path), tick_positions

def main():
    # Define high-symmetry points in the requested format:
    L     = np.array([np.pi,np.pi,np.pi])
    Gamma1 = np.array([0.0, 0.0, 0.0])
    X     = np.array([0,0,2*np.pi])
    
    # Define the k-path: L -> Gamma -> X
    kpoints = [
        (L, 40),
        (Gamma1, 60),
        (X, 40),
    ]
    labels = ["L", "$\Gamma$", "X"]


    # Generate the k-path and tick positions
    k_path, tick_positions = generate_k_path_custom(kpoints)

    # Compute eigenvalues for each k-point along the path
    all_eigvals = []
    for k in k_path:
        eigvals, _ = cal_h(k[0], k[1], k[2])
        # Sort eigenvalues and take their real parts (Hamiltonian is Hermitian)
        all_eigvals.append(np.sort(eigvals.real))
    all_eigvals = np.array(all_eigvals)  # shape: (n_k, 8)

    # Compute cumulative k-path distance for plotting
    dist = [0.0]
    for i in range(1, len(k_path)):
        dk = np.linalg.norm(k_path[i] - k_path[i-1])
        dist.append(dist[-1] + dk)
    dist = np.array(dist)

    # Plot the band structure along the k-path
    plt.figure(figsize=(4, 6))
    for band in range(8):
        plt.plot(dist, all_eigvals[:, band], 'b-', marker='o', markersize=2,
                 )
    plt.xlabel("k-path")
    plt.ylabel("Energy (eV)")
    plt.title("Band Structure along FCC k-point line")
    plt.grid(True)
    plt.legend()
    # Set x-axis ticks at the high-symmetry points with their labels.
    plt.xticks(tick_positions, labels)
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()

