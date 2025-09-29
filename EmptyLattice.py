import numpy as np
import matplotlib.pyplot as plt

"""
This program plots the band structures 
for FCC, BCC, Hexagonal, and Simple Cubic lattices within the empty lattice approximation.
All lattice parameters are defined with a lattice constant a = 10 Bohr 
(and for the hexagonal lattice, c is set to 15 Bohr to maintain the ratio c/a = 1.5).
"""


# --- Helper Functions ---

def generate_G_vectors(b1, b2, b3, n_max):
    """
    Generate all G vectors using the reciprocal lattice basis vectors b1, b2, b3.
    Coefficients are taken from -n_max to n_max.
    """
    G_list = []
    for n1 in range(-n_max, n_max + 1):
        for n2 in range(-n_max, n_max + 1):
            for n3 in range(-n_max, n_max + 1):
                G = n1 * b1 + n2 * b2 + n3 * b3
                G_list.append(G)
    return np.array(G_list)

def path_interpolation(points, num_points):
    """
    Create a list of k-points by linearly interpolating between the provided high-symmetry points.
    Each point in 'points' should be a numpy array.
    """
    k_path = []
    for i in range(len(points) - 1):
        start = points[i]
        end = points[i + 1]
        for j in range(num_points):
            k_path.append(start + (end - start) * j / num_points)
    k_path.append(points[-1])
    return np.array(k_path)

def get_hs_distances(points):
    """
    Return a list of cumulative distances between the high-symmetry points.
    """
    hs_dists = [0]
    for i in range(1, len(points)):
        d = np.linalg.norm(points[i] - points[i - 1])
        hs_dists.append(hs_dists[-1] + d)
    return hs_dists

def empty_lattice_bands(k_point, Gs, num_bands):
    """
    For the given k-point, compute E = |k + G|^2 for all G vectors.
    Return the lowest 'num_bands' energies sorted in ascending order.
    """
    energies = np.sum((k_point + Gs) ** 2, axis=1)
    energies_sorted = np.sort(energies)
    return energies_sorted[:]*13.6058

def plot_band_structure(lattice_name, high_sym_points, high_sym_labels, b1, b2, b3,
                        n_max=2,interp_points=80):
    """
    Plot the empty lattice band structure for the given lattice.
    The reciprocal lattice vectors and high-symmetry points are used to generate the band structure.
    """
    # Generate reciprocal lattice G vectors
    Gs = generate_G_vectors(b1, b2, b3, n_max)

    # Create the k-path by interpolating between high-symmetry points
    k_path = path_interpolation(np.array(high_sym_points), interp_points)

    # Calculate band energies for each k-point along the path
    num_bands=n_max
    bands = []
    for k in k_path:
        energies = empty_lattice_bands(k, Gs, num_bands)
        bands.append(energies)
    bands = np.array(bands)  # shape: (num_k, num_bands)

    # Calculate the cumulative distance along the k-path for plotting
    dists = [0]
    for i in range(1, len(k_path)):
        dk = np.linalg.norm(k_path[i] - k_path[i - 1])
        dists.append(dists[-1] + dk)
    dists = np.array(dists)

    # Plot the band structure
    plt.figure(figsize=(8, 6))
    for band in range(num_bands):
        plt.plot(dists, bands[:, band], 'b-')

    # Draw vertical lines at high-symmetry points and add labels
    cum_dists = [0]
    for i in range(1, len(high_sym_points)):
        d = np.linalg.norm(high_sym_points[i] - high_sym_points[i - 1])
        cum_dists.append(cum_dists[-1] + d)

    for d in cum_dists:
        plt.axvline(x=d, color='k', linestyle='--', linewidth=1)
    plt.xticks(cum_dists, high_sym_labels)

    plt.xlabel('k-path')
    plt.ylabel('Energy (eV)')
    plt.title(f'Empty Lattice Bands: {lattice_name}')
    plt.tight_layout()
    plt.show()

# --- Plot Functions for Various Lattices ---

def plot_FCC(n_max=2):
    # FCC direct lattice primitive vectors
    a=10
    a1 = a*np.array([0, 0.5, 0.5])
    a2 = a*np.array([0.5, 0, 0.5])
    a3 = a*np.array([0.5, 0.5, 0])
    volume = np.dot(a1, np.cross(a2, a3))

    # Calculate reciprocal lattice vectors
    b1 = 2 * np.pi * np.cross(a2, a3) / volume
    b2 = 2 * np.pi * np.cross(a3, a1) / volume
    b3 = 2 * np.pi * np.cross(a1, a2) / volume

    # FCC high-symmetry points in reciprocal space (the reciprocal lattice of FCC is BCC)
    Gamma = np.array([0, 0, 0])
    X     = 0.5 * (b1 + b2)
    L     = 0.5 * (b1 + b2 + b3)
    W     = (1/4)*b1 + (3/4)*b2 + (1/2)*b3
    # Define the k-path: Gamma -> X -> W -> L -> Gamma
    high_sym_points = [Gamma, X, W, L, Gamma]
    high_sym_labels = ['Γ', 'X', 'W', 'L', 'Γ']

    plot_band_structure("FCC", high_sym_points, high_sym_labels, b1, b2, b3, n_max=n_max)

def plot_BCC(n_max=2):
    # BCC direct lattice primitive vectors
    a=10
    a1 = a*np.array([0.5, 0.5, -0.5])
    a2 = a*np.array([-0.5, 0.5, 0.5])
    a3 = a*np.array([0.5, -0.5, 0.5])
    volume = np.dot(a1, np.cross(a2, a3))

    # Calculate reciprocal lattice vectors
    b1 = 2 * np.pi * np.cross(a2, a3) / volume
    b2 = 2 * np.pi * np.cross(a3, a1) / volume
    b3 = 2 * np.pi * np.cross(a1, a2) / volume

    # BCC high-symmetry points in reciprocal space (the reciprocal lattice of BCC is FCC)
    Gamma = np.array([0, 0, 0])
    H     = 0.5 * (b1 + b2 + b3)
    N     = 0.5 * b1
    # Define the k-path: Gamma -> H -> N -> Gamma
    high_sym_points = [Gamma, N, H, Gamma]
    high_sym_labels = ['Γ', 'N', 'H', 'Γ']

    plot_band_structure("BCC", high_sym_points, high_sym_labels, b1, b2, b3, n_max=n_max)

def plot_Hexagonal(n_max=2):
    # Hexagonal lattice direct lattice primitive vectors
    a = 10.0
    c = 15.0
    a1 = np.array([a, 0, 0])
    a2 = np.array([0.5 * a, 0.5 * np.sqrt(3) * a, 0])
    a3 = np.array([0, 0, c])
    volume = np.dot(a1, np.cross(a2, a3))

    # Calculate reciprocal lattice vectors
    b1 = 2 * np.pi * np.cross(a2, a3) / volume
    b2 = 2 * np.pi * np.cross(a3, a1) / volume
    b3 = 2 * np.pi * np.cross(a1, a2) / volume

    # High-symmetry points in reciprocal space for the hexagonal lattice (example settings)
    Gamma = np.array([0, 0, 0])
    M     = 0.5 * b1
    K     = (b1 + 2 * b2) / 3
    A     = 0.5*b3
    # Define the k-path: Γ -> M -> K -> A -> Γ
    high_sym_points = [Gamma, M, K, A, Gamma]
    high_sym_labels = ['Γ', 'M', 'K', 'A', 'Γ']

    plot_band_structure("Hexagonal", high_sym_points, high_sym_labels, b1, b2, b3, n_max=n_max)

def plot_SimpleCubic(n_max=2):
    # Simple cubic direct lattice primitive vectors 
    a=10
    a1 = a*np.array([1, 0, 0])
    a2 = a*np.array([0, 1, 0])
    a3 = a*np.array([0, 0, 1])
    volume = np.dot(a1, np.cross(a2, a3))  


    b1 = 2 * np.pi * np.cross(a2, a3) / volume
    b2 = 2 * np.pi * np.cross(a3, a1) / volume
    b3 = 2 * np.pi * np.cross(a1, a2) / volume

    # Define high-symmetry points in reciprocal space
    Gamma = np.array([0, 0, 0])
    X = 0.5 * b1            # (π, 0, 0)
    M = 0.5 * (b1 + b2)     # (π, π, 0)
    R = 0.5 * (b1 + b2 + b3) # (π, π, π)

    # Define the k-path: Gamma -> X -> M -> R -> Gamma
    high_sym_points = [Gamma, X, M, R, Gamma]
    high_sym_labels = ['Γ', 'X', 'M', 'R', 'Γ']

    plot_band_structure("Simple Cubic", high_sym_points, high_sym_labels, b1, b2, b3, n_max=n_max)

# --- Main Execution ---

if __name__ == '__main__':
    # Prompt the user to enter n_max
    n_max_input = input("Enter max n vaule for  G = n1 * b1 + n2 * b2 + n3 * b3  (integer, e.g., 2): ")
    try:
        n_max = int(n_max_input)
    except ValueError:
        print("Invalid input. Using default n_max = 2.")
        n_max = 2

    # Plot the empty lattice band structures with the specified n_max
    plot_FCC(n_max)
    plot_BCC(n_max)
    plot_Hexagonal(n_max)
    plot_SimpleCubic(n_max)
