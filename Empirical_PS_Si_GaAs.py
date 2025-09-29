#!/usr/bin/env python3
import numpy as np
import math
import matplotlib.pyplot as plt
from scipy.linalg import eigh

def main():
    """
    Band structure of semiconductors in the zincblende/diamond structure,
    following Cohen and Bergstresser, PRB 141, 789 (1966).

    Units: hbar^2/2m = 1
    The Hamiltonian is constructed on a plane-wave basis set.
    """
    # ------------------------------
    # Read input parameters
    # ------------------------------
    print("\n !  set input parameter  !\n ")
    system = int(input("Si:0 or GaAs:1 > "))

    try:
        ecut = float(input("Cutoff for plane waves: ecut (Ry) > "))
    except Exception as e:
        raise ValueError("Invalid cutoff input") from e
    if ecut <= 0.0:
        raise ValueError("wrong cutoff")

    # Read k-vector: provide start, end, and the number of k-points in one line.
    try:
        line = input("Enter start k-vector, end k-vector and number of k-points (e.g., '0 0 0 0 0 1 50'): ")
        parts = line.split()
        if len(parts) < 7:
            raise ValueError("Not enough components. Required format: kx_start ky_start kz_start kx_end ky_end kz_end nk")
        start_k = np.array([float(parts[0]), float(parts[1]), float(parts[2])], dtype=np.float64)
        end_k   = np.array([float(parts[3]), float(parts[4]), float(parts[5])], dtype=np.float64)
        nk = int(parts[6])
    except Exception as e:
        raise ValueError("Error reading input") from e

    if nk <= 0:
        raise ValueError("Number of k-points must be > 0")
    # Generate nk k-vectors by linear interpolation from start to end (in 2π/a units)
    k_vectors = np.linspace(start_k, end_k, nk)

    # ------------------------------
    # Fixed parameters (example for Si)
    # ------------------------------
    if system == 0:
        a = 10.26           # lattice parameter (a.u.)
        vs3  = -0.21
        vs8  =  0.04
        vs11 =  0.08
        va3  =  0.00
        va4  =  0.00
        va11 =  0.00

    # ------------------------------
    # Fixed parameters (example for GaAs)
    # ------------------------------
    if system == 1:
        a = 10.66           # lattice parameter (a.u.)
        vs3  = -0.23
        vs8  =  0.01
        vs11 =  0.06
        va3  =  0.07
        va4  =  0.05
        va11 =  0.01

    # Positions of the two atoms: tau = (tau1, tau2, tau3) (in units of a)
    tau1 = 0.125
    tau2 = 0.125
    tau3 = 0.125

    pi = np.pi
    tpi = 2.0 * pi

    # Reciprocal lattice basis vectors (in 2π/a units)
    h1 = np.array([ 1.0,  1.0, -1.0], dtype=np.float64)
    h2 = np.array([ 1.0, -1.0,  1.0], dtype=np.float64)
    h3 = np.array([-1.0,  1.0,  1.0], dtype=np.float64)

    # ------------------------------
    # List to store energies along the k-path
    # ------------------------------
    energies_all = []  # List of eigenvalues for each k-point (in eV)
    k_path = [0.0]    # Cumulative distance along the k-path (for plotting)

    # ------------------------------
    # For each k-vector, generate the plane-wave basis, construct the Hamiltonian, and diagonalize it.
    # ------------------------------
    for ik, kvec in enumerate(k_vectors):
        # --- Generate the plane-wave basis ---
        # Estimate nmax:
        nmax = int(np.rint(np.sqrt(ecut) / ((tpi/a) * np.sqrt(3.0)) + 0.5)) + 1

        # G-vectors (plane-wave wavevectors) are defined as:
        #   G = n1*h1 + n2*h2 + n3*h3   (n1, n2, n3 are integers)
        # The actual wavevector is k + G (in 2π/a units)
        G_list = []
        for n1 in range(-nmax, nmax+1):
            for n2 in range(-nmax, nmax+1):
                for n3 in range(-nmax, nmax+1):
                    G = n1 * h1 + n2 * h2 + n3 * h3
                    kg = kvec + G  # (in 2π/a units)
                    # Energy: (tpi/a)^2 * |kg|^2; if ≤ ecut, include this basis vector.
                    kg2 = (tpi/a)**2 * np.dot(kg, kg)
                    if kg2 <= ecut:
                        G_list.append(kg)
        npw = len(G_list)
        print(f"k-point {ik+1}/{nk}: Number of plane waves = {npw}")
        kg_array = np.array(G_list, dtype=np.float64)  # shape: (npw, 3)

        # --- Construct the Hamiltonian matrix H ---
        H = np.zeros((npw, npw), dtype=complex)
        for i in range(npw):
            for j in range(i, npw):
                gij = kg_array[i] - kg_array[j]
                g2 = np.dot(gij, gij)
                # Select the symmetric and antisymmetric parts of the pseudopotential
                if abs(g2 - 3.0) < 1e-6:
                    vsg = vs3
                    vag = va3
                elif abs(g2 - 4.0) < 1e-6:
                    vsg = 0.0
                    vag = va4
                elif abs(g2 - 8.0) < 1e-6:
                    vsg = vs8
                    vag = 0.0
                elif abs(g2 - 11.0) < 1e-6:
                    vsg = vs11
                    vag = va11
                else:
                    vsg = 0.0
                    vag = 0.0

                if i == j:
                    # Diagonal term: kinetic energy + vsg
                    H[i, j] = (tpi/a)**2 * np.dot(kg_array[i], kg_array[i]) + vsg
                else:
                    phase = tpi * (gij[0]*tau1 + gij[1]*tau2 + gij[2]*tau3)
                    if system == 0:
                        H[i, j] = vsg * np.cos(phase)
                        H[j, i] = vsg * np.cos(phase)
                    # If including sine terms:
                    if system == 1:
                        H[i, j] = vsg * np.cos(phase) + 1j * vag * np.sin(phase)
                        H[j, i] = np.conjugate(H[i, j])

        # --- Diagonalize the Hamiltonian (similar to LAPACK dsyev) ---
        eigvals, eigvecs = eigh(H, lower=True)
        # Eigenvalues are obtained in Ry; convert them to eV (1 Ry = 13.6058 eV)
        eigvals_ev = eigvals * 13.6058
        energies_all.append(eigvals_ev)

        # Update the k-path distance (cumulative Euclidean distance between adjacent k-points)
        if ik > 0:
            dk = np.linalg.norm(kvec - k_vectors[ik-1])
            k_path.append(k_path[-1] + dk)

        # Display the k-vector and the first few eigenvalues on the screen
        print(f"  k = {kvec}")
        n_bands_print = min(8, len(eigvals_ev))
        print("  First 8 eigenvalues (eV):", eigvals_ev[:n_bands_print])

    # ------------------------------
    # Plot band dispersion
    # ------------------------------
    num_bands_to_plot = 8
    nk_total = len(energies_all)
    bands = np.full((num_bands_to_plot, nk_total), np.nan)
    for ik, ev in enumerate(energies_all):
        n_bands = min(num_bands_to_plot, len(ev))
        bands[:n_bands, ik] = ev[:n_bands]

    plt.figure(figsize=(8, 6))
    for band in bands:
        plt.plot(k_path, band, marker='o', linestyle='-', color="blue")
    plt.xlabel("k-path (arbitrary units)")
    plt.ylabel("Energy (eV)")
    plt.title("Band structure (Cohen and Bergstresser)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()

