#!/usr/bin/env python3
import numpy as np
import math
import matplotlib.pyplot as plt
from scipy.linalg import eigh

def main():
    """
    Band structure FCC Al using Aschroft PS,

    Units: hbar^2/2m = 1
    The Hamiltonian is constructed on a plane-wave basis set.
    """
    # ------------------------------
    # Input parameters
    # ------------------------------
    try:
        ecut = float(input("Cutoff for plane waves: ecut (Ry) (eq. 30) > "))
    except Exception as e:
        raise ValueError("Invalid cutoff input") from e
    if ecut <= 0.0:
        raise ValueError("wrong cutoff")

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
    # Generate nk k-vectors (in 2pi/a units) by linear interpolation
    k_vectors = np.linspace(start_k, end_k, nk)

    # ------------------------------
    # Fixed parameters for FCC Al (example values)
    # ------------------------------
    a = 7.5967           # lattice parameter (a.u.)

    # (tau values not used; assumed zero)
    # tau1 = 0.0, tau2 = 0.0, tau3 = 0.0

    pi = np.pi
    tpi = 2.0 * pi

    # Reciprocal lattice basis vectors (in 2pi/a units)
    h1 = np.array([ 1.0,  1.0, -1.0], dtype=np.float64)
    h2 = np.array([ 1.0, -1.0,  1.0], dtype=np.float64)
    h3 = np.array([-1.0,  1.0,  1.0], dtype=np.float64)

    # ------------------------------
    # New pseudopotential parameters (user input)
    # ------------------------------

    try:
        Z = float(input("Enter nember of electrons Z  (e.g., Al: 13): "))
    except Exception as e:
        raise ValueError("Invalid r_s input") from e
    try:
        r_s = float(input("Enter r_s value (e.g., Al: 2.0): "))
    except Exception as e:
        raise ValueError("Invalid r_s input") from e
    try:
        r_c = float(input("Enter r_c value (e.g., Al: 1.1338): "))
    except Exception as e:
        raise ValueError("Invalid r_c input") from e

    # lambda_val = (pi/12)^(1/3)*r_s^(1/2)
    lambda_val = (pi/12)**(1/3) * (r_s)**(1/2)
    kappa = 1.0 / lambda_val   # κ = 1/λ
    # FCC primitive cell volume: Ω = a^3/4
    Omega = a**3 / 4.0

    # ------------------------------
    # Loop over k-points: generate plane-wave basis, construct Hamiltonian, diagonalize
    # ------------------------------
    energies_all = []  # eigenvalues (in eV) for each k-point
    k_path = [0.0]     # cumulative distance along k-path (for plotting)
    for ik, kvec in enumerate(k_vectors):
        # Estimate nmax such that G = n1*h1 + n2*h2 + n3*h3; include plane-waves with energy <= ecut
        nmax = int(np.rint(np.sqrt(ecut) / ((tpi/a) * np.sqrt(3.0)) + 0.5)) + 1

        # Generate G-vectors: G = n1*h1 + n2*h2 + n3*h3; actual wavevector = k+G (2pi/a units)
        G_list = []
        for n1 in range(-nmax, nmax+1):
            for n2 in range(-nmax, nmax+1):
                for n3 in range(-nmax, nmax+1):
                    G = n1 * h1 + n2 * h2 + n3 * h3
                    kg = kvec + G  # (2pi/a units)
                    # Energy: (tpi/a)^2 * |kg|^2, include if <= ecut
                    kg2 = (tpi/a)**2 * np.dot(kg, kg)
                    if kg2 <= ecut:
                        G_list.append(kg)
        npw = len(G_list)
        print(f"k-point {ik+1}/{nk}: Number of plane waves = {npw}")
        kg_array = np.array(G_list, dtype=np.float64)  # shape (npw, 3)

        # Construct Hamiltonian H (size: npw x npw)
        H = np.zeros((npw, npw), dtype=complex)
        for i in range(npw):
            for j in range(i, npw):
                # Difference between G-vectors
                gij = kg_array[i] - kg_array[j]
                g2 = np.dot(gij, gij)
                if i == j:
                    # Diagonal term: kinetic energy plus the local potential V(0)
                    # V(0) = -(8πZ/Ω)*cos(0)/(0+κ^2) = -(8πZ/Ω)/(κ^2)
                    # Here we use only the kinetic energy term:
                    H[i, j] = (tpi/a)**2 * np.dot(kg_array[i], kg_array[i])
                else:
                    # Off-diagonal term: since tau = 0, phase = 0.
                    # Compute V(|G-G'|) with |G-G'| = sqrt(g2)
                    # V(|G|)=-(8πZ/Ω)*cos(|G|*r_c)/(|G|^2+κ^2)
                    V = -(8*np.pi*Z/Omega) * np.cos(np.sqrt(g2)*r_c) / (g2 + kappa**2)
                    #V=0
                    H[i, j] = V
                    H[j, i] = V

        # Diagonalize the Hamiltonian
        eigvals, eigvecs = eigh(H, lower=True)
        # Convert eigenvalues from Ry to eV (1 Ry = 13.6058 eV)
        eigvals_ev = eigvals * 13.6058
        energies_all.append(eigvals_ev)

        # Update k-path distance (cumulative Euclidean distance along the k-vector path)
        if ik > 0:
            dk = np.linalg.norm(kvec - k_vectors[ik-1])
            k_path.append(k_path[-1] + dk)
        print(f"  k = {kvec}")
        n_bands_print = min(8, len(eigvals_ev))
        print("  First 8 eigenvalues (eV):", eigvals_ev[:n_bands_print])

    # ------------------------------
    # Plot V(|G|) vs |G|
    # ------------------------------
    # Define a range for |G|; here we choose from 0 to 2*sqrt(ecut)*(a/tpi)
    G_max = 2 * np.sqrt(ecut) * (a/tpi)
    G_vals = np.linspace(0, G_max, 200)
    # Compute V(|G|) using the formula:
    # V(|G|) = -(8πZ/Ω)*cos(|G|*r_c)/(|G|^2+κ^2)
    V_vals = -(8*np.pi*Z/Omega) * np.cos(G_vals*r_c) / (G_vals**2 + kappa**2)
    plt.figure(figsize=(8, 6))
    plt.plot(G_vals, V_vals, 'r-', lw=2)
    plt.xlabel("|G|")
    plt.ylabel("V(|G|) (Ry)")
    plt.title("Pseudopotential V(|G|)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ------------------------------
    # Plot band dispersion 
    # ------------------------------
    num_bands_to_plot = 8
    nk_total = len(energies_all)
    bands = np.full((num_bands_to_plot, nk_total), np.nan)
    for ik, ev in enumerate(energies_all):
        n_bands = min(num_bands_to_plot, len(ev))
        bands[:n_bands, ik] = ev[:n_bands]

    # Determine the global minimum eigenvalue among all bands
    global_min = np.min(np.concatenate(energies_all))
    plt.figure(figsize=(8, 6))
    for band in bands:
        plt.plot(k_path, band, marker='o', linestyle='-', color="blue")
    plt.xlabel("k-path (arbitrary units)")
    plt.ylabel("Energy (eV)")
    plt.title("Band structure (Ashcroft pseudopotential)")
    plt.ylim(global_min-2, global_min + 30)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()

