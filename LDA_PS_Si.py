#!/usr/bin/env python3

#####################################################
#                                                   #
#  This is simple DFT calculation program with      #
#  the plane wave metod and                         #
#  local peseudo-potential apporch.                 #
#                                                   #
#  The target system is a diamond Si.               #
#  LDA is used for the EXC potential.               #
#  This program was developed based on              #
#  the methodologies described                      #
#  in "Numerical Methods in Quantum Mechanics"      #
#  by Paolo Giannozzi and                           #
#  in the article published in                      #
#  Phys. Rev. B 8, 1777 (1973).                     #
#                                                   #
#####################################################

import numpy as np
import math
import sys
import matplotlib.pyplot as plt

#========================================================================
# 3D FFT wrapper (using NumPy's FFT)
#========================================================================
def fft3d(direction, arr):
    """
    3D FFT wrapper.
    If direction == -1, perform a forward transform (real space -> G-space) and divide by total size.
    If direction == +1, perform a backward transform (G-space -> real space).
    """
    N = np.prod(arr.shape)
    if direction == -1:
        return np.fft.fftn(arr) / N
    elif direction == 1:
        return np.fft.ifftn(arr) * N
    else:
        raise ValueError("direction must be -1 or +1")

#========================================================================
# Form factor for the pseudopotential
#========================================================================
def form_factor(g2, eps=1e-8):
    """
    Form factor for the Appelbaum-Hamann pseudopotential.
    Joel A. Appelbaum and D. R. Hamann, Phys. Rev. B 8, 1777 (1973).
    """
    e2 = 2.0
    pi = math.pi
    tpi = 2 * pi
    fpi = 4 * pi
    v1 = 3.042
    v2 = -1.372
    alpha_pot = 0.6102  # Pseudopotential parameter
    zv = 4.0
    if g2 < eps:
        return e2 * pi * zv / alpha_pot + e2 * (pi/alpha_pot)**(1.5) * (v1 + 1.5*v2/alpha_pot)
    else:
        return e2 * math.exp(-g2/(4.0*alpha_pot)) * (
            - fpi*zv/g2 + (pi/alpha_pot)**(1.5) *
            ( v1 + (v2/alpha_pot) * (1.5 - g2/(4.0*alpha_pot)) )
        )

#========================================================================
# Build the Hamiltonian matrix (make_h)
#========================================================================
def make_h(npwx, npw, igk, k, ngm, g, mill, nm1, nm2, nm3, indg, g2, vg, sg, tpi, a):
    """
    Build the Hamiltonian matrix H in a plane-wave basis.
    
    Parameters:
      npwx  : Maximum number of plane waves among all k-points (may not be used)
      npw   : Number of plane waves for the current k-point
      igk   : List of global indices of G-vectors used for the current k-point
      k     : Current k-vector (3-component NumPy array)
      ngm   : Total number of G-vectors
      g     : All G-vectors (shape: (ngm, 3))
      mill  : Miller indices corresponding to each G (shape: (ngm, 3); each row is [n1, n2, n3])
      nm1, nm2, nm3 : Upper limits for the Miller indices
      indg  : Dictionary mapping differences of Miller indices (tuple) to a G-index
      g2    : Squared magnitude of each G (array)
      vg    : Potential in G-space (array)
      sg    : Geometrical structure factor S(G) (array)
      tpi   : Value of 2π
      alat  : Lattice constant
    Returns:
      h     : Hamiltonian matrix (npw x npw) (real symmetric)
    """
    h = np.zeros((npw, npw))
    for i in range(npw):
        ik = igk[i]
        kg0 = k + g[ik]  # k + G_i
        for j in range(i, npw):
            jk = igk[j]
            delta = tuple(mill[ik] - mill[jk])
            if delta not in indg:
                print("Something seriously wrong in fill_h: delta", delta, "not found")
                sys.exit(1)
            ng_index = indg[delta]
            vsg = form_factor(g2[ng_index])
            if i == j:
                h[i, j] = (tpi/a)**2 * np.dot(kg0, kg0) + vsg * sg[ng_index] + vg[ng_index]
            else:
                h[i, j] = vsg * sg[ng_index] + vg[ng_index]
                h[j, i] = h[i, j]
    return h

#========================================================================
# Diagonalize the Hamiltonian matrix (diag_h)
#========================================================================
def diag_h(npwx, npw, h, nbands):
    """
    Diagonalize the Hamiltonian matrix h (size npw x npw) and return the lowest nbands eigenvalues and eigenvectors.
    """
    eigvals, eigvecs = np.linalg.eigh(h)
    return eigvals[:nbands], eigvecs[:, :nbands]

#========================================================================
# Grid index conversion (equivalent to Fortran conversion)
#========================================================================
def grid_index(m, nr):
    """
    In Fortran:
      if (m < 0) then index = m + nr + 1, else index = m + 1
    In Python (0-indexed), for example:
      if m < 0 → index = m + nr, else index = m.
    """
    return m + nr if m < 0 else m

#========================================================================
# Calculate charge density (cal_charge)
#========================================================================
def cal_charge(npwx, psi, npw, igk, nbands, ngm, mill, nr1, nr2, nr3, wk, omega, rho):
    """
    Compute the real-space charge density from the plane-wave expansion coefficients psi (shape: (npw, nbands))
    using an inverse FFT, and add it to rho.
    (The factor of 2 accounts for spin degeneracy.)
    """
    for nb in range(nbands):
        aux = np.zeros((nr1, nr2, nr3), dtype=complex)
        for i in range(npw):
            ig = igk[i]
            mvec = mill[ig]  # [n1, n2, n3]
            i1 = grid_index(mvec[0], nr1)
            i2 = grid_index(mvec[1], nr2)
            i3 = grid_index(mvec[2], nr3)
            aux[i1, i2, i3] = psi[i, nb] + 0j
        aux = fft3d(1, aux)  # Transform from G-space to real space
        rho += 2.0 * wk * (np.abs(aux)**2) / omega
    return rho

#========================================================================
# Mix the charge density (mix_charge)
#========================================================================
def mix_rho(beta, omega, nr1, nr2, nr3, rhoin, rhoout):
    """
    Perform simple mixing to update the charge density.
    Returns drho2 = sqrt(integral(|rhoout - rhoin|^2)).
    The mixed charge density is stored in rhoin.
    """
    drho2 = np.sqrt(np.sum(np.abs(rhoout - rhoin)**2) * omega/(nr1*nr2*nr3))
    rhoin[:] = beta * rhoin + (1.0 - beta) * rhoout
    return drho2

#========================================================================
# Calculate potential from charge density (v_of_rho)
#========================================================================
def v_of_rho(omega, nelec, nr1, nr2, nr3, rho, ngm, mill, g2, vg, eps=1e-8):
    """
    Calculate the Hartree and exchange-correlation potential from the real-space charge density rho.
    Here, a Slater exchange potential combined with an additional correlation potential is used.
    """
    e2=2.0
    pi = math.pi
    alphax = 2.0/3.0
    #---Compute a slater exchange potential (with  correlation [Wiger insertion])---
    # see E.P.Wigner,Phys.Rev.46,1002(1934).
    # exchange 
    vr = - alphax * 1.919 * e2 * (rho)**(1.0/3.0)
    # correlation
    vr += - (0.056*rho**(2.0/3.0) + 0.0059*rho**(1.0/3.0)) / (0.079 + rho**(1.0/3.0))**2
    aux = fft3d(-1, vr.astype(complex))
    for ng in range(ngm):
        mvec = mill[ng]
        i1 = grid_index(mvec[0], nr1)
        i2 = grid_index(mvec[1], nr2)
        i3 = grid_index(mvec[2], nr3)
        vg[ng] = np.real(aux[i1, i2, i3])
    aux = fft3d(-1, rho.astype(complex))
    rhog = np.zeros(ngm)
    for ng in range(ngm):
        mvec = mill[ng]
        i1 = grid_index(mvec[0], nr1)
        i2 = grid_index(mvec[1], nr2)
        i3 = grid_index(mvec[2], nr3)
        rhog[ng] = np.real(aux[i1, i2, i3])
    charge = np.sum(np.abs(rho)) * omega/(nr1*nr2*nr3)
    if abs(charge - nelec) > eps:
        print("Check: charge (real space) =", charge)
    # Add the Hartree potential
    fpi = 4.0*pi
    for ng in range(ngm):
        if g2[ng] > eps:
            vg[ng] += fpi * e2 * rhog[ng] / g2[ng]
    return vg


#========================================================================
# find irreducible kpoint
#========================================================================

def irrek_BZ(A,k_vectors,showopt=-1):


    # Please note that diamond structure has Td symmetry (24 opt). 

    S = np.array([
    [
        [ 1,  0,  0],
        [ 0,  1,  0],
        [ 0,  0,  1]
    ],
    [
        [ 0,  1,  0],
        [ 1,  0,  0],
        [-1, -1, -1]
    ],
    [
        [-1, -1, -1],
        [ 0,  0,  1],
        [ 0,  1,  0]
    ],
    [
        [ 0,  0,  1],
        [-1, -1, -1],
        [ 1,  0,  0]
    ],
    [
        [ 0,  0,  1],
        [ 1,  0,  0],
        [ 0,  1,  0]
    ],
    [
        [-1, -1, -1],
        [ 0,  1,  0],
        [ 1,  0,  0]
    ],
    [
        [ 0,  1,  0],
        [-1, -1, -1],
        [ 0,  0,  1]
    ],
    [
        [ 1,  0,  0],
        [ 0,  0,  1],
        [-1, -1, -1]
    ],
    [
        [ 0,  1,  0],
        [ 0,  0,  1],
        [ 1,  0,  0]
    ],
    [
        [ 1,  0,  0],
        [-1, -1, -1],
        [ 0,  1,  0]
    ],
    [
        [ 0,  0,  1],
        [ 0,  1,  0],
        [-1, -1, -1]
    ],
    [
        [-1, -1, -1],
        [ 1,  0,  0],
        [ 0,  0,  1]
    ],
    [
        [-1, -1, -1],
        [ 0,  0,  1],
        [ 1,  0,  0]
    ],
    [
        [ 0,  0,  1],
        [-1, -1, -1],
        [ 0,  1,  0]
    ],
    [
        [ 0,  1,  0],
        [ 1,  0,  0],
        [ 0,  0,  1]
    ],
    [
        [ 1,  0,  0],
        [ 0,  1,  0],
        [-1, -1, -1]
    ],
    [
        [ 1,  0,  0],
        [-1, -1, -1],
        [ 0,  0,  1]
    ],
    [
        [ 0,  1,  0],
        [ 0,  0,  1],
        [-1, -1, -1]
    ],
    [
        [ 0,  0,  1],
        [ 0,  1,  0],
        [ 1,  0,  0]
    ],
    [
        [-1, -1, -1],
        [ 1,  0,  0],
        [ 0,  1,  0]
    ],
    [
        [ 0,  0,  1],
        [ 1,  0,  0],
        [-1, -1, -1]
    ],
    [
        [-1, -1, -1],
        [ 0,  1,  0],
        [ 0,  0,  1]
    ],
    [
        [ 1,  0,  0],
        [ 0,  0,  1],
        [ 0,  1,  0]
    ],
    [
        [ 0,  1,  0],
        [-1, -1, -1],
        [ 1,  0,  0]
    ]
])

#  No symmetry

#    S=np.array([
#    [
#        [ 1,  0,  0],
#        [ 0,  1,  0],
#        [ 0,  0,  1]
#    ]
#    ])


    num_sym = S.shape[0]

    # Function to check equivalence in fractional coordinates.
    # Two fractional coordinates are considered equivalent if their difference
    # is an integer vector (within a specified tolerance).
    num_k = k_vectors.shape[0]
    group_numbers = -np.ones(num_k, dtype=int)
    current_group = 0

    # Loop over all k-points to assign them to symmetry groups using a breadth-first search


    print(f"\n now search irreducible k points by {num_sym} operators (Td)")



    k_vec_irr_list = []
    nk_groups_list=[]


    for i in range(num_k):
        # Skip the k-point if it has already been assigned to a group
        if group_numbers[i] != -1:
            continue

    # Initialize a new group with the current k-point
        group = set([i])


    # Perform a breadth-first search to find all symmetry-equivalent k-points
    # If queue list is not empty, the loop will continue running 
        for s in range(num_sym):
           # Apply the symmetry operation in fractional coordinates
           k_sym_frac = S[s].dot(k_vectors[i])
           # Search for all k-points that are equivalent (modulo an integer vector) to k_sym_frac
           for j in range(i+1,num_k):
               #if j not in group:
               diff = k_vectors[j]-k_sym_frac
               diff_mod = diff - np.round(diff)
               tol=1e-8
               if np.all(np.abs(diff - np.round(diff)) < tol):
                   group.add(j)
                   break



        nk_groups_list.append(len(group))
        # Assign the same group number to all k-points in this symmetry group
        for idx in group:
            group_numbers[idx] = current_group
        current_group += 1
    

        
        k_vec_irr_list.append(k_vectors[i]) 
    k_vec_irr = np.array(k_vec_irr_list)
    nk_groups = np.array(nk_groups_list)
    
            


    num_groups = max(group_numbers) + 1
    wk_irrp=nk_groups


    
    wk_irrp=wk_irrp/len(k_vectors)



    if showopt==1:
        for group_id in range(current_group):
 
            print("Group", group_id, "k-points:")
        # Find the indices of k-vectors belonging to the current group
            indices = np.where(group_numbers == group_id)[0]
            for idx in indices:
                print("   ", k_vectors[idx])



    # Output the total number of k-points, the maximum group number, and list each k-point with its group
        print("\n Number of Irreducible k-points: ",len(wk_irrp))
        print("\n Irreducible k-points and weight")
        for i,vec in enumerate(k_vec_irr):
            print(vec,wk_irrp[i])


    return k_vec_irr,wk_irrp 



#========================================================================
#========================================================================
#======================================================================== 
#
# Main_SCF: Overall calculation including SCF loop and band structure plot
#
#========================================================================
#========================================================================
#========================================================================


def main_SCF():
    eps = 1e-8
    pi = math.pi
    tpi = 2 * pi

    # Basic parameters
    alat = 10.26


    # --- Direct lattice vectors for fcc (in units of a) ---
    a1 = np.array([0.5, 0.5, 0.0])
    a2 = np.array([0.5, 0.0, 0.5])
    a3 = np.array([0.0, 0.5, 0.5])
    omega = alat**3 / 4.0

    # Construct the lattice matrix with a1, a2, a3 as rows
    A = np.vstack((a1, a2, a3))

    # Compute the inverse of the lattice matrix
    A_inv = np.linalg.inv(A)

    # The reciprocal lattice vectors (in units of 2π/a) are given by the columns 
    # of the transpose of A_inv. They satisfy: b_i \UTF{00B7} a_j = δ_ij.
    B = A_inv.T

    # Extract the reciprocal lattice basis vectors as columns of B
    b1 = B[:, 0]
    b2 = B[:, 1]
    b3 = B[:, 2]


    print("Reciprocal lattice vector b1:", b1)
    print("Reciprocal lattice vector b2:", b2)
    print("Reciprocal lattice vector b3:", b3)


    # Get the mixing parameter beta from external input
    try:
        beta_mix = float(input("Enter mixing parameter beta (e.g., 0.5): "))
    except Exception as e:
        print("Error reading mixing parameter beta, using default 0.5")
        beta_mix = 0.5

    threshold = 1e-6

    # Atomic positions for Si (set the origin at center of two Si atoms )
    tau1 = 0.125
    tau2 = 0.125
    tau3 = 0.125
    nelec = 8
    nbands = 4          # Use 4 bands for SCF convergence
    max_iter = 50

    # --- Get SCF k-mesh dimensions from external input ---
    try:
        nkx = int(input("Enter number of k-points in x-direction for SCF k-mesh (e.g., 3): "))
        nky = int(input("Enter number of k-points in y-direction for SCF k-mesh (e.g., 3): "))
        nkz = int(input("Enter number of k-points in z-direction for SCF k-mesh (e.g., 3): "))
    except Exception as e:
        print("Error reading SCF k-mesh dimensions, using default 4x4x4")
        nkx, nky, nkz = 4, 4, 4



    # --- SCF k-mesh: create a uniform mesh in [-1/2,1/2] for each direction ---
    # --- Monkhorst-Pack kpoints
    kx = (2 * np.arange(1, nkx + 1) - nkx - 1) / (2 * nkx)
    ky = (2 * np.arange(1, nky + 1) - nky - 1) / (2 * nky)
    kz = (2 * np.arange(1, nkz + 1) - nkz - 1) / (2 * nkz)

    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing='ij')
    scf_k_vectors = np.vstack([KX.ravel(), KY.ravel(), KZ.ravel()]).T
#    scf_nk = scf_k_vectors.shape[0]
    print(f"Using SCF k-mesh: {nkx}x{nky}x{nkz} = {nkx*nky*nkz} k-points")
    k_vec_irr,wk_irr=irrek_BZ(A,scf_k_vectors,showopt=1)
    nk_irr=len(wk_irr)
    # uniform k mesh weight
#    wk_scf = np.full(scf_nk, 1.0/scf_nk)

    # --- Get cutoff energy ---
    try:
        ecut = float(input("\n Cutoff for plane waves: ecut (Ry) > "))
    except Exception as e:
        print("Error reading cutoff:", e)
        sys.exit(1)
    if ecut <= 0:
        print("Wrong cutoff")
        sys.exit(1)



    # --- Upper limits for Miller indices ---
    norm_a1 = np.linalg.norm(a1)
    norm_a2 = np.linalg.norm(a2)
    norm_a3 = np.linalg.norm(a3)
    nm1 = int(np.rint(np.sqrt(4.0*ecut)/tpi * alat * norm_a1 + 0.5))
    nm2 = int(np.rint(np.sqrt(4.0*ecut)/tpi * alat * norm_a2 + 0.5))
    nm3 = int(np.rint(np.sqrt(4.0*ecut)/tpi * alat * norm_a3 + 0.5))

    # --- Generate G-vectors ---
    g_list = []
    g2_list = []
    mill_list = []
    for n1 in range(-nm1, nm1+1):
        for n2 in range(-nm2, nm2+1):
            for n3 in range(-nm3, nm3+1):
                g0 = n1*b1 + n2*b2 + n3*b3
                gg = (tpi/alat)**2 * np.dot(g0, g0)
                if gg <= 4.0*ecut:
                    g_list.append(g0)
                    g2_list.append(gg)
                    mill_list.append(np.array([n1, n2, n3], dtype=int))
    ngm = len(g_list)
    print("Number of G-vectors =", ngm)
    g = np.array(g_list)         # shape: (ngm, 3)
    g2 = np.array(g2_list)       # shape: (ngm,)
    mill = np.array(mill_list, dtype=int)  # shape: (ngm, 3)

    # --- Build dictionary mapping Miller indices to G-vector index ---
    indg = {}
    for i in range(ngm):
        key = tuple(mill[i])
        indg[key] = i

    # --- Calculate structure factor sg ---
    # Because of the origin setting, structure factor become cos function 
    sg = 2.0 * np.cos(tpi*(g[:,0]*tau1 + g[:,1]*tau2 + g[:,2]*tau3)) / omega

    # --- Real-space grid dimensions ---
    nr1 = 2*nm1 + 2
    nr2 = 2*nm2 + 2
    nr3 = 2*nm3 + 2
    print("Real-space grid nr1, nr2, nr3 =", nr1, nr2, nr3)

    # --- For each SCF k-point, count the number of plane waves 
    #     satisfying (k+G)^2 < ecut and store their global indices ---
    npw_list = []   # Number of plane waves for each k-point
    igk_list = []   # List of global indices of G-vectors for each k-point
    for ik in range(nk_irr):
        kvec = k_vec_irr[ik]
        igk = []
        for i in range(ngm):
            kg0 = kvec + g[i]
            kg2 = (tpi/alat)**2 * np.dot(kg0, kg0)
            if kg2 <= ecut:
                igk.append(i)
        npw_list.append(len(igk))
        igk_list.append(igk)
    npwx = max(npw_list)
    print("Maximum number of plane waves among SCF k-points =", npwx)

    # --- SCF Loop ---
    # For SCF, use nbands = 4
    e_all = [None] * nk_irr  # Store eigenvalues (4 bands) for each SCF k-point
    rhoin = np.full((nr1, nr2, nr3), nelec/omega, dtype=float)
    rhoout = np.zeros((nr1, nr2, nr3), dtype=float)
    vg = np.zeros(ngm, dtype=float)

    for it in range(1, max_iter+1):
        rhoout.fill(0.0)
        for ik in range(nk_irr):
            npw = npw_list[ik]
            kvec = k_vec_irr[ik]
            igk = igk_list[ik]
            H = make_h(npwx, npw, igk, kvec, ngm, g, mill, nm1, nm2, nm3,
                       indg, g2, vg, sg, tpi, alat)
            eigvals, psi = diag_h(npwx, npw, H, nbands)
            e_all[ik] = eigvals
            rhoout = cal_charge(npwx, psi, npw, igk, nbands, ngm, mill,
                                nr1, nr2, nr3, wk_irr[ik], omega, rhoout)
        drho2 = mix_rho(beta_mix, omega, nr1, nr2, nr3, rhoin, rhoout)
        print(f"Iteration #{it}  Delta rho: {drho2:.3e}")
        if drho2 < threshold:
            print(f"Convergence threshold ({drho2:.3e}) reached at iteration {it}")
            break
        vg = v_of_rho(omega, nelec, nr1, nr2, nr3, rhoin, ngm, mill, g2, vg)


    print("\n ### SCF loop was done ### \n")

    ################################################
    # Plot electronic band structure at eack koint 
    ################################################


    print("\n ### Now we plot electronic band structure ### \n")

    # --- Final band structure k-points (user input) ---
    try:
        line = input("Enter start k-vector, end k-vector and number of k-points for band structure(e.g., '0 0 0 0.5 0.5 0.5 20'): ")
        parts = line.split()
        if len(parts) < 7:
            raise ValueError("Not enough components for band k-point input")
        start_k_band = np.array([float(parts[0]), float(parts[1]), float(parts[2])], dtype=np.float64)
        end_k_band   = np.array([float(parts[3]), float(parts[4]), float(parts[5])], dtype=np.float64)
        nk_band = int(parts[6])
    except Exception as e:
        print("Error reading band k-point input:", e)
        sys.exit(1)
    final_k_vectors = np.linspace(start_k_band, end_k_band, nk_band)
    print(f"Using {nk_band} final k-points for band structure.")

    # --- Get the number of bands for final diagonalization ---
    new_nbands = int(input("Enter number of bands (e.g., 8): "))

    # --- Final band calculation ---
    bands_all = []  # Store eigenvalues (in Ry) for each final k-point
    print("\n Solve one-shot KS equation  at each k-point\n")
    for n in range(nk_band):
        kvec = final_k_vectors[n]
        igk = []
        for i in range(ngm):
            kg0 = kvec + g[i]
            kg2 = (tpi/alat)**2 * np.dot(kg0, kg0)
            if kg2 <= ecut:
                igk.append(i)
        npw_current = len(igk)
        H = make_h(npwx, npw_current, igk, kvec, ngm, g, mill, nm1, nm2, nm3,
                   indg, g2, vg, sg, tpi, alat)
        eigvals, _ = np.linalg.eigh(H)
        bands_all.append(eigvals[:new_nbands])
    bands_all = np.array(bands_all)  # Shape: (nk_band, new_nbands)

    # --- Compute cumulative k-path distance ---
    k_path = [0]
    for i in range(1, nk_band):
        dk = np.linalg.norm(final_k_vectors[i] - final_k_vectors[i-1])
        k_path.append(k_path[-1] + dk)
    k_path = np.array(k_path)

    #---Convert band energies to eV (1 Ry = 13.6058 eV) ---
    bands_ev = bands_all * 13.6058

    # --- Plot band structure ---
    plt.figure(figsize=(8,6))
    for b in range(new_nbands):
        plt.plot(k_path, bands_ev[:, b], marker='o', linestyle='-', color="blue")
    plt.xlabel("k-path (arbitrary units)")
    plt.ylabel("Energy (eV)")
    plt.title("Band Structure (Diamond Si)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


    # --- Final DOS calculation ---
 

    print("\n ### Now we plot density of states ### \n")


    # --- Get SCF k-mesh dimensions from external input ---
    try:
        nkx = int(input("Enter number of k-points in x-direction for DOS plot k-mesh (e.g., 3): "))
        nky = int(input("Enter number of k-points in y-direction for DOS plot k-mesh (e.g., 3): "))
        nkz = int(input("Enter number of k-points in z-direction for DOS plot k-mesh (e.g., 3): "))
    except Exception as e:
        print("Error reading SCF k-mesh dimensions, using default 6x6x6")
        nkx, nky, nkz = 6, 6, 6



    # --- SCF k-mesh: create a uniform mesh in [-1/2,1/2] for each direction ---
    # --- Monkhorst-Pack kpoints
    kx = (2 * np.arange(1, nkx + 1) - nkx - 1) / (2 * nkx)
    ky = (2 * np.arange(1, nky + 1) - nky - 1) / (2 * nky)
    kz = (2 * np.arange(1, nkz + 1) - nkz - 1) / (2 * nkz)
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing='ij')
    scf_k_vectors = np.vstack([KX.ravel(), KY.ravel(), KZ.ravel()]).T
    print(f"Using SCF k-mesh: {nkx}x{nky}x{nkz} = {nkx*nky*nkz} k-points")
    k_vec_irr,wk_irr=irrek_BZ(A,scf_k_vectors,showopt=-1)
    
    nk_irr=len(wk_irr)
    print("Irreducile kpoints: ",nk_irr)



    print("\n Solve one-shot KS equation  at each k-point\n") 
    bands_all = []  # Store eigenvalues (in Ry) for each final k-point
    for ik in range(nk_irr):
        kvec = k_vec_irr[ik]
        igk = []
        for i in range(ngm):
            kg0 = kvec + g[i]
            kg2 = (tpi/alat)**2 * np.dot(kg0, kg0)
            if kg2 <= ecut:
                igk.append(i)
        npw_current = len(igk)
        H = make_h(npwx, npw_current, igk, kvec, ngm, g, mill, nm1, nm2, nm3,
                   indg, g2, vg, sg, tpi, alat)
        eigvals, _ = np.linalg.eigh(H)
        bands_all.append(eigvals[:new_nbands])
    bands_all = np.array(bands_all)  # Shape: (nk_irr, new_nbands)
 

    # Find the energy minimum and maximum values from bands_all
    emin = np.min(bands_all)
    emax = np.max(bands_all)

   
    demesh = float(input("Enter energy mesh value (e.g., 0.01 Ry): "))
    sigma = float(input("Enter smearing factor value for Gaussian (e.g., 0.01 Ry): "))    
    # Subdivide the energy range into 'demesh' equal parts
    nemesh=int((emax-emin)/demesh)
    energy_grid = np.linspace(emin, emax, nemesh)
    #nkband=len(nk_irr*new_nbands)

    em=abs(energy_grid[1]-energy_grid[0])

    DOS=[]
    Ne=[]

    print(" ")
    print(len(bands_all),len(bands_all[0]))




    for e in energy_grid:
        dos_e = 0.0
    # Loop over each irreducible k-point
        for ik, kband in enumerate(bands_all):
        # Loop over each eigenvalue (band) at this k-point
            for ejk in kband:
            # Gaussian broadening function: normalized Gaussian
            # (2 for spin degeneracy, multiplied by the weight wk_irr[ik])
                dos_e += (2 * wk_irr[ik]) * (1 / (sigma * np.sqrt(np.pi))) * np.exp(-((ejk - e) / sigma) ** 2)
                
        DOS.append(dos_e)

    print(len(energy_grid))
    for ie in range(len(energy_grid)):
        ne=0.0
        for je in range(ie+1):
            ne+=DOS[je]*em
        Ne.append(ne)



    DOS = np.array(DOS)/(13.6058)


    # Create the plot: energy_grid on the horizontal axis, scaled DOS on the vertical axis.
    

    # Plot the DOS and cumulative electron count Ne on two subplots.
    plt.figure(figsize=(10, 8))

    # DOS subplot
    plt.subplot(2, 1, 1)
    plt.plot(energy_grid*13.605, DOS, 'b-', lw=2, label='DOS (states/eV)')
    plt.xlabel("Energy (eV)", fontsize=12)
    plt.ylabel("DOS (states/eV)", fontsize=12)
    plt.title("Density of States", fontsize=14)
    plt.legend()
    plt.grid(True)

    # Electron count subplot
    plt.subplot(2, 1, 2)
    plt.plot(energy_grid*13.605, Ne, 'r-', lw=2, label='Electron Count $N_e$')
    plt.xlabel("Energy (eV)", fontsize=12)
    plt.ylabel("Electron Count $N_e$", fontsize=12)
    plt.title("Cumulative Electron Count", fontsize=14)
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()
        



if __name__ == '__main__':
    main_SCF()

