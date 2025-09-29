import numpy as np
import math

def compute_metric_tensor(lattice_vectors):
    """
    Compute the metric tensor from a list of lattice vectors.
    Each lattice vector is given as a numpy array.
    The metric tensor is defined as g_ij = a_i · a_j.
    """
    dim = len(lattice_vectors)
    g = np.zeros((dim, dim))
    for i in range(dim):
        for j in range(dim):
            g[i, j] = np.dot(lattice_vectors[i], lattice_vectors[j])
    print("Metric tensor")
    print(g)
    return g



def find_optimal_alpha(Gmax, error, S):
    """
    Find the optimal alpha such that:
    
      S * sqrt(alpha/pi) * erfc(Gmax/(2*sqrt(alpha))) = error
    
    where S = sum_a Z_a^2.
    This function uses a bisection method to solve for alpha.
    """
    pi = np.pi
    # Set an initial bracket for alpha.
    a_low = 1e-10
    a_high = 1e2
    f_low = S * math.sqrt(a_low/pi) * math.erfc(Gmax/(2*math.sqrt(a_low))) - error
    f_high = S * math.sqrt(a_high/pi) * math.erfc(Gmax/(2*math.sqrt(a_high))) - error
    # Expand a_high if necessary.
    while f_low * f_high > 0:
        a_high *= 10
        f_high = S * math.sqrt(a_high/pi) * math.erfc(Gmax/(2*math.sqrt(a_high))) - error
        if a_high > 1e10:
            break

    # Bisection loop
    for _ in range(100):
        a_mid = 0.5 * (a_low + a_high)
        f_mid = S * math.sqrt(a_mid/pi) * math.erfc(Gmax/(2*math.sqrt(a_mid))) - error
        if abs(f_mid) < 1e-12:
            return a_mid, f_mid
        if f_low * f_mid < 0:
            a_high = a_mid
            f_high = f_mid
        else:
            a_low = a_mid
            f_low = f_mid

    return a_mid, f_mid

def compute_ewald_params(a1, a2, a3, Gmax, error, q):
    """
    Compute Ewald parameters and return them as a dictionary.
    
    This function calculates the unit cell volume, the reciprocal lattice vectors
    (b1, b2, b3), and determines the optimal Ewald damping parameter (alpha) by
    requiring that the estimated reciprocal‐space error
      ΔE_err ~ Σ_a Z_a^2 sqrt(α/π) erfc(Gmax/(2√α))
    equals the desired error threshold. It also estimates the cutoff indices for
    both the real-space (lr) and reciprocal-space (lg) summations.
    
    Parameters:
      a1, a2, a3 : Direct space lattice vectors (numpy arrays)
      Gmax      : Cutoff value in reciprocal space
      error     : Desired error threshold for the reciprocal-space error estimate
      q         : Array of ion charges (Zₐ)
      
    Returns:
      params: A dictionary containing the lattice vectors, reciprocal lattice vectors,
              unit cell volume, optimal alpha, and real/reciprocal space cutoff indices.
    """
    pi = np.pi
    # Compute cell volume using the triple scalar product.
    volume = (a1[0]*(a2[1]*a3[2] - a2[2]*a3[1]) +
              a1[1]*(a2[2]*a3[0] - a2[0]*a3[2]) +
              a1[2]*(a2[0]*a3[1] - a2[1]*a3[0]))
    volume = abs(volume)

    # Compute reciprocal lattice vectors (b1, b2, b3).
    b1 = np.zeros(3, dtype=np.float64)
    b2 = np.zeros(3, dtype=np.float64)
    b3 = np.zeros(3, dtype=np.float64)

    b1[0] = 2 * pi * (a2[1]*a3[2] - a2[2]*a3[1]) / volume
    b1[1] = 2 * pi * (a2[2]*a3[0] - a2[0]*a3[2]) / volume
    b1[2] = 2 * pi * (a2[0]*a3[1] - a2[1]*a3[0]) / volume

    b2[0] = 2 * pi * (a3[1]*a1[2] - a3[2]*a1[1]) / volume
    b2[1] = 2 * pi * (a3[2]*a1[0] - a3[0]*a1[2]) / volume
    b2[2] = 2 * pi * (a3[0]*a1[1] - a3[1]*a1[0]) / volume

    b3[0] = 2 * pi * (a1[1]*a2[2] - a1[2]*a2[1]) / volume
    b3[1] = 2 * pi * (a1[2]*a2[0] - a1[0]*a2[2]) / volume
    b3[2] = 2 * pi * (a1[0]*a2[1] - a1[1]*a2[0]) / volume

    # Determine the optimal Ewald damping parameter (alpha)
    # S = Σₐ Zₐ²
    S = np.sum(q**2)
    alpha, f = find_optimal_alpha(Gmax, error, S)
    print("Optimal alpha: ", alpha)
    print("Residual error in alpha determination: ", f)

    # Estimate real-space cutoff indices (lr)
    # For simplicity, we use fixed indices.
    lr = np.zeros(3, dtype=np.int64)
    lr[0] = 4
    lr[1] = 4
    lr[2] = 4
    print("Real-space cutoff indices:", lr)

    # Estimate reciprocal-space cutoff indices (lg)
    lg = np.zeros(3, dtype=np.int64)
    lg[0] = int(Gmax / math.sqrt(np.dot(b1, b1)) + 1.5)
    lg[1] = int(Gmax / math.sqrt(np.dot(b2, b2)) + 1.5)
    lg[2] = int(Gmax / math.sqrt(np.dot(b3, b3)) + 1.5)
    print("Reciprocal-space cutoff indices:", lg)

    params = {
        "a1": a1,
        "a2": a2,
        "a3": a3,
        "b1": b1,
        "b2": b2,
        "b3": b3,
        "volume": volume,
        "alpha": alpha,
        "lr": lr,
        "lg": lg
    }
    return params

def ewaldsum(nion, taus, q, params,G):
    """
    Compute the Ewald summation for a set of point charges.
    
    The total energy is computed as the sum of the real-space and reciprocal-space 
    contributions plus a self-energy correction.
    
    Parameters:
      nion     : Number of ions (charges)
      taus     : (3 x nion) array containing the positions of the ions
      q        : 1D array of ion charges (Zₐ)
      params   : Dictionary of parameters returned by compute_ewald_params
      
    Returns:
      energy   : The computed Ewald summation energy.
    """
    pi = np.pi
    volume = params["volume"]
    alpha = params["alpha"]
    lr = params["lr"]
    lg = params["lg"]
    b1 = params["b1"]
    b2 = params["b2"]
    b3 = params["b3"]
    a1 = params["a1"]
    a2 = params["a2"]
    a3 = params["a3"]

    # Self-energy correction
    energy = -math.sqrt(alpha / pi) * np.sum(q**2)

    # Real-space summation
    for at1 in range(nion):
        for at2 in range(nion):
            v = taus[:, at1] - taus[:, at2]
            prod = q[at1] * q[at2]
            for i in range(-lr[0], lr[0] + 1):
                for j in range(-lr[1], lr[1] + 1):
                    for k in range(-lr[2], lr[2] + 1):
                        if (at1 != at2) or ((abs(i) + abs(j) + abs(k)) != 0):
                            w = np.array([v[0]+i,v[1]+j,v[2]+k])
                            r_val =  math.sqrt(w.T @ G @ w)
                            if r_val != 0:
                                arg = r_val * math.sqrt(alpha) / 2.0
                                energy += prod * math.erfc(arg) / r_val

    # Reciprocal-space summation
    for i in range(-lg[0], lg[0] + 1):
        for j in range(-lg[1], lg[1] + 1):
            for k in range(-lg[2], lg[2] + 1):
                if (abs(i) + abs(j) + abs(k)) != 0:
                    w = i * b1 + j * b2 + k * b3
                    r2_val = np.dot(w, w)
                    x = 4.0 * pi / volume * math.exp(-r2_val / alpha) / r2_val
                    for at1 in range(nion):
                        for at2 in range(nion):
                            prod = q[at1] * q[at2]
                            v = taus[:, at1] - taus[:, at2]
                            arg = np.dot(v, w)
                            energy += x * prod * math.cos(arg)
    return energy

def main():
    # Uncomment one of the following to select the structure.
    structure = "NaCl"
    #structure = "CsCl"
    ist = int(input("\nSelect structure 0 (NaCl) or 1 (CsCl): "))
    if ist==0:
        structure = "NaCl"
    if ist==1:
        structure = "CsCl"
    alat = float(input("Eneter lattice constant (10.6 a.u. for NaCl): "))

    ### NaCl setting
    if structure == "NaCl":
        # Directly define lattice vectors, number of ions, charges, and positions.
        a1 = np.array([0.0, 0.5, 0.5], dtype=np.float64)
        a2 = np.array([0.5, 0.0, 0.5], dtype=np.float64)
        a3 = np.array([0.5, 0.5, 0.0], dtype=np.float64)
        lattice_vectors = [a1, a2, a3]
        nion = 2
        # Define charges for each ion (Zₐ)
        q = np.array([1.0, -1.0], dtype=np.float64)
        # Define positions (fractional coordinates) as a (3 x nion) array.
        taus = np.array([
            [0.0, 0.5],    # x-coordinates (fractional)
            [0.0, -0.5],   # y-coordinates (fractional)
            [0.0, 0.5]     # z-coordinates (fractional)
        ], dtype=np.float64)

    ### CsCl setting
    if structure == "CsCl":
        # Directly define lattice vectors, number of ions, charges, and positions.
        a1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        a2 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        a3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        nion = 2
        # Define charges for each ion (Zₐ)
        q = np.array([1.0, -1.0], dtype=np.float64)
        # Define positions (fractional coordinates) as a (3 x nion) array.
        taus = np.array([
            [0.0, 0.5],    # x-coordinates (fractional)
            [0.0, 0.5],    # y-coordinates (fractional)
            [0.0, 0.5]     # z-coordinates (fractional)
        ], dtype=np.float64)

    # Set Gmax and error parameters.

    Gmax = 30.0
    Gmax = float(input("Enter max G size (e.g. 30): "))
    error = 1e-4
    params = compute_ewald_params(a1, a2, a3, Gmax, error, q)

    # First, construct the metric tensor G from a1, a2, a3.
    G_mt=compute_metric_tensor(lattice_vectors)
    # Compute the Ewald summation energy.
    energy = ewaldsum(nion, taus, q, params,G_mt)
    print(f"\n{structure}, Ewald sum:", energy)

    # Compute the distance between the cation and anion using the metric tensor.
    # Compute the difference in fractional coordinates.
    delta = taus[:, 1] - taus[:, 0]
    # The squared distance is given by delta^T * G * delta.
    d = math.sqrt(delta.T @ G_mt @ delta)*alat
    print("Distance between cation and anion, d:", d)

    # Using the relation: energy = e^2 * q^2 * Madelung_const / d,
    # with e^2 = 2 (atomic units) and q^2 = (1.0)^2, solve for Madelung_const.
    e2 = 2  # In atomic units.
    Madelung_const = abs(energy) * d / (e2 * (q[0]**2))/alat
    print("Madelung constant: ", Madelung_const)
    print("Madelung energy: ", -e2*Madelung_const*13.605/(d)," eV\n")

if __name__ == "__main__":
    main()

