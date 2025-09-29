#!/usr/bin/env python3
"""

Hartree-Fock calculation for a Helium-like atom with an initial Hydrogen atom case.

For the hydrogen atom, no Hartree/exchange potential is used and Z is set to 1.

For hydrogen, the program calculates eigenenergies and radial wave functions for
all states with principal quantum number up to a given maximum.
Then, the helium-like (Z = 2) calculation is performed with SCF iterations.

"""

import numpy as np
import math
import sys
import matplotlib.pyplot as plt

def do_mesh(zmesh, xmin, dx, mesh):
    """
    Initialize the logarithmic mesh.
    
    r(i)   = exp(xmin + dx * i) / zmesh  
    sqr(i) = sqrt(r(i))  
    r2(i)  = r(i)^2  
     
    The mesh runs from 0 to mesh (mesh+1 points).
    """
    r   = np.zeros(mesh+1, dtype=np.float64)
    sqr = np.zeros(mesh+1, dtype=np.float64)
    r2  = np.zeros(mesh+1, dtype=np.float64)
    for i in range(mesh+1):
        x = xmin + dx * i
        r[i]   = np.exp(x) / zmesh
        sqr[i] = np.sqrt(r[i])
        r2[i]  = r[i]**2
    print("\nRadial grid information:")
    print(" dx = {:.6f}, xmin = {:.6f}, zmesh = {:.6f}".format(dx, xmin, zmesh))
    print(" mesh = {:d}, r(0) = {:.6f}, r(mesh) = {:.6f}".format(mesh, r[0], r[-1]))
    return r, sqr, r2

def init_pot(Z, r):
    """
    Initialize the external (Coulomb) potential.
    
    V_coulomb(i) = -2.0 * Z / r(i)
    
    Also outputs the result to file "pot.out" (initial state).
    """
    vpot = -2.0 * Z / r
    with open("pot.out", "w") as f:
        f.write("#       r             V(r)\n")
        for ri, vp in zip(r, vpot):
            f.write("{:.6f} {:.6f}\n".format(ri, vp))
    return vpot

def rho_of_r(mesh, r, r2, y):
    """
    Compute the electron density rho.
    
    rho = nelec * y^2 * r / (fpi * r2)
    """
    nelec = 2.0
    pi = np.pi
    fpi = 4.0 * pi
    rho = nelec * y**2 * r / (fpi * r2)
    return rho

def v_of_rho(mesh, dx, r, r2, rho):
    """
    Compute the Hartree + exchange potential and energy.
    
    1) Integrate the charge contained within a sphere to compute the electric field:
       vhx(i) = e2 * charge / r2(i)
       
    2) Integrate the electric field (from infinity to r) to obtain the potential and then 
       compute the energy (ehx).
       
    Finally, scale such that the exchange term cancels exactly half of the Hartree contribution.
    
    The function returns vhx and ehx, where the effective potential (Hartree + exchange) 
    is given by vhx. In the He model, the pure Hartree potential can be recovered as V_H = 2*vhx 
    and the exchange potential as V_x = -vhx.
    """
    pi = np.pi
    fpi = 4.0 * pi
    e2 = 2.0  # In atomic (Ry) units
    vhx = np.zeros(mesh+1, dtype=np.float64)
    charge = 0.0
    for i in range(mesh+1):
        charge += rho[i] * fpi * r2[i] * r[i] * dx
        vhx[i] = e2 * charge / r2[i]
    print("Check: total charge = {:.6f}".format(charge))
    ehx = 0.0
    vhx[mesh] = e2 * charge / r[mesh]
    for i in range(mesh-1, -1, -1):
        vhx[i] = vhx[i+1] + vhx[i] * r[i] * dx
        ehx += vhx[i] * rho[i] * fpi * r2[i] * r[i] * dx
    ehx = ehx / 2.0
    # Scale such that exchange cancels exactly half of the Hartree term:
    ehx = 0.5 * ehx
    vhx = 0.5 * vhx
    return vhx, ehx

def solve_sheq(n, l, mesh, dx, r, sqr, r2, vpot, Z):
    """
    Solve the radial Schrödinger equation using the Numerov method.
    
    This function computes the eigenenergy and corresponding radial wave function for a 
    bound state (specified by the principal quantum number n and the angular momentum l) 
    in a spherically symmetric potential V(r). The radial Schrödinger equation is written 
    in terms of the scaled wave function y(r) = r * R(r), which satisfies:
    
        y''(r) = f(r) * y(r)
    
    with f(r) defined (in atomic units) as:
    
        f(r) = -2 [E - V(r)] + l(l+1)/r^2.
    
    In our numerical method, the following steps are performed:
    
    1. An initial guess for the eigenenergy E is made. Then, an array f is computed using
       a finite difference scheme:
       
           f[i] = (dx^2/12) * [ (l+0.5)^2 + r[i]^2 * (V(r[i]) - E) ].
       
       For convenience in the Numerov integration, f is then replaced by (1 - f).
    
    2. The initial conditions for y(r) near the origin are set based on the known 
       asymptotic behavior:
       
           y(r) ~ r^(l+1) * [1 - 2*Z*r/(2*l+2)] / sqrt(r),
       
       which ensures the correct behavior at r → 0.
    
    3. An outward integration is performed from small r up to the classical turning 
       point. The turning point is identified as the index where f(r) changes sign.
       During this integration, the number of nodes (zero-crossings) in the wave function 
       is counted and compared with the expected value (n - l - 1).
    
    4. An inward integration is then performed from the outer boundary (where a boundary 
       condition, e.g. y(mesh)=dx, is imposed) back toward the turning point.
    
    5. The outward and inward solutions are matched at the turning point (icl) by 
       scaling one solution relative to the other.
    
    6. A "cusp" derivative is computed at the matching point, and its discrepancy 
       (de) is used as a perturbative correction to update the eigenenergy E.
    
    7. The above process is iterated until the energy correction |de| is less than a 
       specified tolerance (eps), or until a maximum number of iterations is reached.
    
    Parameters:
      n    : Principal quantum number (determines the expected number of nodes: n - l - 1)
      l    : Angular momentum quantum number
      mesh : Last index of the mesh (the mesh has mesh+1 points, indices 0 to mesh)
      dx   : Step size in the logarithmic variable x (where x = ln(r * zmesh))
      r, sqr, r2 : Arrays containing the radial coordinate r, its square root, and r^2 
                   on the logarithmic mesh
      vpot : Array of the external potential V(r)
      Z : Nuclear charge (used in the asymptotic initial conditions)
      
    Returns:
      e_val : Eigenvalue (energy) corresponding to the bound state
      y     : Normalized radial wave function (array of length mesh+1), where y(r) = r * R(r)
    
    The algorithm uses a variant of the Numerov method with iterative energy correction 
    based on the mismatch of the derivative (cusp condition) at the classical turning point.
    """

    maxiter = 100
    eps = 1.0e-10
    ddx12 = dx * dx / 12.0
    sqlhf = (l + 0.5)**2
    x2l2 = 2 * l + 2

    eup = vpot[mesh]
    elw = np.min(sqlhf / r2 + vpot)
    if (eup - elw) < eps:
        print(elw, eup)
        raise ValueError("solve_sheq: lower and upper bounds are equal")
    e_val = 0.5 * (elw + eup)

    f = np.zeros(mesh+1, dtype=np.float64)
    y = np.zeros(mesh+1, dtype=np.float64)
    for kkk in range(1, maxiter+1):
        icl = -1
        f[0] = ddx12 * (sqlhf + r2[0] * (vpot[0] - e_val))
        for i in range(1, mesh+1):
            f[i] = ddx12 * (sqlhf + r2[i] * (vpot[i] - e_val))
            if f[i] == 0.0:
                f[i] = 1.0e-20
            if f[i] * f[i-1] < 0:
                icl = i
        if icl < 0 or icl >= mesh - 2:
            eup = e_val
            e_val = 0.5 * (eup + elw)
            continue
        # Modify f for Numerov: f becomes 1 - f
        f = 1.0 - f
        y[:] = 0.0
        nodes = n - l - 1  # Expected number of nodes
        # Set initial conditions (first two points)
        y[0] = (r[0]**(l+1) * (1.0 - 2.0 * Z * r[0] / x2l2)) / sqr[0]
        y[1] = (r[1]**(l+1) * (1.0 - 2.0 * Z * r[1] / x2l2)) / sqr[1]
        ncross = 0
        for i in range(1, icl):
            if i + 1 > mesh:
                break
            y[i+1] = ((12.0 - 10.0 * f[i]) * y[i] - f[i-1] * y[i-1]) / f[i+1]
            if y[i] * y[i+1] < 0:
                ncross += 1
        fac = y[icl]
        if ncross != nodes:
            if ncross > nodes:
                eup = e_val
            else:
                elw = e_val
            e_val = 0.5 * (eup + elw)
            continue
        # Set last two points for inward integration
        y[mesh] = dx
        y[mesh-1] = ((12.0 - 10.0 * f[mesh]) * y[mesh]) / f[mesh-1]
        for i in range(mesh-1, icl, -1):
            y[i-1] = ((12.0 - 10.0 * f[i]) * y[i] - f[i+1] * y[i+1]) / f[i-1]
            if y[i-1] > 1.0e10:
                for j in range(mesh, i-2, -1):
                    y[j] = y[j] / y[i-1]
        fac = fac / y[icl]
        y[icl:mesh+1] = y[icl:mesh+1] * fac
        # Normalize: compute norm = sqrt(\int y^2 r2 dx)
        norm = 0.0
        for i in range(mesh+1):
            norm += y[i] * y[i] * r2[i] * dx
        norm = math.sqrt(norm)
        y = y / norm
        # Evaluate the cusp at the matching point icl
        ycusp = (y[icl-1] * f[icl-1] + f[icl+1] * y[icl+1] + 10.0 * f[icl] * y[icl]) / 12.0
        dfcusp = f[icl] * (y[icl] / ycusp - 1.0)
        de = (dfcusp / ddx12) * (ycusp * ycusp) * dx
        if de > 0.0:
            elw = e_val
        if de < 0.0:
            eup = e_val
        e_val = max(min(e_val + de, eup), elw)
        if abs(de) < eps:
            print("solve_sheq: Convergence achieved at iter #", kkk, " de = ", de)
            break
    else:
        if abs(de) > 1.0e-10:
            if ncross != nodes:
                print(e_val, elw, eup, ncross, nodes, icl)
            else:
                print(e_val, de)
            raise RuntimeError("solve_sheq: too many iterations")
    return e_val, y

def main():
    # Common mesh parameters
    rmax  = 100.0
    xmin  = -8.0
    dx    = 0.01
    # Determine the number of mesh points:
    # mesh = (log(zmesh*rmax) - xmin)/dx. We'll use the same mesh size for both cases.
    # For initial estimation we use zmesh = 1 (for hydrogen) and then later update.
    mesh = int((np.log(100.0) - xmin) / dx)

    #####################################################
    # Hydrogen atom calculation (Z = 1, no Hartree/exchange)
    #####################################################
    print("\nHydrogen atom calculation (Z = 1, no Hartree/exchange potentials)")
    Z_h = 1.0
    zmesh_h = Z_h  # For hydrogen, set zmesh equal to Z (i.e. 1)
    r_h, sqr_h, r2_h  = do_mesh(zmesh_h, xmin, dx, mesh)
    vpot_h = init_pot(Z_h, r_h)  # For hydrogen, V = -2*1/r = -2/r
    # For hydrogen, no SCF iteration is needed; use the external potential as the self-consistent potential.
    vscf_h = np.copy(vpot_h)

    # Compute additional hydrogen states:
    n_max_h = int(input("Enter maximum principal quantum number n for hydrogen additional states (e.g. 3) > "))
    plt.figure(figsize=(8,6))
    for n_val in range(1, n_max_h + 1):
        for l_val in range(0, n_val):
            try:
                e_new, y_new = solve_sheq(n_val, l_val, mesh, dx, r_h, sqr_h, r2_h, vscf_h, Z_h)
            except Exception as ex:
                print(f"Hydrogen state n={n_val}, l={l_val} did not converge: {ex}")
                continue
            # Compute rR(r) = y * sqrt(r)
            rR = y_new * sqr_h
            # Check if at r ~ 40 the wave function is negative; if so, flip its sign.
            idx = np.searchsorted(r_h, 40)
            if idx < len(r_h) and rR[idx] < 0:
                rR = -rR
            plt.plot(r_h, rR, label=f"H n={n_val}, l={l_val}, e={e_new:.4f}")
            print("Hydrogen eigenvalue n={} l={} = {:.6f}".format(n_val, l_val, e_new))
    plt.xlabel("r")
    plt.ylabel("rR(r)")
    plt.title("Hydrogen Atom: Radial Wave Functions (rR)")
    plt.legend(fontsize=16)
    plt.grid(True)
    plt.tight_layout()
    plt.xlim(0, 40)
    plt.show()

    #####################################################
    # Helium-like calculation (Z = 2, with SCF iteration)
    #####################################################
    print("\nHelium-like atom calculation (Z = 2)")
    # Request the mixing parameter beta for the SCF iteration.
    beta = 0.2
    Z = 2.0
    zmesh = Z  # For helium-like case, set zmesh = 2.
    r, sqr, r2  = do_mesh(zmesh, xmin, dx, mesh)
    vpot = init_pot(Z, r)
    # Initial self-consistent potential is set to the external potential.
    vscf = np.copy(vpot)
    # Ground state configuration for Helium-like atoms is (1s)^2 (n=1, l=0)
    n = 1
    l = 0
    max_scf_iter = 100
    pi = np.pi
    fpi = 4.0 * pi

    # SCF iteration loop
    converged = False
    nconv = 0
    tol = 0.0001
    for iter in range(1, max_scf_iter+1):
        nconv += 1
        print(f"## SCF iteration # {nconv}")
        e, y = solve_sheq(n, l, mesh, dx, r, sqr, r2, vscf, Z)
        rho = rho_of_r(mesh, r, r2, y)
        vhx, ehx = v_of_rho(mesh, dx, r, r2, rho)
        evion = 0.0
        ekin  = 2.0 * e
        for i in range(mesh+1):
            evion += vpot[i] * rho[i] * fpi * r2[i] * r[i] * dx
            ekin  -= vscf[i] * rho[i] * fpi * r2[i] * r[i] * dx
        deltav = vpot + vhx - vscf
        vscf = vscf + beta * deltav  # update potential 
        del_val = 0.0
        for i in range(mesh+1):
            del_val += deltav[i] * rho[i] * fpi * r2[i] * r[i] * dx
        # Calculate total energy 2*e for spin degeneracy
        etot  = 2 * e - ehx + del_val
        etot1 = ekin + evion + ehx
        print(" Total energy            = {:.6f}  {:.6f}".format(etot, etot1))

        if abs(del_val) < tol:
            converged = True
            break

    if converged:
        print(f"\nSCF Convergence has been achieved in {nconv} steps \n")
        print(" eigenvalue   = {:.6f}".format(e))
        print(" Eigenvalue energy       = {:.6f}".format(2 * e))
        print(" Kinetic energy          = {:.6f}".format(ekin))
        print(" External pot. energy    = {:.6f}".format(evion))
        print(" Hartree+Exchange energy = {:.6f}".format(ehx))
        print(" Virial check            = {:.6f}".format(-(evion+ehx)/ekin))
        print(" Total energy            = {:.6f}  {:.6f}".format(etot, etot1))

        # --- Plot external Hartree potential ---
        plt.figure(figsize=(8,6))
        plt.plot(r, vpot, label="External Potential (vpot)")
        plt.plot(r, 2*vhx, label="2*vhx (Hartree)")
        plt.plot(r, -vhx, label="-vhx (Exchange)")
        plt.plot(r, vhx, label="vhx (Exchange+Hartree)")
        plt.plot(r, vhx+vpot, label="vpot+vhx (Effective potential)")
        plt.xlabel("r")
        plt.ylabel("Potential")
        plt.title("Helium-like Atom: External and Hartree+Exchange Potentials")
        plt.legend(fontsize=16)
        plt.grid(True)
        plt.tight_layout()
        plt.xlim(0, 40)
        plt.ylim(-5, 7)
        plt.show()

    else:
        print("WARNING: SCF Convergence not achieved after", max_scf_iter, "iterations")

    # Compute additional helium-like states:
    n_max = int(input("Enter maximum principal quantum number n for helium additional states (e.g. 3 )> "))
    plt.figure(figsize=(8, 6))
    for n_val in range(1, n_max + 1):
        for l_val in range(0, n_val):
            try:
                e_new, y_new = solve_sheq(n_val, l_val, mesh, dx, r, sqr, r2, vscf, Z)
            except Exception as ex:
                print(f"Helium state n={n_val}, l={l_val} did not converge: {ex}")
                continue
            # Compute rR(r) = y * sqrt(r)
            rR = y_new * sqr
            # Check if at r ~ 40 the wave function is negative; if so, flip its sign.
            idx = np.searchsorted(r, 40)
            if idx < len(r) and rR[idx] < 0:
                rR = -rR
            plt.plot(r, rR, label=f"He n={n_val}, l={l_val}, e={e_new:.4f}")
            print("Helium eigenvalue n={} l={} = {:.6f}".format(n_val, l_val, e_new))
    plt.xlabel("r")
    plt.ylabel("rR(r)")
    plt.title("Helium-like Atom: Radial Wave Functions (rR)")
    plt.legend(fontsize=16)
    plt.grid(True)
    plt.tight_layout()
    plt.xlim(0, 40)
    plt.show()

if __name__ == "__main__":
    main()

