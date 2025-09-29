import numpy as np
import matplotlib.pyplot as plt

"""

This program computes 
the Fermi energy of
3D free electron system
for a given number of electrons 
by numerically solving the equation:

D_val = 2*Omega0 / (4 * np.pi**2) * (2 * me / hbar**2)**(3/2)
         * np.sqrt(e_vals)

Ne=  2*Omega0 / (6 * np.pi**2) * (2 * me / hbar**2)**(3/2)
     * e_vals**(3/2)

2 for spin degeneracy

The Fermi energy is obtained using the bisection method.
After computing e_F, the program plots the density of states D(e) versus energy e,
with a vertical dashed line indicating the computed Fermi energy.

"""

### INPUT PARAMETER########
try:
    Ne = float(input("Number of electrons: > "))
except Exception as e:
    raise ValueError("Invalid Ne input") from e
if Ne <= 0.0:
    raise ValueError("wrong Ne")


Omega0 = 1000        # System volume (assuming simple cubic with a=10 Bohr ) 
# Constants (using normalized units for simplicity)
me = 0.5            # Electron mass
hbar = 1.0          # Reduced Planck's constant

# Coefficient in the density of states D(ε)
D_coef = 2*Omega0 / (4 * np.pi**2) * (2 * me / hbar**2)**(3/2)
# Coefficient from the integration (electron number as a function of ε_F)
A = 2*Omega0 / (6 * np.pi**2) * (2 * me / hbar**2)**(3/2)


#### Bisection search ###############################################################

# Define the integrated density of states (number of electrons as a function of ε)
def integrated_D(eps):
    return A * eps**(3/2)

# Define the function for which we want to find the root:
# f(ε_F) = integrated_D(ε_F) - Ne = 0
def f(eps):
    return integrated_D(eps) - Ne

# Set initial bracket for the bisection method (ε from 0 to a sufficiently large value)
a, b = 0.0, 100.0
tol = 1e-4  # Tolerance for convergence
ncount=0
c = (a + b) / 2

if f(a) * f(c) > 0:
    raise ValueError("f(a) * f(c) > 0")

while abs(f(c)) > tol:
    c = (a + b) / 2
    ncount+=1
    if f(c) == 0:
        e_F = c
        break
    elif f(c) < 0:  # update bracket
        a = c 
    else:
        b = c
e_F = c
print( integrated_D(e_F))
#######################################################################################



print(f"bisection search was done ({ncount} step)")
print("Computed Fermi energy ε_F (eV) =", e_F*13.6058)

# Define the range for plotting the density of states (up to 1.5 times ε_F)
e_vals = np.linspace(0, e_F * 1.5, 400)*13.6058
D_vals = D_coef * np.sqrt(e_vals)/13.6058

plt.figure(figsize=(8,6))
plt.plot(e_vals, D_vals, label=r'$D(\varepsilon)$')
plt.axvline(x=e_F*13.6058, color='r', linestyle='--', label=r'$\varepsilon_F$')
plt.xlabel(r'$\varepsilon$ (eV)')
plt.ylabel(r'$D(\varepsilon)$')
plt.title("Density of States and Fermi Energy")
plt.legend()
plt.grid(True)
plt.show()

