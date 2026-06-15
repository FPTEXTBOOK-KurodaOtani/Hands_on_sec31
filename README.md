# Basic Python Programs for Electronic Structure and Model Calculations

This repository contains basic Python programs for learning electronic structure, band theory, tight-binding models, pseudopotentials, Hartree-Fock calculations, and self-consistent-field methods.

Each program should be read together with the corresponding section of the textbook. Users are encouraged to modify the input parameters, run the programs, and discuss how the output changes.

## Important notes and disclaimer

Before running any calculation, please carefully check whether the computational cost of the input file is appropriate for the computational resources available to you.

The required computational cost depends on the system size, cutoff energies, k-point mesh, number of bands, convergence criteria, and parallelization settings. Please make sure that the calculation is suitable for your computer, workstation, or supercomputer environment before execution.

The input files and scripts in this repository are provided for educational and hands-on purposes. Although care has been taken in preparing them, we cannot take responsibility for any results, errors, losses, or problems caused by the use of these files.

Users are responsible for checking the validity of the input files, calculation settings, convergence, numerical accuracy, and suitability for their own purpose.


## Quick Setup

Install Python using Miniconda, create a virtual environment, and install the required Python packages before running the programs.

```bash
# 1. Install Miniconda
# Download and install Miniconda from the official website.
# After installation, restart the terminal.

# 2. Create a virtual environment
conda create -n electronic_structure python=3.11
conda activate electronic_structure

# 3. Install basic packages
conda install numpy matplotlib

# 4. Install scikit-image using pip
pip install scikit-image
```

After activating the environment, each Python program can be executed as follows:

```bash
python EmptyLattice.py
```

## Program List

### 1-1. `EmptyLattice.py`

This program calculates the empty-lattice band structure.

Increase the number of reciprocal lattice vectors, `G`, and confirm that the number of bands represented in the calculation increases.

### 1-2. `TBmodel_3DLattice_sband.py`

This program calculates the tight-binding band structure of an `s` orbital on a three-dimensional simple cubic lattice.

It also includes Fermi-surface visualization and density-of-states calculation using a histogram method. Change the hopping integrals in the `x`, `y`, and `z` directions and examine how the system changes from three-dimensional to two-dimensional or one-dimensional. Check the position of the van Hove singularities, the density of states at those points, and the shape of the Fermi surface.

### 1-3. `Free_electron_Bisection.py`

This program plots the density of states of a three-dimensional free-electron system.

It also determines the Fermi energy for a given number of electrons using the bisection method. Increase the number of electrons and confirm how the Fermi energy changes.

### 1-4. `1D_WALLPOT.py`

This program calculates the band structure and eigenstates of a one-dimensional atomic chain with a rectangular potential.

Change the depth of the potential and examine how the band dispersion and eigenstates change. Also check how the real-space eigenstate changes when the k-point is varied. For higher band indices, observe that the number of nodes in the wavefunction increases and consider why the probability density tends to become more uniform.

### 1-5. `AshcroftPS_Al.py`

This program calculates the band structure of FCC Al using the Ashcroft local pseudopotential.

Change the cutoff radius, `r_c`, and examine how the electronic structure changes.

### 1-6. `TBmodel_Si.py`

This program calculates the band structure of diamond-structure Si using a tight-binding model.

The Hamiltonian includes two atoms and `sp3` orbitals. Compare the result with a DFT band structure. Increase the energy difference

```math
Delta epsilon_sp = epsilon_p - epsilon_s
```

and examine how the band gap changes.

Note that the tight-binding model does not include many high-energy orbitals, so the conduction bands are generally harder to reproduce accurately than in DFT.

### 1-7. `Empirical_PS_Si_GaAs.py`

This program calculates the band structures of diamond Si and GaAs using the empirical pseudopotential method.

The pseudopotential form factors are based on the method of Cohen and co-workers. Compare the results with DFT calculations and examine how the band gap changes.

### 1-8. `Ewald.py`

This program calculates the Madelung constant using the Ewald method.

Calculate and compare the Madelung constants and electrostatic energies of NaCl and CsCl. Change the number of reciprocal lattice vectors, `G_m`, and examine how the result converges.

### 1-9. `2sites_Hubbard.py`

This program calculates the eigenvalues and eigenstates of the two-site Hubbard model.

Read the implementation of the operators using Kronecker products. Change the on-site Coulomb interaction, `U`, and examine how the eigenvalues and eigenstates change.

### 1-10. `H_He_atom_HF.py`

This program performs Hartree-Fock calculations for H and He atoms.

The radial Hartree-Fock equation is solved using the Numerov method. For the H atom, there are no Hartree and exchange terms from other electrons. Compare the relation between the eigenenergy, principal quantum number `N`, and angular momentum quantum number `L` for H and He atoms.

### 1-11. `Anderson_mixing.py`

This program compares simple linear mixing and Anderson mixing for self-consistent calculations.

The example self-consistent equation is the mean-field equation of the classical Ising model:

```math
m_s = tanh(z J m_s / k_B T)
```

Near the transition temperature,

```math
T_c = z J / k_B
```

the convergence becomes slow. Compare how the convergence behavior changes depending on the mixing method. Also change the initial value of `m_s` and consider why different initial values may converge to different solutions.

### 1-12. `LDA_PS_Si.py`

This program performs a first-principles pseudopotential DFT calculation for diamond-structure Si.

The method is based on a local pseudopotential approach and does not include nonlocal pseudopotential terms. The program calculates the Si band structure, Monkhorst-Pack special k-points, irreducible k-points, and the density of states using Gaussian smearing.

The exchange-correlation functional is LDA. Change the exchange parameter, `alpha`, and examine how the band gap changes.

## Suggested Workflow

For each program:

1. Read the corresponding textbook section.
2. Run the original Python program.
3. Change one input parameter at a time.
4. Compare the output figures or numerical results.
5. Discuss the physical reason for the change.

## Notes

These programs are intended for educational purposes. They are simplified models and may not reproduce quantitative experimental values in all cases. The main goal is to understand the physical meaning of each term in the Hamiltonian, potential, or self-consistent equation.
