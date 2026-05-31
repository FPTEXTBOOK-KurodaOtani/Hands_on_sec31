#!/usr/bin/env python3
"""
Please note that you need "pip install scikit-image" first.
This script calculates and visualizes the electronic band structure and density of states (DOS)
for a simple cubic lattice with anisotropic hopping parameters (tx, ty, tz). The main features
of the program include:

1. Band Structure Plot:
   - Computes the energy dispersion E(k) = 2*tx*cos(kx*a) + 2*ty*cos(ky*a) + 2*tz*cos(kz*a)
     along a high-symmetry k-path in the Brillouin zone.
   - Interpolates linearly between high-symmetry points along the path.
   - Calculates the Fermi velocity (the gradient magnitude of the energy dispersion).
   - Plots the band structure with line segments colored according to the Fermi velocity.
   - Draws a horizontal dashed line at the Fermi energy level, defined as the minimum energy
     along the path plus a given offset (efermi).

2. Density of States (DOS) Histogram:
   - Constructs a full 3D k-grid over the Brillouin zone with a specified resolution.
   - Computes the energy at each k-point using the dispersion relation.
   - Bins the energy values to create a histogram representing the DOS.
   - Plots the DOS histogram alongside the band structure plot with aligned energy axes.

3. Fermi Surface (Constant-Energy Contour):
   - Generates a constant-energy contour plot in the kx–ky plane at a fixed kz (kz_fixed).
   - Plot 3D Fermi Surface

"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from skimage import measure
from mpl_toolkits.mplot3d import Axes3D  # Required for 3D plotting

# Parameters
tx = -1.0       # Hopping parameter along x
ty = -1.0       # Hopping parameter along y
tz = -1.0       # Hopping parameter along z
a = 1.0         # Lattice constant
efermi = 4     # Fermi energy offset; e.g., E0 = energies.min() + efermi
kz_fixed = 0.0  # kz position for Fermi surface

def energy(k):
    """Dispersion: E(k) = 2*tx*cos(kx*a) + 2*ty*cos(ky*a) + 2*tz*cos(kz*a)"""
    kx, ky, kz = k
    return 2*tx*np.cos(kx*a) + 2*ty*np.cos(ky*a) + 2*tz*np.cos(kz*a)

def fermi_velocity(k):
    """Fermi velocity magnitude: v_F = |∇_k E|"""
    kx, ky, kz = k
    return a * np.sqrt((2*tx*np.sin(kx*a))**2 + (2*ty*np.sin(ky*a))**2 + (2*tz*np.sin(kz*a))**2)

def interpolate_path(points, n_points):
    """
    Interpolate linearly between given high-symmetry points.
    
    Parameters:
      points: List of k-points (each is an array-like of shape (3,))
      n_points: Number of points per segment
      
    Returns:
      k_path: (N x 3) array of interpolated k-points.
      dist: Cumulative distances along the path.
    """
    k_path = []
    dist = [0.0]
    for i in range(len(points) - 1):
        start = np.array(points[i])
        end = np.array(points[i+1])
        # Generate n_points points; include the endpoint on the last segment only.
        seg = [start + (end - start)*t for t in np.linspace(0, 1, n_points, endpoint=(i == len(points)-2))]
        if i < len(points)-2:
            seg = seg[:-1]  # Omit endpoint except for the last segment.
        for k in seg:
            if k_path:
                dk = np.linalg.norm(k - k_path[-1])
                dist.append(dist[-1] + dk)
            k_path.append(k)
    return np.array(k_path), np.array(dist)

def main():
    # Define high-symmetry points for a simple cubic lattice.
    # Path: Gamma -> X -> M -> R -> Gamma -> M.
    X1     = np.array([0.0, 0.0,np.pi])
    Gamma = np.array([0.0, 0.0, 0.0])
    X2     = np.array([np.pi, 0.0, 0.0])
    M     = np.array([np.pi, np.pi, 0.0])
    R     = np.array([np.pi, np.pi, np.pi])
    high_sym_points = [X1,Gamma,X2, M, R, Gamma, M]
    labels = ['X1','$\Gamma$', 'X2', 'M', 'R', '$\Gamma$', 'M']

    # Number of interpolation points per segment along the k-path.
    n_interp = 100
    k_path, k_dist = interpolate_path(high_sym_points, n_interp)

    # Compute energies and Fermi velocities along the path.
    energies = np.array([energy(k) for k in k_path])
    vF = np.array([fermi_velocity(k) for k in k_path])
    vF_mid = 0.5*(vF[:-1] + vF[1:])  # Mid-segment Fermi velocities.

    # Define the Fermi energy level: here as the minimum energy plus the offset.
    E0 = energies.min() + efermi

    # Prepare the band structure segments for a colored line collection.
    points = np.array([k_dist, energies]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    # Create a combined figure with two subplots:
    # Left subplot for the band structure and right subplot for the DOS histogram.
    fig, (ax1, ax_dos) = plt.subplots(1, 2, figsize=(16, 6))

    # ----------------------- Band Structure Plot -----------------------
    lc = LineCollection(segments, cmap='viridis',
                        norm=plt.Normalize(vmin=vF_mid.min(), vmax=vF_mid.max()))
    lc.set_array(vF_mid)
    lc.set_linewidth(2)
    ax1.add_collection(lc)
    ax1.set_xlim(k_dist.min(), k_dist.max())
    ax1.set_ylim(energies.min()-0.5, energies.max()+0.5)
    ax1.set_xlabel("k-path distance")
    ax1.set_ylabel("Energy (eV)")
    ax1.set_title("Band Structure with Fermi Velocity Color Coding")
    cbar = plt.colorbar(lc, ax=ax1, label="Fermi velocity")

    # Set x-ticks at the high-symmetry points (using cumulative distances).
    tick_positions = []
    cum = 0.0
    tick_positions.append(0.0)
    for i in range(1, len(high_sym_points)):
        dk = np.linalg.norm(high_sym_points[i] - high_sym_points[i-1])
        cum += dk
        tick_positions.append(cum)
    ax1.set_xticks(tick_positions)
    ax1.set_xticklabels(labels)
    # Draw a horizontal dashed line at E0.
    ax1.axhline(E0, color='k', linestyle='--', linewidth=1.5, label="E$_0$")

    # ----------------------- Density of States (DOS) Histogram -----------------------
    # Create a full 3D k-grid over the Brillouin zone.
    Nk = 300  # Number of points along each k-direction
    kx_vals_full = np.linspace(-np.pi, np.pi, Nk)
    ky_vals_full = np.linspace(-np.pi, np.pi, Nk)
    kz_vals_full = np.linspace(-np.pi, np.pi, Nk)
    KX_full, KY_full, KZ_full = np.meshgrid(kx_vals_full, ky_vals_full, kz_vals_full, indexing='ij')

    # Compute energy over the 3D grid.
    E_full = 2*tx*np.cos(KX_full*a) + 2*ty*np.cos(KY_full*a) + 2*tz*np.cos(KZ_full*a)
    E_full = E_full.flatten()

    # Set the number of bins and compute the histogram.
    n_bins = 150
    bins = np.linspace(E_full.min(), E_full.max(), n_bins)
    counts, bin_edges = np.histogram(E_full, bins=bins)
    bin_centers = 0.5*(bin_edges[:-1] + bin_edges[1:])

    # Plot the DOS histogram.
    # The horizontal axis represents the (normalized) number of k-states and the vertical axis represents energy.
    ax_dos.step(counts/(Nk*Nk*Nk), bin_centers, where='mid', color='blue')
    ax_dos.set_xlabel("Number of k-states")
    ax_dos.set_ylabel("Energy (eV)")
    ax_dos.set_title("Density of States Histogram")
    # Align the y-axis (energy) of the DOS plot with that of the band structure plot.
    ax_dos.set_ylim(ax1.get_ylim())

    plt.tight_layout()

    # ----------------------- Constant-Energy Contour (Fermi Surface) -----------------------
    # This plot is created in a separate figure.
    # ----------------------- Constant-Energy Contour (Fermi Surface) -----------------------
    # This plot is created in a separate figure.
    fig2, ax2 = plt.subplots(figsize=(6, 6))
    N_contour = 50
    kx_vals = np.linspace(-np.pi, np.pi, N_contour)
    ky_vals = np.linspace(-np.pi, np.pi, N_contour)
    KX, KY = np.meshgrid(kx_vals, ky_vals)
    E_grid = 2*tx*np.cos(KX*a) + 2*ty*np.cos(KY*a) + 2*tz*np.cos(kz_fixed*a)
    contour = ax2.contour(KX, KY, E_grid, levels=[E0], colors='red', linewidths=3)
    ax2.set_xlabel("kx")
    ax2.set_ylabel("ky")
    ax2.set_title("Fermi Surface (E = {:.2f} eV) at kz = {:.2f}".format(E0, kz_fixed))
    ax2.grid(True)

    # Overlay high-symmetry k-points in the kx-ky plane.
    Gamma_k = np.array([0.0, 0.0])
    X_k     = np.array([np.pi, 0.0])
    M_k     = np.array([np.pi, np.pi])
    high_sym_2d = [M_k, Gamma_k, X_k, M_k]
    high_sym_labels = ['M', '$\Gamma$', 'X', 'M']
    if abs(kz_fixed) < 1e-4:
        for pt, lab in zip(high_sym_2d, high_sym_labels):
            ax2.plot(pt[0], pt[1], 'ko', markersize=8)
            ax2.text(pt[0] + 0.1, pt[1] + 0.1, lab, fontsize=12, color='k')
        pts = np.array(high_sym_2d)
        ax2.plot(pts[:,0], pts[:,1], 'k--', linewidth=1)

    plt.tight_layout()
    plt.show()


    N_contour = 50
    kx_vals_3d = np.linspace(-np.pi, np.pi, N_contour)
    ky_vals_3d = np.linspace(-np.pi, np.pi, N_contour)
    kz_vals_3d = np.linspace(-np.pi, np.pi, N_contour)
    KX3, KY3, KZ3 = np.meshgrid(kx_vals_3d, ky_vals_3d, kz_vals_3d, indexing='ij')

    # Compute the energy on the 3D grid.
    E_full_3d = 2*tx*np.cos(KX3*a) + 2*ty*np.cos(KY3*a) + 2*tz*np.cos(KZ3*a)

    # Determine the grid spacing.
    dx = (2*np.pi) / (N_contour - 1)
    dy = (2*np.pi) / (N_contour - 1)
    dz = (2*np.pi) / (N_contour - 1)

    # Use marching cubes to extract the isosurface at level E0.
    verts, faces, normals, values = measure.marching_cubes(
        E_full_3d, level=E0, spacing=(dx, dy, dz)
    )
    # Shift vertices so that the k-space spans [-π, π] in each direction.
    verts = verts - np.array([np.pi, np.pi, np.pi])

    # Create a 3D plot for the Fermi surface.
    fig3 = plt.figure(figsize=(8, 8))
    ax3 = fig3.add_subplot(111, projection='3d')

    # Plot the isosurface using plot_trisurf.
    ax3.plot_trisurf(verts[:, 0], verts[:, 1], verts[:, 2], triangles=faces,
                     cmap='viridis', lw=1, edgecolor="k", alpha=0.8)
    ax3.set_xlabel("kx")
    ax3.set_ylabel("ky")
    ax3.set_zlabel("kz")
    ax3.set_title("3D Fermi Surface as a Surface (E = {:.2f} eV)".format(E0))
    
    # Set equal aspect ratio for the 3D plot.
    try:
        # For Matplotlib >= 3.3
        ax3.set_box_aspect((1, 1, 1))
    except AttributeError:
        # Manual adjustment for older Matplotlib versions.
        x_limits = ax3.get_xlim3d()
        y_limits = ax3.get_ylim3d()
        z_limits = ax3.get_zlim3d()
        x_range = abs(x_limits[1] - x_limits[0])
        y_range = abs(y_limits[1] - y_limits[0])
        z_range = abs(z_limits[1] - z_limits[0])
        max_range = max([x_range, y_range, z_range])
        mid_x = np.mean(x_limits)
        mid_y = np.mean(y_limits)
        mid_z = np.mean(z_limits)
        ax3.set_xlim3d(mid_x - max_range/2, mid_x + max_range/2)
        ax3.set_ylim3d(mid_y - max_range/2, mid_y + max_range/2)
        ax3.set_zlim3d(mid_z - max_range/2, mid_z + max_range/2)
    
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()
