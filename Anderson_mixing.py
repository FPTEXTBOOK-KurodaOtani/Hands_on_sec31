import numpy as np
import matplotlib.pyplot as plt

"""

Solves the self-consistent equation m = tanh(m*zJ/(kB*T))
which is the mean–field equation for the magnetization.

# Here's the intuition:
#   - m represents the average magnetization (the net magnetic moment per spin).
#   - The factor zJ is the effective coupling (with z being the coordination number and J the interaction strength),
#     and kB*T is the thermal energy.
#
# The equation tells you that each spin “feels” an effective magnetic field proportional to m,
# and its average alignment is given by the hyperbolic tangent of the ratio of this field to the thermal energy.
#
# What happens when you change the temperature?
#   - Above the critical temperature (Tc = zJ/kB), thermal fluctuations dominate. 
#     The only solution is m = 0, meaning no net magnetization.
#
#   - Below Tc, the system can lower its free energy by aligning spins, and a nonzero magnetization (m ≠ 0)
#     appears continuously. Near Tc, the magnetization grows roughly as (Tc - T)^(1/2), which is a hallmark
#     of a continuous (second-order) phase transition.

"""


def f(m, z, J, T):
    """
    Computes tanh(m*zJ/(kB*T)).

    Parameters:
        m (float): Current value of m.
        z (float): Coordination number.
        J (float): Interaction strength.
        T (float): Temperature.

    Returns:
        float: The value of tanh(m*zJ/(kB*T)).
    """
    return np.tanh(m * z * J / (T))

def simple_mixing(m_init,z, J, T, alpha=0.1, tol=1e-8, max_iter=10000):
    """
    Solves the self-consistent equation m = tanh(m*zJ/(kB*T)) using simple mixing.
    Records the residual (in log10 scale) at each iteration.

    """
    m_in = 1.0
    log_residual = []

    for i in range(max_iter):
        m_out = f(m_in, z, J, T)
        m_new = (1 - alpha) * m_in + alpha * m_out
        err = abs(m_new - m_in)
        log_residual.append(np.log10(err))
        if err < tol:
            print(f"Simple mixing converged after {i} iterations.")
            break
        m_in = m_new

    if err >= tol:
        print("Simple mixing did not converge within the maximum number of iterations.")
    return m_new, log_residual

def Anderson_mixing(m_init,z, J, T, alpha=0.1, tol=1e-8, max_iter=10000):
    """
    Solves the self-consistent equation m = tanh(m*zJ/(kB*T)) using a variant of Anderson mixing.
    Records the residual (in log10 scale) at each iteration.

    """
    # Initial guesses
    m_in2 = m_init
    m_in = f(m_in2, z, J, T)
    log_residual = []
    err= abs(m_in - m_in2)
    log_residual.append(np.log10(err))
    for i in range(max_iter):
        m_out = f(m_in, z, J, T)
        F1 = m_in - m_in2 # F(i-1)
        F2 = m_out - m_in # F(i)

        # Avoid division by zero
        if abs(F1 - F2) < 1e-12:
            print("Difference too small; stopping iteration.")
            break

        # Compute the mixing coefficient beta (scalar case)
        beta = (F2 * (F2 - F1)) / ((F1 - F2)**2)
        # Form intermediate mixed values
        m_out_b = (1 - beta) * m_out + beta * m_in
        m_in_b  = (1 - beta) * m_in + beta * m_in2

        # Anderson mixing update
        m_new = alpha * m_out_b + (1 - alpha) * m_in_b

        err = abs(m_new - m_in)
        log_residual.append(np.log10(err))

        if err < tol:
            print(f"Anderson mixing converged after {i} iterations.")
            break

        # Update previous iterates for the next loop
        m_in2 = m_in
        m_in = m_new

    if err >= tol:
        print("Anderson mixing did not converge within the maximum number of iterations.")
    return m_new, log_residual

if __name__ == '__main__':
    # Set parameters (modify as needed)
    z = 6      # Example: coordination number (e.g., 6 nearest neighbors)
    J = 1.0    # Interaction strength
    T = 5.9    # Temperature T= z*J is transition temp. 
    alpha = 0.1  # Mixing parameter
    #m_init=0.1  # Initial guesses
    m_init=1.0  # Initial guesses

    print("Temperature :", T,"\n")
    # Solve using simple mixing and retrieve log residuals
    m_solution_simple, log_res_simple = simple_mixing(m_init,z, J, T, alpha=alpha)
    print("Calculated m (simple mixing) =", m_solution_simple,"\n")

    # Solve using Anderson mixing and retrieve log residuals
    m_solution_anderson, log_res_anderson = Anderson_mixing(m_init,z, J, T, alpha=alpha)
    print("Calculated m (Anderson mixing) =", m_solution_anderson,"\n")

    # Plot both convergence histories in the same figure
    plt.figure(figsize=(8, 5))
    plt.plot(log_res_simple, label="Simple Mixing", marker='o',markersize=1,linewidth=3)
    plt.plot(log_res_anderson, label="Anderson Mixing", marker='s',markersize=1,linewidth=3)
    plt.xlabel("Iteration")
    plt.ylabel("log10(Error)")
    plt.title("Convergence Comparison")
    plt.legend()
    plt.grid(True)
    plt.show()

