import numpy as np
from itertools import product,combinations

def create_smallest_operator_mat():
    """
    Generate operators for the smallest space (a two-state system [spin 1/2]).
    'cdag'     : Creation operator.
    'c_t' : Annihilation operator (transpose of the creation operator).
    'Id'            : 2×2 identity matrix.
    'Sm'            : Phase matrix for anticommutation.
    """

    #--Creation operator
    cdag =  np.array([[0, 0], [1, 0]])

    #--Annihilation operator (transpose of the creation operator)
    c_t =  np.array([[0, 1], [0, 0]])

    #--Identity matrix
    Id = np.identity(2)

    #--Sign matrix to enforce anticommutation relations
    Sm = np.diag((1.0, -1.0))

    return cdag,c_t,Id,Sm


def tensor_product_operator(*operators):
    """
    Compute the tensor (Kronecker) product of multiple matrices,
    applied in right-to-left order.
    The function uses operators[::-1] to reverse the order of the input matrices
    """

    result = 1.0
    for op in operators[::-1]:
        result = np.kron(op, result)
    return result



def solve_two_site_hubbard(hopping, interaction,indices,particle_num=2):
    """
    Construct and solve the Hamiltonian of the two-site Hubbard model.
    
    Parameters:
      hopping     : Hopping parameter t.
      interaction : On-site interaction U.
      particle_num: If specified, project onto the subspace with that particle number.
    """

    cdag,c_t,Id,Sm = create_smallest_operator_mat()

    
    creation_ops = [tensor_product_operator(Id, Id, Id, cdag),      # 0:site1_up
                    tensor_product_operator(Id, Id, cdag, Sm),      # 1:site1_down
                    tensor_product_operator(Id, cdag, Sm, Sm),      # 2:site2_up
                    tensor_product_operator(cdag, Sm, Sm, Sm)       # 3:site2_down
    ]

    #--Construct annihilation operators and number operators as lists.
    annihilation_ops = [op.T for op in creation_ops]  # Hermitian conjugate (transpose)
    number_ops = [op @ op.T for op in creation_ops]     # Number operator = creation @ annihilation



    #--Define combinations for hopping and interaction terms using list indices:
    #--Index mapping for creation_ops (and corresponding annihilation_ops and number_ops):
    # 0: site1_up, 1: site1_down, 2: site2_up, 3: site2_down

    hopping_combinations = [(0, 2), (1, 3), (2, 0), (3, 1)] # hop to another site with same spin
    interaction_combinations = [(0, 1), (2, 3)] # same site

    H_total = 0

    #--Hopping term: fermion hopping between sites
    for src, dst in hopping_combinations:
        H_total +=  hopping * creation_ops[src] @ annihilation_ops[dst]

    #--Interaction term: on-site interaction between up and down spins at the same site
    for i, j in interaction_combinations:
        H_total += interaction * number_ops[i] @ number_ops[j]


    #--For  2 sites × 2 spins, project the Hamiltonian
    #  onto the subspace with a total particle number equal to particle_num.

    # Use np.take to extract rows and columns corresponding to these indices.
    H_total2 = np.take(np.take(H_total, indices, axis=0), indices, axis=1)



    print("\n !==Hubbard Hailtonian matrix==! \n")
    print(H_total2)
    print(" ")


    eigvals, eigvecs = np.linalg.eigh(H_total2)
    return eigvals, eigvecs


def main():
    t_val = -1.0 # hopping integral
    U_val = 10.0 # Hubbard U parameter


    #--Using list comprehension with product to directly build the basis states.
    #--Each state is a 4-tuple of 0's and 1's.
    #--We only keep states with exactly two particles.
    states = [
    (
    int("".join(str(bit) for bit in state), 2),  # Compute full index from the binary representation.
    state                                       # The state itself as a tuple.
    )
    for state in product([0, 1], repeat=4) # Enumerate all 4*4 states
    if sum(state) == 2  # choose two particles states 
    ]
    #--Sort the basis states by their full index for consistency
    states.sort(key=lambda x: x[0])
    #--Enumerate the states to obtain the projected basis index (starting from 0)
    all_states = list(enumerate(states))

    indices=[]
    print("\n Enumerate states : (site1_up, site1_down, site2_up, site2_down) [full_index]\n")
    for pindex, (full_index, state) in all_states:
        print(f"basis index {pindex}: state {state}   [{full_index}]")
        indices.append(full_index)


    energies, eigenstates = solve_two_site_hubbard(t_val, U_val,indices,particle_num=2)


    #--Threshold to consider a coefficient as nonzero
    threshold = 1e-6

    print("\nEigenvalues and corresponding eigenstates:")
    for idx in range(eigenstates.shape[1]):
        print(f"\nEigenvalue {idx}: {energies[idx]:.6f}")
        #--Find nonzero components of the eigenstate
        nonzero_components = [(j,eigenstates[j, idx]) for j in range(eigenstates.shape[0])
                                if abs(eigenstates[j, idx]) > threshold]
        #--Format the nonzero components as "projected basis index (full index, state): value"
        comp_strings = []
        for j, val in nonzero_components:
            full_index, state = all_states[j]
            comp_strings.append(f"{j} {state[1]} : {val:.3f}")
        components_str = ", ".join(comp_strings)
        print("Eigenstate (nonzero components):", components_str)
    print(" ")


if __name__ == '__main__':
    main()

