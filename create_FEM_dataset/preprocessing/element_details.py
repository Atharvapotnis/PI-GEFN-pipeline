import numpy as np


class PS_2D3N:
    n_dimensions = 2                                    # 2D element type
    p_order_of_shape_functions = 2                     # polynomial order of the shape functions used for the approximation of an element's unknowns (bi-linear symmetric SF - max. order is quadratic)
    n_nodes_per_element = 3                             # number of nodes of one element of this type
    dof_names = ["u", "v"]                                   # names of the degrees of freedom at a node for an element of this type (here: temperature T)
    p_order_of_resultants = [1, 1, 1]                       # polynomial order of an element's resultants (here: heat fluxes q_x and q_y are const -> p_order = 0)) !!! check here what happens for sigma_xx and sigma_yy and sigma_xy
    material_param_names = ["e_modulus", "poisson_ratio", "thickness"]     # names of the material parameters needed for an element of this type
                                                        # (here: Conductivity lambda for x- and y-direction)
    n_dofs_per_element = n_nodes_per_element * len(dof_names)

    def __init__(self, ele_no, node_coords, material):
        """
        Args:
            ele_no (int):                           number of the element
            node_coords (list of tuple of float):   coordinates of the element's nodes [m]
                                                        e.g. [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)]
            material (dict of string:float):        key "e_modulus" should give young's modulus of the element's material [N/m^2]
                                                    key "poisson_ratio" should give the Poisson ratio of the elements' material [-]
                                                    key "thickness" should give the Slab's thickness t in [m]
                                                        e.g. {"e_modulus":10000.0, "poisson_ratio":0.3, "thickness":0.1}
        """
        self.ele_no = ele_no
        self.node_coords = node_coords
        self.material = material

    def build_element_stiffness_matrix(self):
        """
        This function builds the element stiffness matrix using a local coordinate system (xi, eta),
        the iso-parametric element concept and Gaussian quadrature for numerical integration.
        Discretization utilizes bi-linear shape functions.

        Returns:
            K_element (np.array):                   element stiffness matrix of size [n_dof_per_element x n_dof_per_element] [N/m]
        """
        # Get material parameters
        e_modulus = self.material["e_modulus"]
        nu = self.material["poisson_ratio"]
        t = self.material["thickness"]
        # Elasticity matrix
        E_element = e_modulus/(1-nu**2) * np.array([[ 1, nu, 0],
                                                    [nu,  1, 0],
                                                    [ 0,  0, 0.5*(1-nu)]])

        # Initialize element stiffness matrix
        K_element = np.zeros( (self.n_dofs_per_element, self.n_dofs_per_element) )

        # Format node coordinates as numpy matrix
        x_tilde = np.array(self.node_coords)
      
        
        gauss_points = [(1/3,1/3)] # this will change more points will add up

        gauss_weights = [1.0]# this will change more points will add up

        # Calculate element matrix as a sum of the integrant evaluated at the Gauss points
        # Loop through all Gauss points (n_GP = n_GP in xi-direction * n_GP in eta-direction)
        for (xi,eta), w in zip(gauss_points, gauss_weights):

                # Define derivatives of the shape functions
                # Define derivatives of the shape functions
            Phi_dXI = np.array([
                        # Derivatives with respect to xi (first row)
                        [
                            -1,   # Node A (phi_A)
                            1,              # Node B (phi_B)
                            0                      # Node C (phi_C)
                        ],
                        # Derivatives with respect to eta (second row)
                        [
                            -1,   # Node A (phi_A)
                            0,                       # Node B (phi_B)
                            1            # Node C (phi_C)
                        ]
                    ])
                # Calculate the Jacobian matrix, its inverse and determinant (Section 3.1.2 in handout)
            J = Phi_dXI @ x_tilde
            invJ = np.linalg.inv(J)
            detJ = np.linalg.det(J)

                # Calculate the H matrix by transforming the shape function derivatives from local to global coordinate system (Section 3.2.2 in handout)
                # H = D * Omega, a transformation matrix is used for easier multiplication with the Jacobian
            transformation_matrix = np.array([[1, 0, 0, 0],
                                                  [0, 0, 0, 1],
                                                  [0, 1, 1, 0]])

            J_for_H = np.vstack((np.hstack(( invJ, np.zeros((2,2)) )),
                                     np.hstack(( np.zeros((2,2)), invJ ))))

            Omega_dXI = np.array([[Phi_dXI[0,0], 0, Phi_dXI[0,1], 0, Phi_dXI[0,2], 0],
                                      [Phi_dXI[1,0], 0, Phi_dXI[1,1], 0, Phi_dXI[1,2], 0],
                                      [0, Phi_dXI[0,0], 0, Phi_dXI[0,1], 0, Phi_dXI[0,2]],
                                      [0, Phi_dXI[1,0], 0, Phi_dXI[1,1], 0, Phi_dXI[1,2]]]) # this will change look at the handouts!

            H = transformation_matrix @ J_for_H @ Omega_dXI

                # Calculate the element stiffness matrix K_element for the Gauss point (Section 4.1 & 5.1 in handout)
                # K_element = numerical integration in local coordinate system of H^T * E * H
            K_element += H.T @ E_element @ H * detJ * w

        # Taking the thickness into account
        K_element = 0.5 * t * K_element

        return K_element

    def build_element_load_vector(self, dof_numbers, load_values):
        """
        This function builds the element load vector for a constant surface load using a local coordinate system (xi, eta)
        and Gaussian quadrature for numerical integration.

        Args:
            dof_numbers (list of int):              number of the degree of freedom the load refers to, should be 0 for "u" and 1 for "v"
            load_values (list of float):            values of the load [N/m^2]

        Returns:
            f_element (np.array):                   element load vector of [size n_dof_per_element x 1] [N]
        """
        # Initialize load vector
        f_element = np.zeros( (self.n_dofs_per_element, 1) )

        # Format node coordinates as numpy matrix
        x_tilde = np.array(self.node_coords)

        # Format and sum up load values for x- and y-direction as column vector
        p = np.zeros( (len(self.dof_names), 1) )
        for dof_no, value in zip(dof_numbers, load_values):
            p[dof_no, 0] += value

        
        gauss_points = [(1/3,1/3)] # this will change more points will add up

        # Gauss weights
        gauss_weights = [1.0]# this will change more points will add up

        # Calculate load vector as a sum of the integrant evaluated at the Gauss points
        # Loop through all Gauss points (n_GP = n_GP in xi-direction * n_GP in eta-direction)
        for (xi,eta), w in zip(gauss_points, gauss_weights):

                # Define shape functions
                # Corner nodes
            phi_A = (1 - xi - eta)  # Node A
            phi_B = xi                         # Node B
            phi_C = eta                     # Node C


               # Define derivatives of the shape functions
            Phi_dXI = np.array([
                        # Derivatives with respect to xi (first row)
                        [  -1,   # Node A (phi_A)
                            1,              # Node B (phi_B)
                            0                      # Node C (phi_C)
                        ],
                        # Derivatives with respect to eta (second row)
                        [  -1,   # Node A (phi_A)
                            0,                       # Node B (phi_B)
                            1            # Node C (phi_C)
                        ]
                    ])
                # Calculate the Jacobian matrix and its determinant (Section 3.1.2 in handout)
            J = Phi_dXI @ x_tilde
            detJ = np.linalg.det(J)

                # Define shape function matrix (Section 3.2.1 in handout)
            Omega = np.array([[phi_A, 0, phi_B, 0, phi_C, 0], [0, phi_A, 0, phi_B, 0, phi_C]])

                # Calculate the element load vector f_element for the Gauss point (Section 4.2 & 5.2 in handout)
            f_element += Omega.T @ p * detJ * w

        return 0.5*f_element

    def calculate_element_resultants(self, v_element):
        """
        This function calculates the element's resultants for each node of the element.
        For this element the resultants are normal stresses in x- and y-direction and shear stress, which are calculated for each node.

        Args:
            v_element (np.array):                       the nodal unknowns of the element (displacements at the nodes) after which was solved [m]
                                                            here: [u_A, v_A, u_B, v_B, u_C, v_C, u_D, v_D]^T

        Returns:
            sigma_xx, sigma_yy, sigma_xy (dict):        vectors of all the values of all resultants for every node of the element, ordered by direction [N/m^2]
                                                            here: {"sigma_xx":[sigma_xxA, sigma_xxB, sigma_xxC, sigma_xxD]^T,
                                                                   "sigma_yy":[sigma_yyA, sigma_yyB, sigma_yyC, sigma_yyD]^T
                                                                   "sigma_xy":[sigma_xyA, sigma_xyB, sigma_xyC, sigma_xyD]^T}
        """
        # Node coordinates, global and local
        x_tilde = np.array(self.node_coords)
        xi_per_node = [0, 1, 0]
        eta_per_node = [0, 0, 1]

        # Get material parameters and insert into elasticity matrix
        e_modulus = self.material["e_modulus"]
        nu = self.material["poisson_ratio"]
        t = self.material["thickness"]

        E_element = e_modulus/(1-nu**2) * np.array([[ 1, nu, 0],
                                                    [nu,  1, 0],
                                                    [ 0,  0, 0.5*(1-nu)]])

        # Initialize the element's stress vectors as one value per node
        sigma_xx = np.zeros( (self.n_nodes_per_element, 1) )
        sigma_yy = np.zeros( (self.n_nodes_per_element, 1) )
        sigma_xy = np.zeros( (self.n_nodes_per_element, 1) )

        # Loop through the nodes of the element to build the element stress vectors (Section 7 in handout)
        for it_node in range(self.n_nodes_per_element):

            # Get xi and eta for that node
            xi = xi_per_node[it_node]
            eta = eta_per_node[it_node]

            # Define derivatives of the shape functions
            # Define derivatives of the shape functions
            Phi_dXI = np.array([
                        # Derivatives with respect to xi (first row)
                        [  -1,   # Node A (phi_A)
                            1,              # Node B (phi_B)
                            0                      # Node C (phi_C)
                        ],
                        # Derivatives with respect to eta (second row)
                        [  -1,   # Node A (phi_A)
                            0,                       # Node B (phi_B)
                            1            # Node C (phi_C)
                        ]
                    ])
            # Calculate the Jacobian matrix and its inverse (Section 3.1.2 in handout)
            J = Phi_dXI @ x_tilde
            invJ = np.linalg.inv(J)

            # Calculate the H matrix by transforming the shape function derivatives from local to global coordinate system (Section 3.2.2 in handout)
            # H = D * Omega, a transformation matrix is used for easier multiplication with the Jacobian
            transformation_matrix = np.array([[1, 0, 0, 0],
                                              [0, 0, 0, 1],
                                              [0, 1, 1, 0]])

            J_for_H = np.vstack((np.hstack(( invJ, np.zeros((2,2)) )),
                                 np.hstack(( np.zeros((2,2)), invJ ))))

            Omega_dXI = np.array([[Phi_dXI[0,0], 0, Phi_dXI[0,1], 0, Phi_dXI[0,2], 0],
                                      [Phi_dXI[1,0], 0, Phi_dXI[1,1], 0, Phi_dXI[1,2], 0],
                                      [0, Phi_dXI[0,0], 0, Phi_dXI[0,1], 0, Phi_dXI[0,2]],
                                      [0, Phi_dXI[1,0], 0, Phi_dXI[1,1], 0, Phi_dXI[1,2]]]) # this will change look at the handouts!s will change look at the handouts!

            H = transformation_matrix @ J_for_H @ Omega_dXI

            # Calculate the stress matrix, evaluated at the node
            stress_matrix = E_element @ H

            # Calculate the vector of stresses for the node
            sigma_at_node = stress_matrix @ v_element

            # Add values of the node to the element's normal and transverse stress vectors
            sigma_xx[it_node] = sigma_at_node[0]
            sigma_yy[it_node] = sigma_at_node[1]
            sigma_xy[it_node] = sigma_at_node[2]

        return {"sigma_xx":sigma_xx, "sigma_yy":sigma_yy, "sigma_xy":sigma_xy}
