# -- coding utf-8 --

"""
structures.py

A module for establishing beam structures.
"""

import os
import shutil
import time
import warnings
import numpy as np
import scipy.linalg as lg


class AbaqusModel:
    """A class for establishing an Abaqus FE model for model updating.

    Attributes
    ----------
    model_type : str
        Short description of the structure to be analyzed.
    script_name : str
        Name of file performing modal analysis of the original Abaqus model
        with updating parameters.
    script_name_pt : str
        Name of file performing modal analysis of the original Abaqus model
        with perturbed updating parameters.

    Example
    -------

    """


    def __init__(self, model_type, script_name, script_name_pt):

        # Input control
        self.model_type = model_type
        self.script_name = script_name
        self.script_name_pt = script_name_pt

        # Attributes
        self.id = 'abaqus'

        # Initializing attributes
        self.job = None
        self.parameters = None
        self.freqs_num = None
        self.modes_num = None

    def modal_analysis(self, job, parameters,
                       perturbation_analysis=False,
                       initial_analysis=True):
        """Run a modal analysis of the Abaqus model.

        Returns natural frequencies and mode shapes that are also stored in
        the default result folder.

        Parameters
        ----------
        job : str
            Name of the analysis to be performed.
        parameters : list
            List of parameters to include for model updating (calibration).
        perturbation_analysis : boolean, optional
            When True, perturbation analysis using a specific script, result
            folder and parameter list is performed.
        initial_analysis : boolean, optional
            When False, the updated parameter values are printed.

        Returns
        -------
        freqs_num : ndarray
            Natural frequencies of the simply supported beam.
        modes_num : ndarray
            Mode shapes of the simply supported beam.

        Attributes added
        ----------------

        """

        # Add to attributes
        self.job = job
        self.parameters = parameters

        # Variables        
        file_name = self.script_name
        import_folder = '03_Results/'
        parameter_list_name = 'parameter_list'
        if initial_analysis is False:
            parameter_list_name = 'parameter_list_upd'

        # Input control
        if perturbation_analysis is True:
            file_name = self.script_name_pt
            import_folder = '03_Results/01_Perturbed/'
            parameter_list_name = 'parameter_list_pt'


        # ---------------- #
        # EXPORT VARIABLES
        # ---------------- #

        # Job
        if perturbation_analysis is True:
            with open('job_name_list' + '.txt', 'a') as fout:
                fout.write('\n' + job)

        elif initial_analysis is False:
            with open('job_name_list' + '.txt', 'a') as fout:
                fout.write('\n' + job)

        else:
            with open('job_name_list' + '.txt', 'w') as fout:
                fout.write(job)

        # Parameter list
        theta = parameters
        np.save(parameter_list_name + '.npy', theta, allow_pickle=True)

        # ---------------- #
        # RUN ANALYSIS
        # ---------------- #

        # Run analysis
        os.system('abaqus cae noGUI=' + file_name)

        # Wait 3 sec for the Abaqus analysis to properly close
        time.sleep(3)

        # ---------------- #
        # IMPORT
        # ---------------- #

        # Import
        freqs_num = np.load(import_folder + job + '_frequencies_all.npy')
        modes_num = np.load(import_folder + job + '_modes_all.npy')

        # Add to attributes
        self.freqs_num = freqs_num
        self.modes_num = modes_num

        return freqs_num, modes_num


class BeamElementModel:
    """Class for establishing a predefined simply supported beam finite
    element model.

    Attributes
    ----------
    beam_type : str, optional
        Definition of the predefined beam.

    Example
    -------
    """

    def __init__(self, beam_type=None):

        # Input control
        self.beam_type = 'simply supported'

        # Attributes
        self.id = 'python'

        # Initializing attributes
        self.n = None
        self.E = None
        self.Iy = None
        self.Iz = None
        self.L = None
        self.L_e = None
        self.m = None
        self.m1 = None
        self.m2 = None
        self.job = None
        self.parameters = None
        self.freqs_num = None
        self.modes_num = None

    def modal_analysis(self, job=None, parameters=None,
                       perturbation_analysis=False,
                       initial_analysis=True):
        """Run a modal analysis of the beam element model.

        The method considers both cross section axes (weak and strong axes).
        Returns natural frequencies and mode shapes that are also stored in
        the default result folder.

        Parameters
        ----------
        job : str, optional
            Name of the analysis to be performed.
        parameters : list, optional
            List of parameters to include for model updating (calibration).
        perturbation_analysis : boolean, optional
            When True, results are directed to a separate result folder.
        initial_analysis : boolean, optional
            When False, the updated parameter values are printed.

        Returns
        -------
        freqs_num : ndarray
            Natural frequencies of the simply supported beam.
        modes_num : ndarray
            Mode shapes of the simply supported beam.

        Attributes added
        ----------------
        n : int
            Number of elements (beam discretization).
        E : float
            E-modulus (N/m^2).
        Iy : float
            2nd moment of intertia about the strong axis (m^4).
        Iz : float
            2nd moment of inertia about the weak axis (m^4).
        L : int
            Beam length (m).
        L_e : float
            Beam element length (m).
        m : float
            Beam mass per unit length (kg/m).

        Example
        -------

        """

        # -------------------------------------------------#
        # MATRIX STRUCTURAL ANALYSIS
        # -------------------------------------------------#

        # Input control
        if job is None:
            job = 'ss_beam'

        if parameters is None:
            E = 2.415*(10**11)
            m1 = 50
            m2 = 25
        else:
            E = parameters[0]
            m1 = parameters[1]
            m2 = parameters[2]

        # Variables
        result_folder = '03_Results'
        parameter_list_name = 'parameter_list'
        if initial_analysis is False:
            parameter_list_name = 'parameter_list_upd'

        if perturbation_analysis is True:
            result_folder = '03_Results/01_Perturbed'
            parameter_list_name = 'parameter_list_pt'


        # ---------------- #
        # EXPORT VARIABLES
        # ---------------- #

        # Job
        if perturbation_analysis is True:
            with open('job_name_list' + '.txt', 'a') as fout:
                fout.write('\n' + job)
        elif initial_analysis is False:
            with open('job_name_list' + '.txt', 'a') as fout:
                fout.write('\n' + job)
        else:
            with open('job_name_list' + '.txt', 'w') as fout:
                fout.write(job)

        # Parameter list
        theta = parameters
        np.save(parameter_list_name + '.npy', theta, allow_pickle=True)

        # ---------------- #
        # RUN ANALYSIS
        # ---------------- #

        # Predefined variables
        n = 10
        Iy = 4.167*(10**(-6))
        Iz = 1.042*(10**(-6))
        L = 8
        L_e = 8/n
        m = 39.25

        # Add to attributes
        self.n = n
        self.E = E
        self.Iy = Iy
        self.Iz = Iz
        self.L = L
        self.L_e = L_e
        self.m = m
        self.m1 = m1
        self.m2 = m2
        self.job = job
        self.parameters = parameters

        # Variables
        K_all = []
        beam_axes = [Iy, Iz]

        # Loop over both beam cross section axes
        for i, Ii in enumerate(beam_axes):

            # Beam element matrices
            k_el = ((E*Ii)/(L_e**3))*np.array([
                    [12, 6*L_e, -12, 6*L_e],
                    [6*L_e, 4*(L_e**2), -6*L_e, 2*(L_e**2)],
                    [-12, -6*L_e, 12, -6*L_e],
                    [6*L_e, 2*(L_e**2), -6*L_e, 4*(L_e**2)]])

            m_el = ((m*L_e)/420)*np.array([
                    [156, 22*L_e, 54, -13*L_e],
                    [22*L_e, 4*(L_e**2), 13*L_e, -3*(L_e**2)],
                    [54, 13*L_e, 156, -22*L_e],
                    [-13*L_e, -3*(L_e**2), -22*L_e, 4*(L_e**2)]])

            # Global matrices
            K = np.zeros(((2*n)+2, (2*n)+2))
            M = np.zeros(((2*n)+2, (2*n)+2))

            for j in range(0, 2*n, 2):

                # Global matrix assembly
                K[j, j] += k_el[0, 0]
                K[j, j+1] += k_el[0, 1]
                K[j, j+2] += k_el[0, 2]
                K[j, j+3] += k_el[0, 3]

                K[j+1, j] += k_el[1, 0]
                K[j+1, j+1] += k_el[1, 1]
                K[j+1, j+2] += k_el[1, 2]
                K[j+1, j+3] += k_el[1, 3]

                K[j+2, j] += k_el[2, 0]
                K[j+2, j+1] += k_el[2, 1]
                K[j+2, j+2] += k_el[2, 2]
                K[j+2, j+3] += k_el[2, 3]

                K[j+3, j] += k_el[3, 0]
                K[j+3, j+1] += k_el[3, 1]
                K[j+3, j+2] += k_el[3, 2]
                K[j+3, j+3] += k_el[3, 3]

                M[j, j] += m_el[0, 0]
                M[j, j+1] += m_el[0, 1]
                M[j, j+2] += m_el[0, 2]
                M[j, j+3] += m_el[0, 3]

                M[j+1, j] += m_el[1, 0]
                M[j+1, j+1] += m_el[1, 1]
                M[j+1, j+2] += m_el[1, 2]
                M[j+1, j+3] += m_el[1, 3]

                M[j+2, j] += m_el[2, 0]
                M[j+2, j+1] += m_el[2, 1]
                M[j+2, j+2] += m_el[2, 2]
                M[j+2, j+3] += m_el[2, 3]

                M[j+3, j] += m_el[3, 0]
                M[j+3, j+1] += m_el[3, 1]
                M[j+3, j+2] += m_el[3, 2]
                M[j+3, j+3] += m_el[3, 3]

            # Global matrix adjustment according to BCs
            # Removing second last row and first row
            K = np.delete(K, np.s_[(2*n)], axis=0)
            K = np.delete(K, np.s_[0], axis=0)

            M = np.delete(M, np.s_[(2*n)], axis=0)
            M = np.delete(M, np.s_[0], axis=0)

            # Removing second last column and first column
            K = np.delete(K, np.s_[(2*n)], axis=1)
            K = np.delete(K, np.s_[0], axis=1)

            M = np.delete(M, np.s_[(2*n)], axis=1)
            M = np.delete(M, np.s_[0], axis=1)

            # Global point mass matrix
            # (point masses added to translational DOFs - DOF 6 and 14)
            Mp = np.zeros_like(M)
            Mp[5, 5] = m1
            Mp[13, 13] = m2

            # Updated matrix
            M = M + Mp

            # Append stiffness matrix
            K_all.append(K)

        # Establishing the block diagonal matrix
        K_bd = lg.block_diag(K_all[0], K_all[1])
        M_bd = lg.block_diag(M, M)

        # -------------------------------------------------#
        # EIGENVALUE ANALYSIS
        # -------------------------------------------------#

        # Eigenvalues and eigenvectors
        D, v = lg.eig(K_bd, M_bd)

        # Sorting
        idx = D.argsort()
        D = D[idx]
        v = v[:, idx]

        # Natural frequencies (rad/sec), periods (sec) and frequencies (Hz)
        w_n = np.sqrt(D)
        T = (2*np.pi)/w_n
        f = 1/T

        # -------------------------------------------------#
        # MODAL PARAMETERS
        # -------------------------------------------------#

        # Number of modes
        nm = 6

        # Variables
        freqs_num = np.zeros((nm, 2), dtype=float)
        modes_num = np.zeros((33, nm), dtype=float)

        for k in range(nm):

            # FREQUENCIES
            freqs_num[k, 0] = k+1
            freqs_num[k, 1] = np.real(f[k])

            # MODE SHAPES
            # Initial mode shape vector
            phi_initial = v[:, k]

            # Check for strong or weak axis (based on block diagonal matrix)
            mode_idx = np.nonzero(phi_initial)[0]
            if mode_idx[0] == 0:
                axis = 'strong'
            else:
                axis = 'weak'

            # Updated mode shape vector
            phi = phi_initial[mode_idx]
            phi_t = np.delete(phi, 0, axis=None)
            phi_t = np.delete(phi_t, -1, axis=None)
            phi_t = phi_t[0::2]

            # Scaling (normalizing to max value = |0.25|)
            max_value = np.amax(phi_t)
            min_value = np.amin(phi_t)
            abs_max_value = np.amax(np.abs(phi_t))

            if max_value >= np.abs(min_value):
                phi_t = phi_t/(max_value)
            else:
                phi_t = phi_t/(-min_value)

            # Establishing mode shapes in a general format
            # (x, y and z translational directions)
            if axis == 'weak':
                modes_num[[4, 7, 10, 13, 16, 19, 22, 25, 28], k] = phi_t
            else:
                modes_num[[5, 8, 11, 14, 17, 20, 23, 26, 29], k] = phi_t

            # Save results
            np.save(result_folder + '/' + job + '_frequencies_all.npy',
                    freqs_num)
            np.savetxt(result_folder + '/' + job + '_frequencies_all.txt',
                       freqs_num, fmt='%.3f', delimiter='\t')

            np.save(result_folder + '/' + job + '_modes_all.npy',
                    modes_num)
            np.savetxt(result_folder + '/' + job + '_modes_all.txt',
                       modes_num, fmt='%.10f', delimiter='\t')

        # Add to attributes
        self.freqs_num = freqs_num
        self.modes_num = modes_num

        return freqs_num, modes_num


def set_folder_structure(abaqus=False):
    """Sets folder structure prior to performing FEM updating.

    Parameters
    ----------
    abaqus : boolean, optional
        When True, specific actions needed for Abaqus is performed.

    """

    # COMMON STRUCTURE
    # Ignore UserWarning
    warnings.filterwarnings('ignore')

    # Folder structure
    folder_1 = '02_Analysis files'
    folder_2 = '03_Results/01_Perturbed'
    folder_3 = '04_Figures'

    folders = [folder_1, folder_2, folder_3]

    # Establish folder structure
    for folder in folders:

        # Remove existing folders with content
        if os.path.isdir(folder):
            shutil.rmtree(folder)
            time.sleep(1)

        # Create folder
        os.makedirs(folder)

    # ABAQUS SPECIFIC
    if abaqus:

        # Copy relevant model files to directory
        src_1 = ('01_Data/01_FE model/Abaqus/')

        files_to_copy = ['ss_beam.cae']

        # Copy
        for file in files_to_copy:

            shutil.copy(src_1 + file, file, follow_symlinks=True)

        # Copy relevant files to directory
        src_2 = ('Abaqus/')
        file_list = os.listdir(src_2)

        # Relevant files
        for file in file_list:

            if file.endswith('.py'):

                shutil.copy(src_2 + file, file, follow_symlinks=True)

        # Set work directory
        cwd = os.getcwd()
        os.chdir(cwd)