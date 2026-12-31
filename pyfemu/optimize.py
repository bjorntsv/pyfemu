# -- coding utf-8 --

"""
optimize.py

A module for performing optmization in terms of model updating.
"""

import os
import shutil
import time
import numpy as np

from . import postprocessing

from scipy.optimize import lsq_linear
from collections import OrderedDict


class SensitivityBasedUpdating:
    """Class for performing sensitivity-based model updating.

    Attributes
    ----------
    model : object
        FE-model subject to model updating.
    """

    def __init__(self, model):
        self.model = model

        # Initializing attributes
        self.theta = None
        self.MAC_initial_model = None
        self.MAC_updated_model = None
        self.lamda_m = None
        self.lamda = None
        self.lamda_all = None
        self.G_matrices = None
        self.W = None
        self.J_star_list = None

    def calibrate(self, updating_modes, iterations,
                  estimated_freqs, estimated_mode_shapes,
                  weighting_matrix=None,
                  lb_global=None, ub_global=None,
                  lb_local=None, ub_local=None):
        """Performs model updating (calibration).

        Parameters
        ----------
        updating_modes : list
            List of measured modes (frequencies) to include for model updating.
        iterations : int
            Number of iterations to perform.
        estimated_freqs : ndarray
            Measured frequencies to update against.
        estimated_mode_shapes : ndarray
            Measured mode_shapes to update against.
        weighting_matrix : ndarray
            A diagonal and normalised matrix taking into account the importance
            of the specific modes used for model updating.
        lb_global : ndarray
            Global lower parameter bounds.
        ub_global : ndarray
            Global upper parameter bounds.
        lb_local : ndarray
            Local lower parameter bounds per iteration.
        ub_local : ndarray
            Local upper parameter bounds per iteration.

        Attributes added
        ----------------
        theta : ndarray
            Parameters of the structure used in the model updating.
        MAC_initial_model : ndarray
            MAC matrix of the initial model.
        MAC_updated_model : dict
           A dictionary of MAC matrices of the updated model per iteration.
        lamda_m : ndarray
           Measured frequencies (to perform FEM updating on).
        lamda : ndarray
           Numerical frequencies (to perform FEM updating on) per iteration.
        lamda_all : ndarray
           All numerical frequencies (including control modes) per iteration.
        G_matrices : dict
           A dictionary of sensitivity matrices of the updated model per
           iteration .
        W : ndarray
           Weighting matrix.
        J_star_list : list
           List of values of the objective function per iteration.

        """

        # -------------------------------------------------------------------#
        # ANALYSIS
        # -------------------------------------------------------------------#

        # Input control
        # See below under OPTIMIZATION for default values
        # (weighting matrix, lb_global, ub_global, lb_local and ub_local)

        # Variables
        theta_0 = self.model.parameters
        job_name = self.model.job

        # Sorted MAC and MMI
        freqs_est = estimated_freqs
        modes_est = estimated_mode_shapes
        freqs_num = self.model.freqs_num
        modes_num = self.model.modes_num
        (MAC_initial_model, _,
         results_MAC, _) = postprocessing.get_MAC_MMI(freqs_est,
                                                      modes_est,
                                                      freqs_num,
                                                      modes_num,
                                                      filtering=False)

        # General parameters
        rows_est, cols_est = np.shape(modes_est)
        rows_num, cols_num = np.shape(modes_num)


        # -------------------------------------------------------------------#
        # FEM UPDATING
        # -------------------------------------------------------------------#

        # ------------------------------------ #
        # INITIALIZATION
        # ------------------------------------ #

        # Variables
        mode_list = updating_modes

        q = len(mode_list)
        p = len(theta_0)

        # Declaration of variables
        # Variables saved for each iteration
        theta = np.zeros((iterations + 1, p), dtype=float)
        lamda = np.zeros((iterations + 1, q), dtype=float)
        lamda_all = np.zeros((iterations + 1, len(freqs_est)), dtype=float)
        lamda_m = np.zeros(len(mode_list), dtype=float)

        G_matrices = OrderedDict([])
        MAC_updated_model = OrderedDict([])
        results_MAC_updated_model = OrderedDict([])
        results_MAC_pt_all_matrices = OrderedDict([])
        J_star_list = []

        # Start values for the iterations
        for idx, mode in enumerate(mode_list):

            # Establish frequencies based on the mode_list string
            string_idx = mode[-2:]

            # Correct for 0 in the string
            if string_idx[0] == 0:

                f_idx = int(mode[-1]) - 1

            else:
                f_idx = int(string_idx) - 1

            # Measured frequencies (to perform FEM updating on)
            lamda_m[idx] = freqs_est[:, 1][f_idx]

            # Numerical frequencies (to perform FEM updating on)
            # Top match based on MAC
            lamda[0, idx] = results_MAC[mode][0, 2]

        # All numerical frequencies
        for idx, mode in enumerate(results_MAC.keys()):

            lamda_all[0, idx] = results_MAC[mode][0, 2]

        # Updating parameters
        theta[0, :] = np.copy(theta_0)
        d_theta_start = 0.001*theta_0

        # Weighting matrix
        if weighting_matrix is None:
            W = np.linalg.inv(np.diag(lamda_m))**2
        else:
            W = weighting_matrix

        # ------------------------------------ #
        # OBJECTIVE FUNCTION
        # ------------------------------------ #

        # Evaluate the objective function for the initial analysis
        J_star = np.sum(np.diag(W)*((lamda_m - lamda[0, :])/lamda[0, :])**2)
        J_star_list.append(J_star)


        # ------------------------------------ #
        # ITERATIONS
        # ------------------------------------ #

        for itr in range(iterations):

            # First iteration step
            if itr == 0:

                # Initialize the parameter incremenet
                d_theta = d_theta_start

            # All other iteration steps
            else:

                # Update the parameter increment
                d_theta = d_theta_upd

            # Variable
            results_MAC_pt_matrices = OrderedDict([])

            # -------------------------- #
            # SENSITIVITY MATRIX
            # -------------------------- #

            # Sensitivity matrix (scaled)
            G = np.zeros((q, p), dtype=float)

            # Loop through the parameters (columns)
            for ii in range(p):

                # -------------------------- #
                # PERTURBATION - THETA
                # -------------------------- #

                # Perturbed parameter vector
                theta_pt = np.copy(theta[itr, :])
                theta_pt[ii] = theta_pt[ii] + d_theta[ii]

                # -------------------------- #
                # PERTURBATION - LAMDA
                # -------------------------- #

                # -------------------------- #
                # FE ANALYSIS
                # -------------------------- #
               
                # ---------------- #
                # RUN ANALYSIS
                # ---------------- #

                print('Perturbation analysis ' + str(ii+1))
                t0_pt = time.time()

                # Job name
                job_name = 'Analysis' + str(itr+1) + '_pt' + str(ii+1)

                # Run analysis
                (freqs_num_pt,
                 modes_num_pt) = self.model.modal_analysis(job=job_name,
                                                           parameters=theta_pt,
                                                           perturbation_analysis=True)

                t1_pt = time.time()
                print('Perturbation analysis ' + str(ii+1) + ' done - ' +
                      str(round(t1_pt - t0_pt, 3)) + ' sec.')
                print('--------------------------------------------')
                print()

                # -------------------------- #
                # POST-PROCESS
                # -------------------------- #

                # Sorted MAC and MMI
                (_, _,
                 results_MAC_pt, _) = postprocessing.get_MAC_MMI(freqs_est,
                                                                 modes_est,
                                                                 freqs_num_pt,
                                                                 modes_num_pt,
                                                                 filtering=False)

                # Append perturbed results for validation
                results_MAC_pt_matrices.update({'results_MAC_pt' + str(ii+1) : 
                                                results_MAC_pt})

                # Perturbed numerical frequencies
                lamda_pt = np.zeros(q, dtype=float)
                lamda_pt_all = np.zeros(cols_est, dtype=float)

                for idx, mode in enumerate(mode_list):

                    # Establish frequencies based on the mode_list string
                    string_idx = mode[-2:]

                    # Correct for 0 in the string
                    if string_idx[0] == 0:

                        f_idx = int(mode[-1]) - 1

                    else:
                        f_idx = int(string_idx) - 1

                    # Perturbed numerical frequencies
                    # Top match based on MAC
                    lamda_pt[idx] = results_MAC_pt[mode][0, 2]

                # All perturbed numerical frequencies
                for idx, mode in enumerate(results_MAC_pt.keys()):

                    lamda_pt_all[idx] = results_MAC_pt[mode][0, 2]

                # Sensitivities
                # Loop through the frequencies (rows)
                for jj in range(q):

                    # Numerator
                    nmr = (lamda_pt[jj] - lamda[itr, jj]) / lamda[0, jj]

                    # Denominator
                    dnm = (theta_pt[ii] - theta[itr, ii]) / theta[0, ii]

                    # Update sensitivity matrix
                    G[jj, ii] = nmr/dnm

            # Append
            G_matrices.update({'G' + str(itr+1): G})

            # Append
            results_MAC_pt_all_matrices.update({'results_MAC_pt_matrices_' +
                                                str(itr+1): results_MAC_pt_matrices})

            # -------------------------- #
            # OPTIMIZATION
            # -------------------------- #

            # Residual, r, scaled
            r_s = (lamda_m - lamda[itr, :]) / lamda[0, :]

            # Global parameter bounds
            # Lower
            if lb_global is None:
                lower_allowable_theta = np.array([-np.inf, -np.inf, -np.inf])
            else:
                lower_allowable_theta = lb_global*theta[0,:]
            # Upper
            if ub_global is None:
                upper_allowable_theta = np.array([np.inf, np.inf, np.inf])
            else:
                upper_allowable_theta = ub_global*theta[0,:]

            # Local parameter bounds
            # Lower
            if lb_local is None:
                lb_local = np.array([0.5, 0.5, 0.5])
            # Upper
            if ub_local is None:
                ub_local = np.array([1.5, 1.5, 1.5])

            # Local parameter bounds, unscaled
            theta_min = lb_local*theta[itr, :]
            theta_max = ub_local*theta[itr, :]

            # Check for exceedance of global bounds
            for index in range(p):

                if theta_min[index] <= lower_allowable_theta[index]:
                    theta_min[index] = np.copy(lower_allowable_theta[index])

                if theta_max[index] >= upper_allowable_theta[index]:
                    theta_max[index] = np.copy(upper_allowable_theta[index])

            # Upper and lower parameter bounds
            d_theta_min = theta_min - theta[itr, :]
            d_theta_max = theta_max - theta[itr, :]

            # Upper and lower parameter bounds, scaled
            d_theta_min_s = d_theta_min / theta[0, :]
            d_theta_max_s = d_theta_max / theta[0, :]

            # Minimization variables
            A = -np.sqrt(W) @ G
            b = -np.sqrt(W) @ r_s
            lb = np.copy(d_theta_min_s)
            ub = np.copy(d_theta_max_s)

            # Minimization algorithm
            res = lsq_linear(A, b, bounds=(lb, ub), method='trf',
                             lsq_solver=None, lsmr_tol='auto', verbose=1)

            # -------------------------- #
            # UPDATE
            # -------------------------- #

            # Parameter incremental, d_theta, scaled
            d_theta_s_upd = np.copy(res.x)

            # Update d_theta_upd (unscaled)
            d_theta_upd = d_theta_s_upd*theta[0, :]

            # Update theta
            theta[itr+1, :] = theta[itr, :] + d_theta_upd

            # ------------------------------------ #
            # FEM ANALYSIS
            # ------------------------------------ #

            # ---------------- #
            # RUN ANALYSIS
            # ---------------- #

            print()
            print('--------------------------------------------')
            print('Updated analysis (' + str(itr+2) + ')')
            t0 = time.time()

            # Job name
            job_name = 'Analysis' + str(itr+2)

            # Run analysis
            (freqs_num_upd,
             modes_num_upd) = self.model.modal_analysis(job=job_name,
                                                        parameters=theta[itr+1, :],
                                                        perturbation_analysis=False,
                                                        initial_analysis=False)

            t1 = time.time()
            print('Updated analysis (' + str(itr+2) + ') done - ' +
                  str(round(t1 - t0, 3)) + ' sec.')
            print('--------------------------------------------')
            print()

            # ------------------------------------ #
            # POST-PROCESS
            # ------------------------------------ #

            # Sorted MAC and MMI
            (MAC_updated, _,
             results_MAC_upd, _) = postprocessing.get_MAC_MMI(freqs_est,
                                                              modes_est,
                                                              freqs_num_upd,
                                                              modes_num_upd,
                                                              filtering=False)

            # Updated frequencies
            lamda_upd = np.zeros(q, dtype=float)
            lamda_upd_all = np.zeros(cols_est, dtype=float)

            for idx, mode in enumerate(mode_list):

                # Establish frequencies based on the mode_list string
                string_idx = mode[-2:]

                # Correct for 0 in the string
                if string_idx[0] == 0:

                    f_idx = int(mode[-1]) - 1

                else:
                    f_idx = int(string_idx) - 1

                # Updated numerical frequencies
                # Top match based on MAC
                lamda_upd[idx] = results_MAC_upd[mode][0, 2]

            # All updated numerical frequencies
            for idx, mode in enumerate(results_MAC_upd.keys()):

                lamda_upd_all[idx] = results_MAC_upd[mode][0, 2]

            # Update lamda
            lamda[itr+1, :] = np.copy(lamda_upd)
            lamda_all[itr+1, :] = np.copy(lamda_upd_all)

            # Append updated MAC results
            MAC_updated_model.update({'MAC_updated' + str(itr+1): MAC_updated})
            results_MAC_updated_model.update({'results_MAC_upd' + str(itr+1):
                                              results_MAC_upd})

            # -------------------------- #
            # OBJECTIVE FUNCTION
            # -------------------------- #

            # Objective function for evaluation
            J_star = np.sum(np.diag(W)*((lamda_m - lamda[itr+1, :])/lamda[0, :])**2)
            J_star_list.append(J_star)

        # External program consideration
        if self.model.id == 'abaqus':
            # Wait 5 sec for the Abaqus analysis to properly close
            print('Sleeping 5 sec for Abaqus to properly close.')
            time.sleep(5)

        # ------------------------------------ #
        # POST-PROCESSING
        # ------------------------------------ #

        # Attributes added
        self.theta = theta
        self.MAC_initial_model = MAC_initial_model
        self.MAC_updated_model = MAC_updated_model
        self.lamda_m = lamda_m
        self.lamda = lamda
        self.lamda_all = lamda_all
        self.G_matrices = G_matrices
        self.W = W
        self.J_star_list = J_star_list

        # ------------------------------------ #
        # MOVE FILES
        # ------------------------------------ #

        # Move analysis files to folder
        dst = '02_Analysis files/'
        src_file_list = os.listdir()

        # Analysis files
        for src_file in src_file_list:

            # Move files
            if src_file.endswith('.npy'):

                # Overwrite
                if os.path.exists(dst + src_file):
                    os.remove(dst + src_file)

                # Move
                shutil.move(src_file, dst)
                continue

            # External program consideration
            if self.model.id == 'abaqus':

                # Move Abaqus analysis files
                if (src_file.startswith('Analysis') or
                    src_file.startswith('abaqus.rpy')):

                    shutil.move(src_file, dst)

                # Move Abaqus temporary files
                elif src_file.startswith('temp'):

                    shutil.move(src_file, dst)
