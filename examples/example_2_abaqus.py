# -- coding utf-8 --

"""
example_2.py

FEM updating of a simply supported beam generated in Abaqus.
Results from the FE model updating are stored in the file info.pkl.
"""

import pickle
import time
import numpy as np

from pyfemu import structures, optimize, postprocessing


# Total time - start
total_time_start = time.time()


# -------------------------------------------------------------------------- #
# INITIAL
# -------------------------------------------------------------------------- #

# Import measured frequencies and mode shapes
freqs_est = np.load('01_Data/02_Measured/Abaqus/' +
                    'ss_beam_measured_frequencies_all.npy')
modes_est = np.load('01_Data/02_Measured/Abaqus/' +
                    'ss_beam_measured_modes_all.npy')


# ---------------------------------------------------------------------------#
# ABAQUS MODEL
# ---------------------------------------------------------------------------#

# ------------------------------------ #
# STRUCTURE
# ------------------------------------ #

# Set folder structure
structures.set_folder_structure(abaqus=True)

# Structure
ss_beam = structures.AbaqusModel(model_type='simply supported beam',
                                 script_name='abaqus_ss_beam_upd',
                                 script_name_pt='abaqus_ss_beam_upd_pt')

# ------------------------------------ #
# FEM PARAMETERS
# ------------------------------------ #

# FEM initial updating parameters
theta1 = 2.415E11
theta2 = 50
theta3 = 25

# Parameter list
theta_0 = np.array([theta1, theta2, theta3])


# ------------------------------------ #
# FEM ANALYSIS
# ------------------------------------ #

# Analysis
print('--------------------------------------------')
print('Initial analysis (1)')
t0 = time.time()

# Analysis
job_name = 'Analysis1'
freqs_num, modes_num = ss_beam.modal_analysis(job=job_name, parameters=theta_0,
                                              perturbation_analysis=False)

t1 = time.time()
print('Initial analysis (1) done - ' + str(round(t1 - t0, 3)) + ' sec.')
print('--------------------------------------------')
print()

# ------------------------------------ #
# POST-PROCESS
# ------------------------------------ #

# Sorted MAC and MMI (for inspection of initial model)
(MAC_initial_model, _, results_MAC, _) = postprocessing.get_MAC_MMI(freqs_est,
                                                                    modes_est,
                                                                    freqs_num,
                                                                    modes_num,
                                                                    filtering=False)


# ---------------------------------------------------------------------------#
# FEM UPDATING
# ---------------------------------------------------------------------------#

# SETTINGS
# Number of iterations to perform
n_iterations = 5

# Measured frequencies to perform FE model updating on
mode_list = ['Mode 01', 'Mode 02', 'Mode 03', 'Mode 04']

# OPTIONAL SETTINGS
# Weighting matrix
W = np.diag([0.2, 0.2, 0.2, 0.2])

# Global parameter bounds (percentage of initial value)
lb_global = np.array([0.80, 0.10, 0.10])
ub_global = np.array([1.20, 5.00, 5.00])

# Local parameter bounds (allowable limits on the parameters per iteration)
lb_local = np.array([0.5, 0.5, 0.5])
ub_local = np.array([1.5, 1.5, 1.5])

# FEM updating
# (Note that the numerical modes are stored in the ss_beam object)
ss_beam_updated = optimize.SensitivityBasedUpdating(model=ss_beam)
ss_beam_updated.calibrate(updating_modes=mode_list, iterations=n_iterations,
                          estimated_freqs=freqs_est,
                          estimated_mode_shapes=modes_est,
                          weighting_matrix=None,
                          lb_global=None, ub_global=None,
                          lb_local=None, ub_local=None)


# -------------------------------------------------------------------------- #
# EXPORT
# -------------------------------------------------------------------------- #

# Export relevant variables to postprocessing
info = {'freqs_est': freqs_est,
        'modes_est': modes_est,
        'freqs_num': ss_beam.freqs_num,
        'modes_num': ss_beam.modes_num,
        'theta': ss_beam_updated.theta,
        'MAC_initial': ss_beam_updated.MAC_initial_model,
        'MAC_updated': ss_beam_updated.MAC_updated_model,
        'lamda_m': ss_beam_updated.lamda_m,
        'lamda': ss_beam_updated.lamda,
        'lamda_all': ss_beam_updated.lamda_all,
        'G_matrices': ss_beam_updated.G_matrices,
        'W': ss_beam_updated.W,
        'J_star_list': ss_beam_updated.J_star_list}

with open('info.pkl', 'wb') as file:
    pickle.dump(info, file)


# -------------------------------------------------------------------------- #
# END OF ANALYSIS
# -------------------------------------------------------------------------- #

# Total time - end
total_time_stop = time.time()
print()
print('Total analysis time is ' +
      str(round((total_time_stop - total_time_start), 1)) + ' sec.')
