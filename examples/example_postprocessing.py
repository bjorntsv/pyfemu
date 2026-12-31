# -- coding utf-8 --

"""
example_postprocessing.py

Postprocessing of results.
"""


import pickle
import matplotlib.pyplot as plt

from pyfemu import postprocessing


# Import data
with open('info.pkl', 'rb') as info_file:
    info = pickle.load(info_file)

# Folder to store results (figures)
fig_folder = '04_Figures/'

# Plot settings (optional)
postprocessing.set_plot_settings()

# Plot objective function
postprocessing.plot_objective_function(results=info, result_folder=fig_folder)

# Plot sensitivity matrix
postprocessing.plot_sensitivity_matrix(results=info, result_folder=fig_folder)

# Plot MAC matrix
postprocessing.plot_mac_matrix(results=info, result_folder=fig_folder)

# Show plots
plt.show()
