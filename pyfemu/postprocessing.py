# -- coding utf-8 --

"""
postprocessing.py

A module for postprocessing in FEM updating.
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import OrderedDict


def get_MAC_MMI(freqs_est, modes_est, freqs_num, modes_num, filtering=False,
                tol_upper=0.025, tol_lower=-0.025):
    """Establishes MAC and Mode Match Index (MMI) based on estimated and
    numerical results.

    Returns the information in matrices. The function also performs filtering
    of (local) numerical mode shapes based on a tolerance.

    Note that the format of the information contained in the estimated and
    numerical results for frequencies and mode shapes must be similar.

    Parameters
    ----------
    freqs_est : ndarray
        Estimated frequencies.
    modes_est : ndarray
        Estimated mode shapes.
    freqs_num : ndarray
        Numerically predicted frequencies.
    modes_num : ndarray
        Numerically predicted mode shapes.
    filtering : bool, optional
        When True, numerical mode shapes are filtered based on an upper and
        lower tolerance value. Default is False.
    tol_upper : float, optional
        Maximum upper tolerance value. Defaults to 0.025.
    tol_lower : float, optional
        Minimum lower tolerance value. Defaults to -0.025.

    Returns
    -------
    MAC_matrix : ndarray
        Filtered MAC matrix.
    MMI_matrix : ndarray
        Filtered MMI matrix.
    abaqus_filter_id_list : list
        List of id's of the filtered numerical mode shapes.
    results_MAC : dict
        Dictionary with the ten best MAC values (sorted) for each estimated
        mode shape evaluated.
    results_MMI : dict
        Dictionary with the ten best MMI values (sorted) for each estimated
        mode shape evaluated.
    """

    # ---------------- #
    # MAC AND MMI
    # ---------------- #

    # General parameters
    rows_est, cols_est = np.shape(modes_est)
    rows_num, cols_num = np.shape(modes_num)

    if filtering:

        # Abaqus parameters
        abaqus_filter_id_list = []
        tol_max = tol_upper
        tol_min = tol_lower

    # MAC parameters
    MAC_matrix = np.zeros((cols_num, cols_est), dtype=float)

    # Mode match index parameters
    gamma = 0.5
    MMI_matrix = np.zeros((cols_num, cols_est), dtype=float)

    # Loop through estimated mode shapes
    for i in range(cols_est):

        # Estimated mode shape vector and corresponding frequency considered
        phi_e = modes_est[:, i]
        f_e = freqs_est[i, 1]

        # Loop through numerical mode shapes
        for j in range(cols_num):

            if filtering:

                # Filter out local numerical modes
                mode_max = np.amax(modes_num[:, j])
                mode_min = np.amin(modes_num[:, j])

                # Check for local Abaqus mode shapes
                if mode_max < tol_max and mode_min > tol_min:

                    # Append to list (only append one time, i == 0)
                    if i == 0:
                        abaqus_id = j+1
                        abaqus_filter_id_list.append(abaqus_id)

                    # Continue to next numerical mode shape
                    continue

            # Numerical mode shaper vector and corresponding frequency
            # considered
            phi_n = modes_num[:, j]
            f_n = freqs_num[j, 1]

            # MAC value
            MAC_value = (np.abs(phi_n@phi_e))**2 / ((phi_n@phi_n)*(phi_e@phi_e))
            MAC = round(MAC_value, 5)

            # MMI value
            MMI = (1 - gamma)*MAC - gamma*(np.abs(f_e - f_n) / f_e)

            # Append
            MAC_matrix[j, i] = MAC
            MMI_matrix[j, i] = MMI

    # ---------------- #
    # SYSTEM ID
    # ---------------- #

    # Information matrix
    SI = np.zeros((cols_num, 4), dtype=float)
    SI[:, 2] = freqs_num[:, 1]
    SI[:, 3] = np.arange(1, cols_num+1, 1)

    # Dictionary with all results sorted by mode matching results and
    # MAC results
    results_MMI = OrderedDict([])
    results_MAC = OrderedDict([])

    # For each mode estimated by OMA, finding the maximum mode matching index
    # (MMI) and the corresponding MAC, frequency and Abaqus ID.
    for k in range(cols_est):

        # Estimated mode shape considered
        mode_est = 'Mode ' + str('{:02}'.format(k+1))

        # MMI
        SI[:, 0] = MMI_matrix[:, k]

        # MAC
        SI[:, 1] = MAC_matrix[:, k]

        # Sort by MMI
        idx_MMI = np.argsort(SI[:, 0], axis=0)
        SI_sort_MMI_asc = SI[idx_MMI]
        SI_sort_MMI_dsc = SI[idx_MMI][::-1]

        # Sort by MAC
        idx_MAC = np.argsort(SI[:, 1], axis=0)
        SI_sort_MAC_asc = SI[idx_MAC]
        SI_sort_MAC_dsc = SI[idx_MAC][::-1]

        # Append the 10 best results
        results_MMI.update({mode_est: SI_sort_MMI_dsc[:10]})
        results_MAC.update({mode_est: SI_sort_MAC_dsc[:10]})

    # ---------------- #
    # RETURN
    # ---------------- #

    # Return
    if filtering:

        return (MAC_matrix, MMI_matrix, abaqus_filter_id_list,
                results_MAC, results_MMI)

    else:

        return (MAC_matrix, MMI_matrix, results_MAC, results_MMI)


def set_plot_settings():
    """Sets Matplotlib plot customization."""

    # Matplotlib customization
    plt.rcParams.update({'mathtext.fontset': 'stix'})
    plt.rcParams.update({'font.size': 8})
    plt.rcParams.update({'lines.linewidth': 0.75})


def plot_objective_function(results, result_folder):
    """Plots the objective function.

    Parameters
    ----------
    results : dict
        A dictionary containing results from the FE model updating.
    result_folder : str
        Folder to save results.
    """

    # Variables
    info = results
    fig_format1 = '.png'
    fig_format2 = '.svg'

    # Plot
    iterations = np.arange(0, len(info['J_star_list']))

    plt.figure(figsize=(4, 3))
    plt.title('Objective function', fontweight='bold')
    plt.plot(iterations, info['J_star_list'], color='black', linewidth=0.75)
    plt.xticks(iterations)
    plt.xlabel('Iterations')
    plt.ylabel(r'$J(\Delta\theta)$')
    plt.tight_layout()

    # Save
    plt.savefig(result_folder + 'fig1' + fig_format1)
    plt.savefig(result_folder + 'fig1' + fig_format2)


def plot_sensitivity_matrix(results, result_folder):
    """Plots the sensitivity matrix.

    Parameters
    ----------
    results : dict
        A dictionary containing results from the FE model updating.
    result_folder : str
        Folder to save results.
    """

    # Variables
    info = results
    fig_format1 = '.png'
    fig_format2 = '.svg'

    # Normalize
    G1 = np.abs(info['G_matrices']['G1'])
    G1 = G1 / np.amax(G1)
    rows, cols = np.shape(G1)

    # 3D plot
    fig = plt.figure(figsize=(4, 3))
    ax = plt.axes(projection='3d')
    ax.set_title('Sensitivity matrix', fontweight='bold')

    for j in range(rows):

        # Centering of the bars
        dx = 0.25
        dy = 0.25

        # Coordinates of the bars
        x = [0 - dx, 1 - dx, 2 - dx]
        y = [j - dy, j - dy, j - dy]
        z = np.zeros(3)

        # Size of the bars
        dx_vec = [0.5, 0.5, 0.5]
        dy_vec = [0.5, 0.5, 0.5]
        dz_vec = G1[j, :]

        # Colormap
        cmap_alt1 = plt.cm.viridis(dz_vec)
        cmap_alt2 = plt.cm.rainbow(dz_vec)

        # Plot
        bar1 = ax.bar3d(x, y, z, dx_vec, dy_vec, dz_vec, color=cmap_alt1,
                        zsort='average', alpha=1.0)

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([r'$E$', r'$M_1$', r'$M_2$'])
    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels([r'$f_1$', r'$f_2$', r'$f_3$', r'$f_4$'])
    ax.set_zticks([0, 0.25, 0.5, 0.75, 1.0])
    
    # Save
    plt.savefig(result_folder + 'fig2' + fig_format1)
    plt.savefig(result_folder + 'fig2' + fig_format2)


def plot_mac_matrix(results, result_folder):
    """Plots the MAC matrix.

    Parameters
    ----------
    results : dict
        A dictionary containing results from the FE model updating.
    result_folder : str
        Folder to save results.
    """

    # Variables
    info = results
    fig_format1 = '.png'
    fig_format2 = '.svg'

    n_iterations = len(info['J_star_list']) - 1
    MAC_initial = info['MAC_initial']
    MAC_updated = info['MAC_updated']['MAC_updated' + str(n_iterations)]
    MAC_updated = np.round(MAC_updated, 2)
    rows, cols = np.shape(MAC_initial)

    # Plot parameters
    x_tick_list = np.arange(0, cols, 1)
    y_tick_list = np.arange(0, rows, 1)
    naming = []

    for k in range(cols):
        name = str(k+1)
        naming.append(name)

    # Updated MAC plot
    plt.figure(figsize=(4, 3))
    plt.imshow(MAC_updated, cmap='viridis', interpolation=None, vmin=0, vmax=1,
               origin='lower')
    plt.title('MAC', fontweight='bold')
    plt.colorbar()
    plt.xlabel('Identified modes', fontweight='bold')
    plt.ylabel('Numerical modes', fontweight='bold')
    plt.xticks(x_tick_list, naming)
    plt.yticks(y_tick_list, naming,
               rotation=90, va='center')

    for (ii, jj), number in np.ndenumerate(MAC_updated):
        if ii == jj:
            plt.text(ii, jj, '{:0.2f}'.format(number), ha='center', va='center',
                     color='black', fontsize=6)
        else:
            plt.text(ii, jj, '{:0.2}'.format(number), ha='center', va='center',
                     color='white', fontsize=6)

    plt.tight_layout()

    # Save
    plt.savefig(result_folder + 'fig3' + fig_format1)
    plt.savefig(result_folder + 'fig3' + fig_format2)
