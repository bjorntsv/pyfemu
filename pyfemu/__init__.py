# -- coding utf-8 --

"""
Finite element (FE) model updating in Python
--------------------------------------------

pyfemu is a package for FE model updating (calibration) in Python. It provides
tools and functions for calibrating FE models developed in Python and Abaqus.
The framework of sensitivity-based FE model updating is implemented and the
package is currently based only on examples.
"""

from . import postprocessing
from . import structures
from . import optimize
