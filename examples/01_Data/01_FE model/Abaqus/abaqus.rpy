# -*- coding: mbcs -*-
#
# Abaqus/CAE Release 2022 replay file
# Internal Version: 2021_09_15-19.57.30 176069
# Run by bjorntsv on Wed Dec 23 09:54:26 2026
#

# from driverUtils import executeOnCaeGraphicsStartup
# executeOnCaeGraphicsStartup()
#: Executing "onCaeGraphicsStartup()" in the site directory ...
from abaqus import *
from abaqusConstants import *
session.Viewport(name='Viewport: 1', origin=(0.951389, 0.953125), 
    width=140.044, height=94.55)
session.viewports['Viewport: 1'].makeCurrent()
from driverUtils import executeOnCaeStartup
executeOnCaeStartup()
execfile('ss_beam.py', __main__.__dict__)
#: The model "Model-1" has been created.
#: The model database has been saved to "C:\Users\bjorntsv\Dropbox\02_PhD\04_Projects\pyfemu\01_Data\01_FE model\Abaqus\ss_beam.cae".
#: Model: C:/Users/bjorntsv/Dropbox/02_PhD/04_Projects/pyfemu/01_Data/01_FE model/Abaqus/Analysis1.odb
#: Number of Assemblies:         1
#: Number of Assembly instances: 0
#: Number of Part instances:     1
#: Number of Meshes:             2
#: Number of Element Sets:       3
#: Number of Node Sets:          2
#: Number of Steps:              1
print 'RT script done'
#: RT script done
