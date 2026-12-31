![](logo.svg)

# FE model updating in Python

Finite element (FE) model updating in Python. The framework of sensitivity-based FE model updating is implemented in Python and validated through a simple numerical case study utilizing FE models established directly in Python or any release of the FE model program ABAQUS.

Please cite both the original research paper which the code was developed for [1], and the code [2], if used for research purposes.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19333654.svg)](https://doi.org/10.5281/zenodo.19333654)

## Installation
Install via the Python Package Indeck PyPI

```
pip install pyfemu
```

or install directly by downloading or cloning/forking the repository.

# Quick start
Access all the features of the pyfemu package by installing and importing the package:

```
from pyfemu import structures, optimize, postprocessing
```

After installing, simply run *example_1_python.py* followed by *example_postprocessing.py* for a full demonstration of the features provided by the package.

## Content

<p align="center">
  <img width=400 height=125 src="ss_beam.svg">
</p>

FE model updating is performed by considering a simply supported beam. The files include:
- Implementation of the *theoretical framework* of sensitivity-based FE model updating by perturbation analysis.
- Demonstration of an *analysis framework*, or workflow setup, utilizing the FE model established directly in Python or the numerical FE model program ABAQUS.
- [Description of a numerical case study](https://www.researchgate.net/publication/354380166_FE_model_updating_in_Python), including results for validation (demonstrated for the previous release v2.0.1 using Abaqus).

The easiest way to get into the use and understanding is to download and run the example files in the example folder.
 
For additional details of theory, implementation and use, please see the references below. Examples of results from the postprocessing is shown in the [description of the numerical case study](https://www.researchgate.net/publication/354380166_FE_model_updating_in_Python).

![](fig2.svg)
![](fig3.svg)

## Other
The numerical FE model currently works with ABAQUS/CAE up to and including release 2025. The Abaqus software is needed to run the Abaqus FE model example.

## Support

Please [open an issue](https://github.com/bjorntsv/pyfemu/issues/new) for support.

## References
[1]	B. T. Svendsen, Ø. W. Petersen, G. T. Frøseth, and A. Rønnquist, “Improved finite element model updating of a full-scale steel bridge using sensitivity analysis,” Struct. Infrastruct. Eng., pp. 1–17, Jul. 2021, doi: https://doi.org/10.1080/15732479.2021.1944227.

[2]	B. T. Svendsen, “FE model updating in Python.” 2020. doi: http://doi.org/10.5281/zenodo.4243875.