# -*- coding: utf-8 -*-

from setuptools import setup, find_packages

with open("README.md", "r") as file:
    long_description = file.read()

setup(
      name = 'pyfemu',
      version = '3.0.1',
      author = 'Bjørn T. Svendsen',
      author_email = 'bjorn.thomas.svendsen@gmail.com',
      description = 'FE model updating in Python for structural dynamics applications.',
      license = 'MIT',
      long_description = long_description,
      long_description_content_type = 'text/markdown',
      url = 'https://github.com/bjorntsv/pyfemu',
      download_url = 'https://github.com/bjorntsv/pyfemu/archive/refs/tags/v3.0.1.tar.gz',
      keywords = ['abaqus', 'finite element analysis', 'model updating', 'optimization', 'structural engineering'],
      packages=find_packages(include=['pyfemu', 'pyfemu.*']),
      classifiers = [
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent'],
      install_requires = ['numpy', 'scipy', 'matplotlib'],
      python_requires = '>=3.7',
      )
