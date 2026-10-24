# The metadata lives in setup.cfg; this shim only exists so that the
# legacy "setup.py develop" path of older pip/setuptools works too.
from setuptools import setup

setup()
