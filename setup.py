"""
Setup script for Gender Detection System.
Enables installation via: pip install -e .
"""

from setuptools import setup, find_packages

setup(
    name="gender-detection-system",
    version="2.0.0",
    packages=find_packages(),
    python_requires=">=3.10",
)
