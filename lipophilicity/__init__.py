"""
Lipophilicity Prediction Package

A Python package for predicting molecular lipophilicity using fingerprint-based machine learning models.
"""

__version__ = "1.0.0"
__author__ = "Cycydowks"

from .fingerprints import smiles_to_morgan, smiles_to_maccs

__all__ = ["smiles_to_morgan", "smiles_to_maccs"]