# Lipophilicity Prediction Package

A Python package for predicting molecular lipophilicity using fingerprint-based machine learning models. This package implements MACCS keys and Morgan fingerprint approaches to train predictive models on lipophilicity datasets.

## Description

This repository contains tools to:
- Generate molecular fingerprints (MACCS keys and Morgan fingerprints) from SMILES strings
- Train machine learning models to predict lipophilicity values
- Evaluate and compare model performance using RMSE metrics
- Analyze different fingerprint representations for lipophilicity prediction

## Installation

### Prerequisites

You need to have conda installed on your system. If you don't have conda, install it from [Anaconda](https://www.anaconda.com/products/distribution)

### Setting up the environment

1. Clone this repository:
https://github.com/Cycydowks/lipophilicity.git   
cd lipophilicity

2. Create the conda environment using the provided `environment.yml` file:
conda env create -f environment.yml

3. Activate the environment:
conda activate lipophilicity

## Usage

Navigate to the `lipophilicity` package directory and run the analysis:

cd lipophilicity
python model_training.py

This will:
- Load the lipophilicity dataset
- Generate MACCS keys and Morgan fingerprints for all molecules
- Train separate models for each fingerprint type
- Evaluate both models and display RMSE results
- Show the current conda environment information


## Dependencies

- Python 3.9+
- RDKit 
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Jupyter

## License

This project is licensed under the BSD 3-Clause License - see the [LICENSE](LICENSE) file for details.

## Author

Cynthia_Obondo
