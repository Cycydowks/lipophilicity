"""
Main script for training and evaluating lipophilicity prediction models.

This script loads the lipophilicity dataset, generates MACCS keys and Morgan fingerprints,
trains machine learning models, and evaluates their performance using RMSE.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from fingerprints import smiles_to_morgan, smiles_to_maccs


def main():
    """
    Main function to run the complete lipophilicity prediction pipeline.
    """
    print("=== Lipophilicity Prediction Analysis ===")
    print()
    
    # Get current conda environment name
    try:
        conda_env = os.getenv("CONDA_DEFAULT_ENV")
        if conda_env:
            print(f"Current Conda Environment: {conda_env}")
        else:
            # Alternative method if CONDA_DEFAULT_ENV is not set
            conda_env = os.getenv("CONDA_PREFIX")
            if conda_env:
                conda_env = os.path.basename(conda_env)
                print(f"Current Conda Environment: {conda_env}")
            else:
                print("Conda environment information not available")
    except Exception as e:
        print(f"Error retrieving conda environment: {e}")
        conda_env = "unknown"
    
    print()
    
    # Load the dataset
    data_file = "Lipophilicity.csv"
    try:
        df = pd.read_csv(data_file)
        print(f"Loaded {len(df)} molecules from dataset")
        print(f"Columns: {list(df.columns)}")
        
        smiles_list = df['smiles'].tolist()
        lipophilicity_values = df['exp'].values
        
        print(f"Lipophilicity range: {lipophilicity_values.min():.2f} to {lipophilicity_values.max():.2f}")
        
    except FileNotFoundError:
        print(f"Error: Could not find {data_file}")
        print("Please make sure your lipophilicity dataset is in the same directory as this script.")
        return
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return
    
    print("\nGenerating molecular fingerprints...")
    
    # Generate MACCS keys
    print("  - Generating MACCS keys...")
    maccs_fingerprints = smiles_to_maccs(smiles_list)
    
    # Generate Morgan fingerprints
    print("  - Generating Morgan fingerprints...")
    morgan_fingerprints = smiles_to_morgan(smiles_list, radius=3, nbits=2048)
    
    print(f"  - MACCS keys shape: {maccs_fingerprints.shape}")
    print(f"  - Morgan fingerprints shape: {morgan_fingerprints.shape}")
    
    # Split the data for both fingerprint types
    test_size = 0.2
    random_state = 42
    
    # MACCS keys split
    X_maccs_train, X_maccs_test, y_maccs_train, y_maccs_test = train_test_split(
        maccs_fingerprints, lipophilicity_values, 
        test_size=test_size, random_state=random_state
    )
    
    # Morgan fingerprints split
    X_morgan_train, X_morgan_test, y_morgan_train, y_morgan_test = train_test_split(
        morgan_fingerprints, lipophilicity_values, 
        test_size=test_size, random_state=random_state
    )
    
    print("\nTraining and evaluating models...")
    
    # Train MACCS keys model
    print("  - Training MACCS keys model...")
    maccs_model = RandomForestRegressor(n_estimators=100, random_state=42)
    maccs_model.fit(X_maccs_train, y_maccs_train)
    
    # Evaluate MACCS model
    maccs_pred = maccs_model.predict(X_maccs_test)
    maccs_rmse = np.sqrt(mean_squared_error(y_maccs_test, maccs_pred))
    
    print(f"    MACCS Keys Model Results:")
    print(f"      - Test RMSE: {maccs_rmse:.4f}")
    print(f"      - Number of features: {X_maccs_train.shape[1]}")
    print(f"      - Training samples: {X_maccs_train.shape[0]}")
    print(f"      - Test samples: {X_maccs_test.shape[0]}")
    
    # Train Morgan fingerprints model
    print("  - Training Morgan fingerprints model...")
    morgan_model = RandomForestRegressor(n_estimators=100, random_state=42)
    morgan_model.fit(X_morgan_train, y_morgan_train)
    
    # Evaluate Morgan model
    morgan_pred = morgan_model.predict(X_morgan_test)
    morgan_rmse = np.sqrt(mean_squared_error(y_morgan_test, morgan_pred))
    
    print(f"    Morgan Fingerprints Model Results:")
    print(f"      - Test RMSE: {morgan_rmse:.4f}")
    print(f"      - Number of features: {X_morgan_train.shape[1]}")
    print(f"      - Training samples: {X_morgan_train.shape[0]}")
    print(f"      - Test samples: {X_morgan_test.shape[0]}")
    
    # Summary results
    print("\n" + "="*60)
    print("FINAL RESULTS SUMMARY")
    print("="*60)
    print(f"MACCS Keys Model RMSE:        {maccs_rmse:.4f}")
    print(f"Morgan Fingerprints Model RMSE: {morgan_rmse:.4f}")
    
    if maccs_rmse < morgan_rmse:
        print(f"✓ MACCS Keys model performs better (lower RMSE by {morgan_rmse - maccs_rmse:.4f})")
    elif morgan_rmse < maccs_rmse:
        print(f"✓ Morgan Fingerprints model performs better (lower RMSE by {maccs_rmse - morgan_rmse:.4f})")
    else:
        print("Both models perform equally well")
    
    # Display environment info again for screenshot
    print(f"\nConda Environment: {conda_env}")
    print("="*60)
    
    print("\n✓ Analysis completed successfully!")
    
    return {
        'maccs_rmse': maccs_rmse,
        'morgan_rmse': morgan_rmse,
        'conda_env': conda_env
    }


if __name__ == "__main__":
    results = main()