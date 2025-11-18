# %%
import os

import numpy as np
import pandas as pd

import rdkit

from rdkit import Chem, DataStructs
from rdkit.Chem.AllChem import GetMorganGenerator
from rdkit.Chem import MACCSkeys

from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt

# pip install rdkit

# %%
path = "C:/Users/cynth/Downloads/Lipophilicity.csv"
os.path.exists(path)

# %%
data = pd.read_csv(path)
data

# %%
# Split the dataset into train and test sets.
train_data, test_data = train_test_split(data, test_size=0.2)
train_data.shape, test_data.shape

# %%
# Create a Morgan fingerprint generator object.
# For Morgan fingerprints, we can specify the radius and the number of bits.
mfgen = GetMorganGenerator(radius=3, fpSize=2048)
# For training data
train_fp = []
for s in train_data["smiles"]:
    mol = Chem.MolFromSmiles(s)
    fp = mfgen.GetFingerprint(mol)
    train_fp.append(fp)
train_fp = np.array(train_fp)
print(train_fp.shape)

# %%
# For test data
test_fp = []
for s in test_data["smiles"]:
    mol = Chem.MolFromSmiles(s)
    fp = mfgen.GetFingerprint(mol)
    test_fp.append(fp)
test_fp = np.array(test_fp)
print(test_fp.shape)

# %%
# Generate MACCS keys
# For training data
train_maccs = []
for s in train_data["smiles"]:
    mol = Chem.MolFromSmiles(s)
    fp = MACCSkeys.GenMACCSKeys(mol)
    train_maccs.append(fp)
train_maccs = np.array(train_maccs)
print(train_maccs.shape)

# %%
# For test data
test_maccs = []
for s in test_data["smiles"]:
    mol = Chem.MolFromSmiles(s)
    fp = MACCSkeys.GenMACCSKeys(mol)
    test_maccs.append(fp)
test_maccs = np.array(test_maccs)
print(test_maccs.shape)

# %%
# targets
train_targets = train_data["exp"]
test_targets = test_data["exp"]

# Scale the targets
scaler = StandardScaler()
train_targets_scaled = scaler.fit_transform(train_targets.values.reshape(-1, 1)).ravel()

# %%
# Train MLPRegressor Model on Morgan fingerprints
mlp_morgan = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
mlp_morgan.fit(train_fp, train_targets_scaled)

# %%
# Make predictions on scaled targets
mlp_morgan_test_preds = mlp_morgan.predict(test_fp)

# %%
# Inverse transform the predictions to original scale
mlp_morgan_test_preds_rescaled = scaler.inverse_transform(mlp_morgan_test_preds.reshape(-1, 1)).ravel()


# %%
# Train MLPRegressor on MACCS keys
mlp_maccs = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
mlp_maccs.fit(train_maccs, train_targets_scaled)


# %%
# Make predictions on scaled targets
mlp_maccs_test_preds = mlp_maccs.predict(test_maccs)

# Inverse transform the predictions to original scale
mlp_maccs_test_preds_rescaled = scaler.inverse_transform(mlp_maccs_test_preds.reshape(-1, 1)).ravel()

# %%
# Evaluate performance using RMSE on original Targets
mlp_morgan_test_rmse = root_mean_squared_error(test_targets, mlp_morgan_test_preds_rescaled)
mlp_morgan_test_r2 = r2_score(test_targets, mlp_morgan_test_preds_rescaled) 
print(f"MLP Morgan - Test RMSE: {mlp_morgan_test_rmse:.3f}")

mlp_maccs_test_rmse = root_mean_squared_error(test_targets, mlp_maccs_test_preds_rescaled)
mlp_maccs_test_r2 = r2_score(test_targets, mlp_maccs_test_preds_rescaled)
print(f"MLP MACCS - Test RMSE: {mlp_maccs_test_rmse:.3f}")

# %%

# Create comparison plots 
fig, ax = plt.subplots(1, 2, figsize=(14, 6))

# Morgan fingerprints
ax[0].scatter(test_targets, mlp_morgan_test_preds_rescaled, alpha=0.6)
ax[0].plot([test_targets.min(), test_targets.max()], [test_targets.min(), test_targets.max()], 'r--')      
ax[0].set_xlabel('Actual Lipophilicity')
ax[0].set_ylabel('Predicted Lipophilicity')
ax[0].plot([-2, 6], [-2, 6], color="black")
ax[0].annotate(f"RMSE: {mlp_morgan_test_rmse:.2f}", (-2, 5))
ax[0].set_title('MLP Morgan Fingerprints') 

# MACCS keys
ax[1].scatter(test_targets, mlp_maccs_test_preds_rescaled, alpha=0.6)
ax[1].plot([test_targets.min(), test_targets.max()], [test_targets.min(), test_targets.max()], 'r--') 
ax[1].set_xlabel('Actual Lipophilicity')
ax[1].set_ylabel('Predicted Lipophilicity') 
ax[1].plot([-2, 6], [-2, 6], color="black")
ax[1].annotate(f"RMSE: {mlp_maccs_test_rmse:.2f}", (-2, 5))
ax[1].set_title('MLP MACCS Keys')  

plt.tight_layout()
plt.show()


