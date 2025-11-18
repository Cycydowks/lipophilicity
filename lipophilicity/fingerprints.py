from rdkit import Chem
from rdkit.Chem import MACCSkeys
from rdkit.Chem.AllChem import GetMorganGenerator
import numpy as np

def smiles_to_morgan(smiles_list, radius=3, nbits=2048):
    mfgen = GetMorganGenerator(radius=radius, fpSize=nbits)
    fps = []
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        fp = mfgen.GetFingerprint(mol)
        fps.append(fp)
    return np.array(fps)

def smiles_to_maccs(smiles_list):
    fps = []
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        fp = MACCSkeys.GenMACCSKeys(mol)
        fps.append(fp)
    return np.array(fps)