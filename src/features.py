"""Shared feature extraction for training and prediction."""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

def describe(smiles):
    # Canonicalization gives equivalent molecular strings the same representation.
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError('Enter a valid molecular SMILES.')
    canonical = Chem.MolToSmiles(mol)
    mol = Chem.MolFromSmiles(canonical)
    return mol, canonical, Descriptors.CalcMolDescriptors(mol, missingVal=np.nan)
