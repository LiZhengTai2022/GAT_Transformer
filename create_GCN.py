import torch
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdmolops, EnumerateStereoisomers
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler
import joblib

def smiles_augmentation(smiles, num_augmented_samples):
    mol = Chem.MolFromSmiles(smiles)
    isomers = list(EnumerateStereoisomers.EnumerateStereoisomers(mol))
    augmented_smiles = [Chem.MolToSmiles(mol, doRandom=True) for mol in isomers]
    
    # If less than num_augmented_samples isomers, fill with the original smiles
    if len(augmented_smiles) < num_augmented_samples:
        augmented_smiles.extend([smiles]*(num_augmented_samples - len(augmented_smiles)))
    
    return augmented_smiles

def smiles_to_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        atom_features = [[atom.GetAtomicNum(), atom.GetFormalCharge(), atom.GetTotalDegree()] for atom in mol.GetAtoms()]
        adjacency_matrix = rdmolops.GetAdjacencyMatrix(mol)
        return atom_features, adjacency_matrix
    else:
        return None

# Load data
data = pd.read_csv('kiba_train.csv')

# Augment data
num_augmented_samples = 5
data['smiles'] = data['smiles'].apply(lambda x: smiles_augmentation(x, num_augmented_samples))
data = data.explode('smiles')

compounds = data['smiles'].apply(smiles_to_graph)

graph_data_list = []
for atom_features, adjacency_matrix in compounds:
    edge_index = torch.tensor(np.array(np.nonzero(adjacency_matrix)), dtype=torch.long)
    x_comp = torch.tensor(atom_features, dtype=torch.float).view(-1, 3)  # 3 for the number of atom features
    data_comp = Data(x=x_comp, edge_index=edge_index)
    graph_data_list.append(data_comp)

sequences = data['sequence'].values
char_to_int = {c: i for i, c in enumerate(sorted(set(''.join(sequences))))}
num_protein_features = len(char_to_int) + 1

MAX_SEQ_LEN = 512
sequences_encoded = []
for seq in sequences:
    seq_encoded = [char_to_int[char] for char in seq]
    if len(seq_encoded) > MAX_SEQ_LEN:
        seq_encoded = seq_encoded[:MAX_SEQ_LEN]
    else:
        seq_encoded.extend([0]*(MAX_SEQ_LEN - len(seq_encoded)))
    sequences_encoded.append(torch.tensor(seq_encoded, dtype=torch.long))

attention_masks = []
for seq_encoded in sequences_encoded:
    mask = [int(token > 0) for token in seq_encoded]
    attention_masks.append(torch.tensor(mask))

labels = data['affinity'].values
scaler = StandardScaler()
labels = scaler.fit_transform(labels.reshape(-1, 1))

X_temp_comp, X_valid_comp, y_temp, y_valid = train_test_split(graph_data_list, labels, test_size=0.2, random_state=42)
X_train_comp, X_test_comp, y_train, y_test = train_test_split(X_temp_comp, y_temp, test_size=0.25, random_state=42)

X_temp_seq, X_valid_seq = train_test_split(sequences_encoded, test_size=0.2, random_state=42)
X_train_seq, X_test_seq = train_test_split(X_temp_seq, test_size=0.25, random_state=42)

masks_temp, masks_valid = train_test_split(attention_masks, test_size=0.2, random_state=42)
masks_train, masks_test = train_test_split(masks_temp, test_size=0.25, random_state=42)

torch.save(X_train_comp, 'X_train_comp.pt')
torch.save(X_test_comp, 'X_test_comp.pt')
torch.save(X_valid_comp, 'X_valid_comp.pt')

torch.save(X_train_seq, 'X_train_seq.pt')
torch.save(X_test_seq, 'X_test_seq.pt')
torch.save(X_valid_seq, 'X_valid_seq.pt')

torch.save(masks_train, 'masks_train.pt')
torch.save(masks_test, 'masks_test.pt')
torch.save(masks_valid, 'masks_valid.pt')

torch.save(y_train, 'y_train.pt')
torch.save(y_test, 'y_test.pt')
torch.save(y_valid, 'y_valid.pt')

torch.save(char_to_int, 'char_to_int.pt')
torch.save(num_protein_features, 'num_protein_features.pt')

joblib.dump(scaler, 'scaler.pkl')
