"""Turn SMILES into interpretable descriptors + Morgan fingerprints, and assign scaffolds."""
import numpy as np, pandas as pd
from multiprocessing import Pool
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog("rdApp.*")

NBITS = 256
DESC = ["MolWt","MolLogP","TPSA","NumRings","NumAromaticRings","FractionCSP3",
        "NumRotBonds","NumHDonors","NumHAcceptors","HeavyAtoms","MolMR",
        "NumN","NumO","NumS","NumAromaticHeterocycles","BertzCT","NumSp2"]

def _desc(mol) -> list[float]:
    """Seventeen interpretable RDKit descriptors for one molecule."""
    syms = [a.GetSymbol() for a in mol.GetAtoms()]
    return [Descriptors.MolWt(mol), Crippen.MolLogP(mol), rdMolDescriptors.CalcTPSA(mol),
            rdMolDescriptors.CalcNumRings(mol), rdMolDescriptors.CalcNumAromaticRings(mol),
            rdMolDescriptors.CalcFractionCSP3(mol), rdMolDescriptors.CalcNumRotatableBonds(mol),
            rdMolDescriptors.CalcNumHBD(mol), rdMolDescriptors.CalcNumHBA(mol),
            mol.GetNumHeavyAtoms(), Crippen.MolMR(mol),
            syms.count("N"), syms.count("O"), syms.count("S"),
            rdMolDescriptors.CalcNumAromaticHeterocycles(mol), Descriptors.BertzCT(mol),
            sum(a.GetHybridization() == Chem.HybridizationType.SP2 for a in mol.GetAtoms())]

def _one(smi: str):
    """Descriptors, Morgan fingerprint and Murcko scaffold for one SMILES string."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2, nBits=NBITS)
    core = MurckoScaffold.GetScaffoldForMol(mol)
    scaf = Chem.MolToSmiles(core) or "ACYCLIC"
    return _desc(mol), np.frombuffer(bytes(fp.ToBitString(), "ascii"), dtype=np.uint8) - 48, scaf

def run() -> None:
    """Featurise every molecule and write features.npz and scaffolds.csv."""
    df = pd.read_csv("data/gdb13_tadf.csv")
    df.columns = ["smiles", "st_gap", "osc", "multi", "time_s"]
    before = len(df)
    df = df.drop_duplicates("smiles").reset_index(drop=True)
    print(f"dropped {before - len(df)} duplicate SMILES -> {len(df)} molecules")

    with Pool(2) as p:
        out = p.map(_one, df["smiles"].tolist(), chunksize=2000)
    ok = [i for i, o in enumerate(out) if o is not None]
    print(f"parsed {len(ok)} / {len(df)}")

    D = np.array([out[i][0] for i in ok], dtype=np.float32)
    F = np.vstack([out[i][1] for i in ok]).astype(np.uint8)
    S = [out[i][2] for i in ok]
    y = df.iloc[ok][["st_gap", "osc", "multi"]].to_numpy(np.float32)

    np.savez_compressed("data/features.npz", D=D, F=F, y=y)
    pd.DataFrame({"smiles": df.iloc[ok]["smiles"].values, "scaffold": S}).to_csv(
        "data/scaffolds.csv", index=False)
    print("descriptors", D.shape, "fingerprints", F.shape,
          "| unique scaffolds:", len(set(S)))

if __name__ == "__main__":
    run()
