"""Build the Morgan count fingerprint cache for the Enamine screen."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from omegaconf import OmegaConf
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from tqdm import tqdm


def main():
    data = OmegaConf.load("configs/enamine_screen.yaml").data
    with Path(data.path).open(newline="", encoding="utf-8") as handle:
        smiles = [row[data.smiles_column] for row in csv.DictReader(handle)]

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    output = Path(data.features)
    # Only publish the cache once every row has been written.
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / output.name
        features = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.uint16, shape=(len(smiles), 2048)
        )
        for i, smi in enumerate(tqdm(smiles, desc="Morgan fingerprints")):
            mol = Chem.MolFromSmiles(smi)
            if mol is None or not mol.GetNumAtoms():
                raise ValueError(f"Invalid SMILES at CSV row {i + 2}: {smi}")
            features[i] = generator.GetCountFingerprintAsNumPy(mol)
        features.flush()
        path.replace(output)


if __name__ == "__main__":
    main()
