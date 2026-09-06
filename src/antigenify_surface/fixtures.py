"""Small mathematical graph fixtures used by unit tests and examples."""

import torch
from torch_geometric.data import Data


def toy_graph(seed: int = 0) -> Data:
    """Return a deterministic, typed graph with no biological interpretation."""
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(8, 75, generator=rng)
    x[:, 65:70] = 1
    x[:, 70:75] = 0
    edges = torch.tensor(
        [
            [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7],
            [1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6],
        ],
        dtype=torch.int64,
    )
    attr = torch.zeros(edges.shape[1], 7, dtype=torch.float32)
    attr[:, 0], attr[:, 5] = 0.8, 1
    return Data(
        x=x,
        edge_index=edges,
        edge_attr=attr,
        pos=torch.arange(24).reshape(8, 3).float(),
        y=x[:, 60:65].clone(),
        target_valid=torch.ones(8, 5, dtype=torch.bool),
        surf_mask=torch.ones(8, dtype=torch.bool),
        residue_index=torch.arange(8, dtype=torch.int64) // 2,
        num_residues=4,
        atom_ids=[f"A:{i // 2}:X{i}" for i in range(8)],
        structure_id=f"synthetic-{seed}",
        feature_hash="synthetic-v1",
    )
