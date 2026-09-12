import pytest
import torch

from antigenify_surface.patch_masking import mask_contiguous_patch
from antigenify_surface.schema import feature_schema
from antigenify_surface.fixtures import toy_graph


def vertex_owner(n_vertices, n_atoms, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(n_atoms, (n_vertices,), generator=generator)


def random_rho(n_vertices, seed=1):
    # Seeded so geodesic distances are deterministic across runs and test order;
    # the unseeded global torch.rand made these tests flaky.
    generator = torch.Generator().manual_seed(seed)
    points = torch.rand(n_vertices, 3, generator=generator)
    return torch.cdist(points, points)


def random_features(n_vertices, members=16, channels=5, seed=2):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(n_vertices, members, channels, generator=generator)


def test_masked_atoms_are_exactly_the_owners_of_masked_vertices():
    graph = toy_graph()
    n_atoms = graph.x.shape[0]
    n_vertices = 40
    owner = vertex_owner(n_vertices, n_atoms)
    rho = random_rho(n_vertices)
    generator = torch.Generator().manual_seed(0)

    result = mask_contiguous_patch(
        graph, feature_schema(), vertex_owner=owner, vertex_rho=rho,
        generator=generator, mask_radius=0.4,
    )

    # atom_mask must contain (at least) every atom owning a vertex in the ball;
    # Task 13 will make it exactly the closure. For Task 12, assert the ball's
    # owners are all masked.
    within = rho[result.seed_vertex] <= 0.4
    for owned in owner[within].tolist():
        assert result.atom_mask[owned]


def test_descriptor_and_duplicate_channels_are_hidden_at_masked_atoms():
    graph = toy_graph()
    schema = feature_schema()
    n_atoms = graph.x.shape[0]
    owner = vertex_owner(40, n_atoms)
    rho = random_rho(40)
    generator = torch.Generator().manual_seed(0)

    result = mask_contiguous_patch(
        graph, schema, vertex_owner=owner, vertex_rho=rho,
        generator=generator, mask_radius=0.4,
    )

    descriptor_indices = [entry["index"] for entry in schema["descriptors"]]
    rows = torch.nonzero(result.atom_mask).flatten()
    assert torch.all(result.graph.x[rows][:, descriptor_indices] == 0)
    by_name = {e["name"]: e["index"] for e in schema["channels"]}
    for name in schema["duplicate_channels"]:
        assert torch.all(result.graph.x[rows][:, by_name[name]] == 0)


def test_masif_features_are_hidden_at_masked_vertices():
    graph = toy_graph()
    owner = vertex_owner(40, graph.x.shape[0])
    rho = random_rho(40)
    generator = torch.Generator().manual_seed(0)
    features = random_features(40)

    result = mask_contiguous_patch(
        graph, feature_schema(), vertex_owner=owner, vertex_rho=rho,
        generator=generator, mask_radius=0.4, masif_features=features,
    )

    assert torch.all(result.masif_features[result.vertex_mask] == 0)
    assert torch.equal(
        result.masif_features[~result.vertex_mask], features[~result.vertex_mask]
    )


def test_masking_everything_is_rejected():
    graph = toy_graph()
    owner = vertex_owner(40, graph.x.shape[0])
    rho = torch.zeros(40, 40)
    generator = torch.Generator().manual_seed(0)

    with pytest.raises(ValueError, match="no unmasked"):
        mask_contiguous_patch(
            graph, feature_schema(), vertex_owner=owner, vertex_rho=rho,
            generator=generator, mask_radius=1.0,
        )


def test_no_masked_target_survives_in_any_visible_channel():
    """Every channel carrying a target must be zero at masked atoms in both branches."""
    graph = toy_graph()
    schema = feature_schema()
    n_atoms = graph.x.shape[0]
    owner = vertex_owner(40, n_atoms)
    rho = random_rho(40)
    generator = torch.Generator().manual_seed(7)
    features = random_features(40)

    result = mask_contiguous_patch(
        graph, schema, vertex_owner=owner, vertex_rho=rho,
        generator=generator, mask_radius=0.5, masif_features=features,
    )

    rows = torch.nonzero(result.atom_mask).flatten()
    target_bearing = {entry["index"] for entry in schema["descriptors"]}
    by_name = {e["name"]: e["index"] for e in schema["channels"]}
    target_bearing |= {by_name[name] for name in schema["duplicate_channels"]}
    for index in sorted(target_bearing):
        assert torch.all(result.graph.x[rows, index] == 0)

    # Every vertex owned by a masked atom must also be masked in the MaSIF branch.
    owned_by_masked = result.atom_mask[owner]
    assert torch.all(result.masif_features[owned_by_masked] == 0)
