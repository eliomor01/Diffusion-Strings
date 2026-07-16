import pytest

torch = pytest.importorskip("torch")

from diffusion_strings.dynamics import (
    b_transport,
    dynamic_string_method_T0_singular,
    dynamic_string_method_Tfinite_continuous,
    dynamic_string_method_Tfinite_singular,
    pure_string_sampling,
    voronoi_cell_conserved,
)


def test_b_transport_integrates_constant_field():
    x = torch.tensor([0.0, 1.0])
    times = torch.linspace(0.0, 1.0, 5)

    result = b_transport(x, lambda y, t: torch.ones_like(y), times)

    assert torch.allclose(result, x + 1.0)


def test_b_transport_forwards_extra_field_arguments():
    x = torch.tensor([0.0, 1.0])
    times = torch.linspace(0.0, 1.0, 3)

    result = b_transport(
        x,
        lambda y, t, label, scale=1.0: torch.full_like(y, label * scale),
        times,
        2.0,
        scale=0.5,
    )

    assert torch.allclose(result, x + 1.0)


def test_pure_string_sampling_constant_field():
    string = torch.tensor([[0.0], [1.0], [2.0]])

    result = pure_string_sampling(
        string,
        lambda y, t: torch.ones_like(y),
        n_timesteps=2,
        reparam_every=None,
    )

    assert torch.allclose(result, string + 1.0)


def test_pure_string_sampling_forwards_extra_field_arguments():
    string = torch.tensor([[0.0], [1.0], [2.0]])

    result = pure_string_sampling(
        string,
        lambda y, t, label, scale=1.0: torch.full_like(y, label * scale),
        2,
        None,
        2.0,
        scale=0.5,
    )

    assert torch.allclose(result, string + 1.0)


def test_voronoi_cell_conserved_measures_distance_over_all_state_dimensions():
    # State is a 2x2 matrix per image, so walkers are 4-D and the metric must
    # reduce dims (2, 3). A walker sitting exactly on its own principal image is
    # inside its cell; one moved onto its neighbour's image is not.
    principal = torch.zeros((2, 2, 2))
    principal[1] = 3.0
    walkers = principal.unsqueeze(0).clone()
    walkers[0, 1] = 0.0

    is_inside = voronoi_cell_conserved(walkers, principal)

    assert is_inside.shape == (1, 2)
    assert bool(is_inside[0, 0])
    assert not bool(is_inside[0, 1])


def test_dynamic_string_method_tfinite_continuous_runs_with_expanded_walkers():
    # Walkers are built with expand(), which produces a stride-0 view. Any
    # reshaping of them must tolerate that rather than requiring contiguity.
    string = torch.tensor([[0.0], [1.0], [2.0]])

    result = dynamic_string_method_Tfinite_continuous(
        string,
        lambda y, t: torch.zeros_like(y),
        lambda y, t: torch.zeros_like(y),
        T=0.0,
        n_timesteps=2,
        n_walkers=3,
        schedule=torch.tensor([1.0, 1.0]),
        gamma_norm=0.1,
        update_coefficient=0.5,
        max_algostep=None,
    )

    assert result.shape == string.shape
    assert torch.isfinite(result).all()


def test_dynamic_string_method_tfinite_singular_forwards_extra_field_arguments():
    # field_args must reach the field callables. Unpacking them at a call site
    # that also names reparam_every= binds them to that slot instead.
    string = torch.tensor([[0.0], [1.0], [2.0]])

    principal, walkers = dynamic_string_method_Tfinite_singular(
        string,
        lambda y, t, label, scale=1.0: torch.full_like(y, label * scale),
        lambda y, t, label, scale=1.0: torch.zeros_like(y),
        0.0,
        4,
        torch.tensor([0.5]),
        torch.tensor([1.0]),
        2,
        1,
        1,
        0.1,
        0.5,
        2.0,
        scale=0.5,
    )

    assert principal.shape == string.shape
    assert walkers.shape == (2, *string.shape)
    assert torch.isfinite(principal).all()
    assert torch.isfinite(walkers).all()


def test_dynamic_string_method_t0_singular_is_explicitly_unimplemented():
    with pytest.raises(NotImplementedError):
        dynamic_string_method_T0_singular(
            torch.zeros(2, 1),
            lambda x, t: x,
            lambda x, t: x,
            10,
            torch.tensor([0.5]),
            torch.tensor([1.0]),
            1.0,
            None,
            None,
        )
