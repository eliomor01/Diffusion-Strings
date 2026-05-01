import pytest

torch = pytest.importorskip("torch")

from diffusion_strings.reparametrization import (
    rotvec_to_rotmat,
    uniform_string_repametrize_rn_linear,
    uniform_string_repametrize_rn_cubic,
    uniform_string_repametrize_se3_linear,
    uniform_string_repametrize_so3_linear,
)


def test_uniform_string_reparametrize_rn_line_segment():
    string = torch.tensor([[0.0, 0.0], [2.0, 0.0]], dtype=torch.float64)

    result = uniform_string_repametrize_rn_linear(string, 3)

    expected = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], dtype=torch.float64)
    assert torch.allclose(result, expected)


def test_uniform_string_reparametrize_rn_constant_string():
    string = torch.tensor([[1.0, -2.0], [1.0, -2.0]], dtype=torch.float64)

    result = uniform_string_repametrize_rn_linear(string, 4)

    assert result.shape == (4, 2)
    assert torch.allclose(result, string[:1].expand(4, 2))


def test_uniform_string_reparametrize_rn_cubic_preserves_line_segment():
    string = torch.tensor([[0.0, 0.0], [2.0, 0.0]], dtype=torch.float64)

    result = uniform_string_repametrize_rn_cubic(string, 5)

    expected = torch.tensor(
        [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [1.5, 0.0], [2.0, 0.0]],
        dtype=torch.float64,
    )
    assert torch.allclose(result, expected)


def test_uniform_string_reparametrize_rn_cubic_preserves_endpoints():
    string = torch.tensor(
        [[0.0, 0.0], [1.0, 1.0], [3.0, -1.0], [4.0, 0.0]],
        dtype=torch.float64,
    )

    result = uniform_string_repametrize_rn_cubic(string, 7)

    assert result.shape == (7, 2)
    assert torch.allclose(result[0], string[0])
    assert torch.allclose(result[-1], string[-1])


def test_uniform_string_reparametrize_so3_preserves_endpoints_and_midpoint():
    identity = torch.eye(3, dtype=torch.float64)
    end = rotvec_to_rotmat(torch.tensor([0.0, 0.0, torch.pi], dtype=torch.float64))
    string = torch.stack([identity, end])

    result = uniform_string_repametrize_so3_linear(string, 3)
    midpoint = rotvec_to_rotmat(torch.tensor([0.0, 0.0, torch.pi / 2], dtype=torch.float64))

    assert torch.allclose(result[0], identity, atol=1e-10)
    assert torch.allclose(result[1], midpoint, atol=1e-10)
    assert torch.allclose(result[2], end, atol=1e-10)


def test_uniform_string_reparametrize_se3_is_explicitly_unimplemented():
    with pytest.raises(NotImplementedError):
        uniform_string_repametrize_se3_linear(torch.zeros(2, 3), torch.eye(3).expand(2, 3, 3), 4)
