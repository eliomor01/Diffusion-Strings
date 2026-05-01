import torch
from torch.nn.functional import normalize
from .so3 import rotmat_to_theta, rotmat_to_generator, generator_to_rotmat, rotvec_to_rotmat

def _segment_lengths(segments):
    """Return Euclidean lengths after flattening all non-string dimensions."""
    return torch.linalg.vector_norm(segments.reshape(segments.shape[0], -1), ord=2, dim=1)

def uniform_string_repametrize_rn_linear (string, n_new, merge_tol=1e-6):
    """Resample a Euclidean string to uniformly spaced arc-length points."""
    segments = torch.diff(string, dim=0)
    seglenghts = _segment_lengths(segments)
    total_lenght = torch.sum(seglenghts)
    threshold = 0 if merge_tol is None else merge_tol * total_lenght

    if string.shape[0] == 1 or total_lenght <= torch.finfo(string.dtype).eps:
        return string[0].unsqueeze(0).expand(n_new, *string.shape[1:]).clone()

    if not (merge_tol is None): 
        merged_points = [string[0]]
        for point in string[1:]:
            distance = torch.linalg.vector_norm((point - merged_points[-1]).reshape(-1), ord=2)
            if distance < threshold:
                merged_points[-1] = 0.5 * (merged_points[-1] + point)
            else:
                merged_points.append(point)

        string = torch.stack(merged_points, dim=0)

    segments = torch.diff(string, dim=0)
    seglenghts = _segment_lengths(segments)
    total_lenght = torch.sum(seglenghts)
    if string.shape[0] == 1 or total_lenght <= torch.finfo(string.dtype).eps:
        return string[0].unsqueeze(0).expand(n_new, *string.shape[1:]).clone()
    
    cumlenghts = torch.cat([torch.zeros(1, dtype=string.dtype, device=string.device), torch.cumsum(seglenghts, dim=0)], dim=0)

    new_cumlenghts = torch.linspace(0,1,n_new, dtype=string.dtype, device=string.device)*cumlenghts[-1]

    n_extradims = segments.ndim - 1
    if n_extradims == 0:
        new_shape = (n_new,)
    else:
        new_shape = (n_new, *string.shape[1:])

    new_string = torch.empty(new_shape, device=string.device)
    ind = torch.empty_like(new_cumlenghts, dtype=torch.long, device=string.device)
    torch.searchsorted(cumlenghts, new_cumlenghts, out=ind)
    ind -= 1
    ind = torch.clamp(ind, 0, cumlenghts.shape[0] - 2)

    relative_progression = (new_cumlenghts - cumlenghts[ind])/seglenghts[ind]
    new_string = string[ind] + segments[ind]*relative_progression.view(-1, *[1]*n_extradims)
    return new_string

def uniform_string_repametrize_so3_linear (string, n_new, merge_tol=1e-6):
    """Resample an SO(3) string to approximately uniform rotational spacing."""
    assert string.shape[-2:] == (3,3)
    segments = torch.matmul(string[:-1].transpose(-1,-2), string[1:])
    seglenghts = rotmat_to_theta(segments)
    total_lenght = torch.sum(seglenghts)
    threshold = 0 if merge_tol is None else merge_tol * total_lenght

    if string.shape[0] == 1 or total_lenght <= torch.finfo(string.dtype).eps:
        return string[0].unsqueeze(0).expand(n_new, *string.shape[1:]).clone()

    if not (merge_tol is None): 
        merged_points = [string[0]]
        for point in string[1:]:
            distance = torch.linalg.vector_norm((point - merged_points[-1]).reshape(-1), ord=2)
            if distance < threshold:
                merged_points[-1] = 0.5 * (merged_points[-1] + point)
            else:
                merged_points.append(point)

        string = torch.stack(merged_points, dim=0)

    relative_segments = torch.matmul(string[:-1].transpose(-1,-2), string[1:])
    generators, seglenghts = rotmat_to_generator(relative_segments)
    total_lenght = torch.sum(seglenghts)
    if string.shape[0] == 1 or total_lenght <= torch.finfo(string.dtype).eps:
        return string[0].unsqueeze(0).expand(n_new, *string.shape[1:]).clone()
    
    cumlenghts = torch.cat([torch.zeros(1, dtype=string.dtype, device=string.device), torch.cumsum(seglenghts, dim=0)], dim=0)

    new_cumlenghts = torch.linspace(0,1,n_new, dtype=string.dtype, device=string.device)*cumlenghts[-1]

    ind = torch.empty_like(new_cumlenghts, dtype=torch.long, device=string.device)
    torch.searchsorted(cumlenghts, new_cumlenghts, out=ind)
    ind -= 1
    ind = torch.clamp(ind, 0, cumlenghts.shape[0] - 2)

    relative_progression = (new_cumlenghts - cumlenghts[ind])/seglenghts[ind]
    delta = generator_to_rotmat(relative_progression * seglenghts[ind], generators[ind])
    return torch.matmul(string[ind], delta)

def uniform_string_repametrize_se3_linear (translations, rotations, n_new, corr_coeff=1.0):
    """Placeholder for uniform reparametrization of coupled translations and rotations."""
    raise NotImplementedError(
        "uniform_string_repametrize_se3 is not implemented yet."
    )

def uniform_string_repametrize_rn_cubic (string, n_new, merge_tol=1e-6):
    """Resample a Euclidean string with cubic Hermite interpolation by arc length."""
    segments = torch.diff(string, dim=0)
    seglenghts = _segment_lengths(segments)
    total_lenght = torch.sum(seglenghts)
    threshold = 0 if merge_tol is None else merge_tol * total_lenght

    if string.shape[0] == 1 or total_lenght <= torch.finfo(string.dtype).eps:
        return string[0].unsqueeze(0).expand(n_new, *string.shape[1:]).clone()

    if not (merge_tol is None): 
        merged_points = [string[0]]
        for point in string[1:]:
            distance = torch.linalg.vector_norm((point - merged_points[-1]).reshape(-1), ord=2)
            if distance < threshold:
                merged_points[-1] = 0.5 * (merged_points[-1] + point)
            else:
                merged_points.append(point)

        string = torch.stack(merged_points, dim=0)

    segments = torch.diff(string, dim=0)
    seglenghts = _segment_lengths(segments)
    total_lenght = torch.sum(seglenghts)
    if string.shape[0] == 1 or total_lenght <= torch.finfo(string.dtype).eps:
        return string[0].unsqueeze(0).expand(n_new, *string.shape[1:]).clone()
    
    cumlenghts = torch.cat([torch.zeros(1, dtype=string.dtype, device=string.device), torch.cumsum(seglenghts, dim=0)], dim=0)

    new_cumlenghts = torch.linspace(0,1,n_new, dtype=string.dtype, device=string.device)*cumlenghts[-1]

    n_extradims = segments.ndim - 1
    if n_extradims == 0:
        new_shape = (n_new,)
    else:
        new_shape = (n_new, *string.shape[1:])

    if string.shape[0] == 2:
        return uniform_string_repametrize_rn_linear(string, n_new, merge_tol=None)

    tangents = torch.empty_like(string)
    tangent_shape = (-1, *[1]*n_extradims)
    tangents[0] = (string[1] - string[0]) / (cumlenghts[1] - cumlenghts[0])
    tangents[-1] = (string[-1] - string[-2]) / (cumlenghts[-1] - cumlenghts[-2])
    tangents[1:-1] = (string[2:] - string[:-2]) / (cumlenghts[2:] - cumlenghts[:-2]).view(*tangent_shape)

    ind = torch.empty_like(new_cumlenghts, dtype=torch.long, device=string.device)
    torch.searchsorted(cumlenghts, new_cumlenghts, out=ind)
    ind -= 1
    ind = torch.clamp(ind, 0, cumlenghts.shape[0] - 2)

    interval_lenghts = (cumlenghts[ind + 1] - cumlenghts[ind])
    relative_progression = (new_cumlenghts - cumlenghts[ind]) / interval_lenghts
    t = relative_progression.view(-1, *[1]*n_extradims)
    h = interval_lenghts.view(-1, *[1]*n_extradims)
    t2 = t * t
    t3 = t2 * t

    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + t
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2

    new_string = torch.empty(new_shape, dtype=string.dtype, device=string.device)
    new_string = (
        h00 * string[ind]
        + h10 * h * tangents[ind]
        + h01 * string[ind + 1]
        + h11 * h * tangents[ind + 1]
    )
    return new_string

uniform_string_repametrize_rn = uniform_string_repametrize_rn_linear
uniform_string_repametrize_so3 = uniform_string_repametrize_so3_linear
uniform_string_repametrize_se3 = uniform_string_repametrize_se3_linear
