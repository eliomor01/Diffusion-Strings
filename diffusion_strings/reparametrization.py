import torch
from torch.nn.functional import normalize
from .so3 import rotmat_to_rotvec, rotmat_to_theta, rotmat_to_generator, generator_to_rotmat, rotvec_to_rotmat

def _segment_lengths(segments):
    """Return Euclidean lengths after flattening all non-string dimensions."""
    if segments.shape[0] == 0:
        return torch.empty(0, dtype=segments.dtype, device=segments.device)
    return torch.linalg.vector_norm(segments.reshape(segments.shape[0], -1), ord=2, dim=1)

def _merge_close_points(string, seglenghts, merge_tol):
    """Merge contiguous groups whose cumulative neighboring-segment length is below threshold."""
    total_lenght = torch.sum(seglenghts)
    if merge_tol is None or string.shape[0] <= 1:
        return string

    threshold = merge_tol * total_lenght
    if threshold <= 0:
        return string
    
    assert string.shape[0] == seglenghts.shape[0] + 1

    n_points = string.shape[0]
    merged_points = []
    i = 0
    while i < n_points:
        if i == n_points - 1:
            merged_points.append(string[i])
            break

        cum_distance = torch.zeros((), dtype=seglenghts.dtype, device=seglenghts.device)
        j = i
        while j < n_points - 1 and (cum_distance + seglenghts[j]) <= threshold:
            cum_distance = cum_distance + seglenghts[j]
            j += 1

        if j > i:
            # Collapse points i..j (inclusive) into their average.
            merged_points.append(torch.mean(string[i : j + 1], dim=0))
            i = j + 1
        else:
            merged_points.append(string[i])
            i += 1

    return torch.stack(merged_points, dim=0)

def uniform_string_repametrize_rn_linear (string, n_new, merge_tol=1e-6):
    """Resample a Euclidean string to uniformly spaced arc-length points."""
    segments = torch.diff(string, dim=0)
    seglenghts = _segment_lengths(segments)
    total_lenght = torch.sum(seglenghts)

    if string.shape[0] == 1 or total_lenght <= torch.finfo(string.dtype).eps:
        return string[0].unsqueeze(0).expand(n_new, *string.shape[1:]).clone()

    string = _merge_close_points(string, seglenghts, merge_tol)
    seglenghts = _segment_lengths(torch.diff(string, dim=0))
    total_lenght = torch.sum(seglenghts)
    if string.shape[0] == 1 or total_lenght <= torch.finfo(string.dtype).eps:
        return string[0].unsqueeze(0).expand(n_new, *string.shape[1:]).clone()
    segments = torch.diff(string, dim=0)
    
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

    if string.shape[0] == 1 or total_lenght <= torch.finfo(string.dtype).eps:
        return string[0].unsqueeze(0).expand(n_new, *string.shape[1:]).clone()

    string = _merge_close_points(string, seglenghts, merge_tol)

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

def uniform_string_repametrize_se3_linear (translations, rotations, n_new, corr_coeff=1.0, merge_tol=1e-6):
    """Placeholder for uniform reparametrization of coupled translations and rotations."""
    assert translations.shape[-1] == 3
    assert rotations.shape[-2:] == (3,3)
    assert translations.shape[:-1] == rotations.shape[:-2]
    trans_segments = torch.diff(translations, dim=0)
    trans_seglenghts = _segment_lengths(trans_segments)
    rot_segments = torch.matmul(rotations[:-1].transpose(-1,-2), rotations[1:])
    rot_seglenghts = _segment_lengths(rotmat_to_theta(rot_segments).unsqueeze(-1))
    seglenghts = trans_seglenghts + corr_coeff * rot_seglenghts
    total_lenght = torch.sum(seglenghts)

    if translations.shape[0] == 1 or total_lenght <= torch.finfo(translations.dtype).eps:
        return (
            translations[0].unsqueeze(0).expand(n_new, *translations.shape[1:]).clone(),
            rotations[0].unsqueeze(0).expand(n_new, *rotations.shape[1:]).clone(),
        )

    translations = _merge_close_points(translations, seglenghts, merge_tol)
    rotation_vectors = rotmat_to_rotvec(rotations)
    rotation_vectors = _merge_close_points(rotation_vectors, seglenghts, merge_tol)
    rotations = rotvec_to_rotmat(rotation_vectors)

    trans_segments = torch.diff(translations, dim=0)
    trans_seglenghts = _segment_lengths(trans_segments)
    rot_segments = torch.matmul(rotations[:-1].transpose(-1,-2), rotations[1:])
    rot_generators, rot_thetas = rotmat_to_generator(rot_segments)
    rot_seglenghts = _segment_lengths(rot_thetas.unsqueeze(-1))
    seglenghts = trans_seglenghts + corr_coeff * rot_seglenghts
    total_lenght = torch.sum(seglenghts)
    
    
    if translations.shape[0] == 1 or total_lenght <= torch.finfo(translations.dtype).eps:
        return translations[0].unsqueeze(0).expand(n_new, *translations.shape[1:]).clone(), rotations[0].unsqueeze(0).expand(n_new, *rotations.shape[1:]).clone()

    cumlenghts = torch.cat([torch.zeros(1, dtype=translations.dtype, device=translations.device), torch.cumsum(seglenghts, dim=0)], dim=0)

    new_cumlenghts = torch.linspace(0,1,n_new, dtype=translations.dtype, device=translations.device)*cumlenghts[-1]

    ind = torch.empty_like(new_cumlenghts, dtype=torch.long, device=translations.device)
    torch.searchsorted(cumlenghts, new_cumlenghts, out=ind)
    ind -= 1
    ind = torch.clamp(ind, 0, cumlenghts.shape[0] - 2)

    relative_progression = (new_cumlenghts - cumlenghts[ind])/seglenghts[ind]
    theta_delta = relative_progression * rot_seglenghts[ind]
    theta_delta = theta_delta.view(-1, *[1] * (rot_generators[ind].ndim - 3))
    delta = generator_to_rotmat(theta_delta, rot_generators[ind])
    
    new_translations = translations[ind] + relative_progression.view(-1, *[1]*(translations.ndim-1)) * trans_segments[ind]
    new_rotations = torch.matmul(rotations[ind], delta)
    return new_translations, new_rotations

def uniform_string_repametrize_rn_cubic (string, n_new, merge_tol=1e-6):
    """Resample a Euclidean string with cubic Hermite interpolation by arc length."""
    segments = torch.diff(string, dim=0)
    seglenghts = _segment_lengths(segments)
    total_lenght = torch.sum(seglenghts)

    if string.shape[0] == 1 or total_lenght <= torch.finfo(string.dtype).eps:
        return string[0].unsqueeze(0).expand(n_new, *string.shape[1:]).clone()

    string = _merge_close_points(string, seglenghts, merge_tol)
    seglenghts = _segment_lengths(torch.diff(string, dim=0))
    total_lenght = torch.sum(seglenghts)
    if string.shape[0] == 1 or total_lenght <= torch.finfo(string.dtype).eps:
        return string[0].unsqueeze(0).expand(n_new, *string.shape[1:]).clone()
    segments = torch.diff(string, dim=0)
    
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
