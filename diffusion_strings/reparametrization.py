import torch

from .rotate_align import align_translations_and_rotations_to_index
from .so3 import (
    generator_to_rotmat,
    rotmat_to_generator,
    rotmat_to_rotvec,
    rotmat_to_theta,
    rotvec_to_rotmat,
)


def _segment_lengths(segments):
    """Return Euclidean lengths after flattening all non-string dimensions."""
    if segments.shape[0] == 0:
        return torch.empty(0, dtype=segments.dtype, device=segments.device)
    return torch.linalg.vector_norm(
        segments.reshape(segments.shape[0], -1), ord=2, dim=1
    )


def _merge_close_points(string, segment_lengths, merge_tol):
    """Merge contiguous groups whose cumulative neighboring-segment length is below threshold."""
    total_length = torch.sum(segment_lengths)
    if merge_tol is None or string.shape[0] <= 1:
        return string

    threshold = merge_tol * total_length
    if threshold <= 0:
        return string

    assert string.shape[0] == segment_lengths.shape[0] + 1

    n_points = string.shape[0]
    merged_points = []
    i = 0
    while i < n_points:
        if i == n_points - 1:
            merged_points.append(string[i])
            break

        cum_distance = torch.zeros(
            (), dtype=segment_lengths.dtype, device=segment_lengths.device
        )
        j = i
        while j < n_points - 1 and (cum_distance + segment_lengths[j]) <= threshold:
            cum_distance = cum_distance + segment_lengths[j]
            j += 1

        if j > i:
            # Collapse points i..j (inclusive) into their average.
            merged_points.append(torch.mean(string[i : j + 1], dim=0))
            i = j + 1
        else:
            merged_points.append(string[i])
            i += 1

    return torch.stack(merged_points, dim=0)


def _constant_string(string, n_new):
    """Expand a degenerate string to the requested number of points."""
    return string[0].unsqueeze(0).expand(n_new, *string.shape[1:]).clone()


def _arc_length_positions(lengths, n_new):
    """Return old and new cumulative arc-length coordinates."""
    cumulative = torch.cat(
        [
            torch.zeros(1, dtype=lengths.dtype, device=lengths.device),
            torch.cumsum(lengths, dim=0),
        ],
        dim=0,
    )
    new_cumulative = (
        torch.linspace(0, 1, n_new, dtype=lengths.dtype, device=lengths.device)
        * cumulative[-1]
    )
    return cumulative, new_cumulative


def _segment_indices(cumulative, new_cumulative):
    """Find interpolation segment indices for new arc-length coordinates."""
    indices = torch.empty_like(new_cumulative, dtype=torch.long)
    torch.searchsorted(cumulative, new_cumulative, out=indices)
    indices = indices - 1
    return torch.clamp(indices, 0, cumulative.shape[0] - 2)


def uniform_string_repametrize_rn_linear(string, n_new, merge_tol=1e-6):
    """Resample a Euclidean string to uniformly spaced arc-length points."""
    segments = torch.diff(string, dim=0)
    segment_lengths = _segment_lengths(segments)
    total_length = torch.sum(segment_lengths)

    if string.shape[0] == 1 or total_length <= torch.finfo(string.dtype).eps:
        return _constant_string(string, n_new)

    string = _merge_close_points(string, segment_lengths, merge_tol)
    segments = torch.diff(string, dim=0)
    segment_lengths = _segment_lengths(segments)
    total_length = torch.sum(segment_lengths)
    if string.shape[0] == 1 or total_length <= torch.finfo(string.dtype).eps:
        return _constant_string(string, n_new)

    n_extradims = segments.ndim - 1
    cumulative, new_cumulative = _arc_length_positions(segment_lengths, n_new)
    indices = _segment_indices(cumulative, new_cumulative)
    relative_progression = (new_cumulative - cumulative[indices]) / segment_lengths[
        indices
    ]
    return string[indices] + segments[indices] * relative_progression.view(
        -1, *[1] * n_extradims
    )


def uniform_string_repametrize_so3_linear(string, n_new, merge_tol=1e-6):
    """Resample an SO(3) string to approximately uniform rotational spacing."""
    assert string.shape[-2:] == (3, 3)
    segments = torch.matmul(string[:-1].transpose(-1, -2), string[1:])
    segment_lengths = rotmat_to_theta(segments)
    total_length = torch.sum(segment_lengths)

    if string.shape[0] == 1 or total_length <= torch.finfo(string.dtype).eps:
        return _constant_string(string, n_new)

    # Merge in rotation-vector space: averaging rotation matrices elementwise
    # leaves SO(3) and yields non-orthogonal matrices with det != 1.
    rotation_vectors = _merge_close_points(
        rotmat_to_rotvec(string), segment_lengths, merge_tol
    )
    string = rotvec_to_rotmat(rotation_vectors)

    relative_segments = torch.matmul(string[:-1].transpose(-1, -2), string[1:])
    generators, segment_lengths = rotmat_to_generator(relative_segments)
    total_length = torch.sum(segment_lengths)
    if string.shape[0] == 1 or total_length <= torch.finfo(string.dtype).eps:
        return _constant_string(string, n_new)

    cumulative, new_cumulative = _arc_length_positions(segment_lengths, n_new)
    indices = _segment_indices(cumulative, new_cumulative)
    relative_progression = (new_cumulative - cumulative[indices]) / segment_lengths[
        indices
    ]
    delta = generator_to_rotmat(
        relative_progression * segment_lengths[indices], generators[indices]
    )
    return torch.matmul(string[indices], delta)


def _se3_segments(translations, rotations, corr_coeff):
    """Return SE(3) segment displacements, rotation generators, angles, and arc lengths."""
    trans_segments = torch.diff(translations, dim=0)
    trans_lengths = _segment_lengths(trans_segments)
    rot_segments = torch.matmul(rotations[:-1].transpose(-1, -2), rotations[1:])
    rot_generators, rot_thetas = rotmat_to_generator(rot_segments)
    # Aggregate the per-residue angles into a single rotational cost per segment.
    rot_lengths = _segment_lengths(rot_thetas.unsqueeze(-1))
    segment_lengths = trans_lengths + corr_coeff * rot_lengths
    return trans_segments, rot_generators, rot_thetas, segment_lengths


def _is_degenerate(string, segment_lengths):
    """Report whether a string is too short or too flat to carry an arc length."""
    return (
        string.shape[0] == 1
        or torch.sum(segment_lengths) <= torch.finfo(string.dtype).eps
    )


def _merge_se3(translations, rotations, segment_lengths, merge_tol):
    """Merge close SE(3) images, grouping both parts by the same segment lengths."""
    merged_translations = _merge_close_points(translations, segment_lengths, merge_tol)
    merged_rotations = rotvec_to_rotmat(
        _merge_close_points(rotmat_to_rotvec(rotations), segment_lengths, merge_tol)
    )
    return merged_translations, merged_rotations


def _se3_parametrization(segment_lengths, n_new):
    """Return segment indices and fractional offsets for uniform arc-length resampling."""
    cumulative, new_cumulative = _arc_length_positions(segment_lengths, n_new)
    indices = _segment_indices(cumulative, new_cumulative)
    relative_progression = (new_cumulative - cumulative[indices]) / segment_lengths[
        indices
    ]
    return indices, relative_progression


def _interpolate_se3_at(
    translations,
    rotations,
    segments,
    indices,
    relative_progression,
):
    """Interpolate an SE(3) string at given segment indices and fractional offsets."""
    trans_segments, rot_generators, rot_thetas, _ = segments
    new_translations = (
        translations[indices]
        + relative_progression.view(-1, *[1] * (translations.ndim - 1))
        * trans_segments[indices]
    )
    # Each residue advances along its own rotation angle, not the aggregate cost.
    theta_delta = (
        relative_progression.view(-1, *[1] * (rot_thetas.ndim - 1)) * rot_thetas[indices]
    )
    delta = generator_to_rotmat(theta_delta, rot_generators[indices])
    new_rotations = torch.matmul(rotations[indices], delta)
    return new_translations, new_rotations


def uniform_string_repametrize_se3_linear(
    translations, rotations, n_new, corr_coeff=1.0, merge_tol=1e-6
):
    """Resample coupled translations and rotations to uniform coupled arc length."""
    assert translations.shape[-1] == 3
    assert rotations.shape[-2:] == (3, 3)
    assert translations.shape[:-1] == rotations.shape[:-2]
    first_translation = translations[0].clone()
    last_translation = translations[-1].clone()
    first_rotation = rotations[0].clone()
    last_rotation = rotations[-1].clone()

    *_, segment_lengths = _se3_segments(translations, rotations, corr_coeff)
    if _is_degenerate(translations, segment_lengths):
        return (
            _constant_string(translations, n_new),
            _constant_string(rotations, n_new),
        )

    translations, rotations = _merge_se3(
        translations, rotations, segment_lengths, merge_tol
    )

    segments = _se3_segments(translations, rotations, corr_coeff)
    segment_lengths = segments[-1]
    if _is_degenerate(translations, segment_lengths):
        return _constant_string(translations, n_new), _constant_string(rotations, n_new)

    indices, relative_progression = _se3_parametrization(segment_lengths, n_new)
    new_translations, new_rotations = _interpolate_se3_at(
        translations, rotations, segments, indices, relative_progression
    )
    new_translations[0] = first_translation
    new_translations[-1] = last_translation
    new_rotations[0] = first_rotation
    new_rotations[-1] = last_rotation
    return new_translations, new_rotations


def reparametrize_kabsh_se3(
    translations,
    rotations,
    n_new,
    index=0,
    corr_coeff=1.0,
    merge_tol=1e-6,
):
    """Reparametrize protein shape and carry the global Kabsch pose along with it.

    The Kabsch transform uses the row-vector convention
    ``aligned = translations @ global_rotation + global_translation``.
    Arc length is measured on the aligned string alone, so a tumbling protein
    cannot let its global motion dominate the spacing. The global pose is then
    resampled at the *same* path parameters as the shape, which keeps every
    output image a single self-consistent point of the input path; resampling
    the two on independent parametrizations would pair the shape of one input
    image with the pose of another. A string whose internal shape never moves
    has no shape metric to resample by and falls back to the pose metric.
    Inverting the reparametrized pose restores each image to its global frame.
    """
    aligned_t, aligned_r, global_r, global_t = (
        align_translations_and_rotations_to_index(
            translations,
            rotations,
            index=index,
            return_transform=True,
        )
    )
    global_t = global_t.squeeze(-2)

    first_aligned_t, last_aligned_t = aligned_t[0].clone(), aligned_t[-1].clone()
    first_aligned_r, last_aligned_r = aligned_r[0].clone(), aligned_r[-1].clone()
    first_global_t, last_global_t = global_t[0].clone(), global_t[-1].clone()
    first_global_r, last_global_r = global_r[0].clone(), global_r[-1].clone()

    *_, metric_lengths = _se3_segments(aligned_t, aligned_r, corr_coeff)
    pose_driven = _is_degenerate(aligned_t, metric_lengths)
    if pose_driven:
        *_, metric_lengths = _se3_segments(global_t, global_r, corr_coeff)
    if _is_degenerate(global_t, metric_lengths):
        return _constant_string(translations, n_new), _constant_string(rotations, n_new)

    aligned_t, aligned_r = _merge_se3(aligned_t, aligned_r, metric_lengths, merge_tol)
    global_t, global_r = _merge_se3(global_t, global_r, metric_lengths, merge_tol)

    aligned_segments = _se3_segments(aligned_t, aligned_r, corr_coeff)
    global_segments = _se3_segments(global_t, global_r, corr_coeff)
    metric_lengths = (global_segments if pose_driven else aligned_segments)[-1]
    if _is_degenerate(global_t, metric_lengths):
        return _constant_string(translations, n_new), _constant_string(rotations, n_new)

    indices, relative_progression = _se3_parametrization(metric_lengths, n_new)
    reparam_aligned_t, reparam_aligned_r = _interpolate_se3_at(
        aligned_t, aligned_r, aligned_segments, indices, relative_progression
    )
    reparam_global_t, reparam_global_r = _interpolate_se3_at(
        global_t, global_r, global_segments, indices, relative_progression
    )

    # Endpoints are boundary conditions of the string and must not drift.
    reparam_aligned_t[0], reparam_aligned_t[-1] = first_aligned_t, last_aligned_t
    reparam_aligned_r[0], reparam_aligned_r[-1] = first_aligned_r, last_aligned_r
    reparam_global_t[0], reparam_global_t[-1] = first_global_t, last_global_t
    reparam_global_r[0], reparam_global_r[-1] = first_global_r, last_global_r

    global_r_inv = reparam_global_r.transpose(-1, -2)
    restored_t = torch.matmul(
        reparam_aligned_t - reparam_global_t.unsqueeze(-2),
        global_r_inv,
    )
    restored_r = torch.matmul(
        reparam_global_r.unsqueeze(-3),
        torch.matmul(reparam_aligned_r, global_r_inv.unsqueeze(-3)),
    )
    return restored_t, restored_r


def uniform_string_repametrize_rn_cubic(string, n_new, merge_tol=1e-6):
    """Resample a Euclidean string with cubic Hermite interpolation by arc length."""
    segments = torch.diff(string, dim=0)
    segment_lengths = _segment_lengths(segments)
    total_length = torch.sum(segment_lengths)

    if string.shape[0] == 1 or total_length <= torch.finfo(string.dtype).eps:
        return _constant_string(string, n_new)

    string = _merge_close_points(string, segment_lengths, merge_tol)
    segments = torch.diff(string, dim=0)
    segment_lengths = _segment_lengths(segments)
    total_length = torch.sum(segment_lengths)
    if string.shape[0] == 1 or total_length <= torch.finfo(string.dtype).eps:
        return _constant_string(string, n_new)

    n_extradims = segments.ndim - 1

    if string.shape[0] == 2:
        return uniform_string_repametrize_rn_linear(string, n_new, merge_tol=None)

    tangents = torch.empty_like(string)
    tangent_shape = (-1, *[1] * n_extradims)
    cumulative, new_cumulative = _arc_length_positions(segment_lengths, n_new)
    tangents[0] = (string[1] - string[0]) / (cumulative[1] - cumulative[0])
    tangents[-1] = (string[-1] - string[-2]) / (cumulative[-1] - cumulative[-2])
    tangents[1:-1] = (string[2:] - string[:-2]) / (
        cumulative[2:] - cumulative[:-2]
    ).view(*tangent_shape)

    indices = _segment_indices(cumulative, new_cumulative)

    interval_lengths = cumulative[indices + 1] - cumulative[indices]
    relative_progression = (new_cumulative - cumulative[indices]) / interval_lengths
    t = relative_progression.view(-1, *[1] * n_extradims)
    h = interval_lengths.view(-1, *[1] * n_extradims)
    t2 = t * t
    t3 = t2 * t

    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + t
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2

    return (
        h00 * string[indices]
        + h10 * h * tangents[indices]
        + h01 * string[indices + 1]
        + h11 * h * tangents[indices + 1]
    )


uniform_string_repametrize_rn = uniform_string_repametrize_rn_linear
uniform_string_repametrize_so3 = uniform_string_repametrize_so3_linear
uniform_string_repametrize_se3 = uniform_string_repametrize_se3_linear
