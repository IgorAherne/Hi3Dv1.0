"""Boundary-loop detection and ear-clipping hole filling for extracted meshes."""

# Modified for Spellcast3D: the loops clipped in batches of one length (``clip_loops``), the same arithmetic on
# every loop in the same order - the same faces, bit for bit - instead of one loop at a time: a pass-3 mesh has
# 30,000-50,000 loops of 3 to 10 vertices, and the time went to Python and numpy's per-call overhead.

from __future__ import annotations

from typing import List

import numpy as np
import torch

from sparc3d.structures.point import Mesh


def fill_mesh_holes(mesh: Mesh, length_thresh: int = 10000) -> Mesh:
    """Close every boundary loop of a triangle mesh by ear clipping.

    Boundary half-edges are found on the GPU, then each loop is triangulated on the
    CPU with numpy. Loops longer than ``length_thresh`` are left open, since ear
    clipping is quadratic in the loop length.

    Args:
        mesh: Mesh to repair. Vertices are reused unchanged; only faces are added.
        length_thresh: Maximum boundary-loop length to fill.

    Returns:
        New mesh with the fill triangles appended.
    """
    vertices = mesh.vertices
    faces = mesh.faces
    device = vertices.device

    # A directed half-edge is on the boundary when its undirected edge occurs once.
    v0, v1, v2 = faces.unbind(dim=1)
    directed = torch.cat(
        [
            torch.stack([v0, v1], dim=1),
            torch.stack([v1, v2], dim=1),
            torch.stack([v2, v0], dim=1),
        ],
        dim=0,
    )
    undirected = torch.stack(
        [
            torch.minimum(directed[:, 0], directed[:, 1]),
            torch.maximum(directed[:, 0], directed[:, 1]),
        ],
        dim=1,
    )
    _, inv_idx, counts = torch.unique(
        undirected, return_inverse=True, return_counts=True, dim=0
    )
    boundary_directed = directed[counts[inv_idx] == 1]

    loops = _boundary_loops(boundary_directed.cpu().numpy().astype(int))

    new_faces = clip_loops(vertices.detach().cpu().numpy(), [loop for loop in loops if 3 <= len(loop) <= length_thresh])
    if new_faces is not None:
        faces = torch.cat([faces, torch.from_numpy(new_faces).long().to(device)], dim=0)

    return Mesh(vertices=vertices, faces=faces)


def _boundary_loops(boundary: np.ndarray) -> List[List[int]]:
    """Chain boundary half-edges ``[B, 2]`` into closed vertex loops.

    Half-edges are consumed at most once, so loops that share a vertex are still
    separated instead of merging into one traversal.
    """
    outgoing: dict[int, List[int]] = {}
    for idx, (start, _) in enumerate(boundary):
        outgoing.setdefault(start, []).append(idx)
    visited = [False] * len(boundary)

    loops: List[List[int]] = []
    for i in range(len(boundary)):
        if visited[i]:
            continue
        visited[i] = True
        start_v = boundary[i][0]
        loop = [start_v, boundary[i][1]]

        while loop[-1] != start_v:
            for next_idx in outgoing.get(loop[-1], []):
                if not visited[next_idx]:
                    visited[next_idx] = True
                    loop.append(boundary[next_idx][1])
                    break
            else:
                break  # dead end: not a closed loop

        if loop[0] == loop[-1] and len(loop) > 3:
            loop.pop()  # drop the duplicated start vertex
            loops.append(loop)
    return loops


def clip_loops(points: np.ndarray, loops: List[List[int]]) -> np.ndarray | None:
    """:func:`_ear_clip` of every loop, the loops of one length clipped together, the faces in the order of the
    loops (each loop's in its clipping order); None without loops. ``points``: the vertices ``[V, 3]`` (float32,
    as the mesh holds them)."""
    if not loops:
        return None
    by_length: dict[int, List[int]] = {}
    for position, loop in enumerate(loops):
        by_length.setdefault(len(loop), []).append(position)
    parts: List[np.ndarray | None] = [None] * len(loops)
    for length, positions in by_length.items():
        index = np.array([loops[position] for position in positions], dtype=int)
        faces = _ear_clip_batch(points[index], index)
        for row, position in enumerate(positions):
            parts[position] = faces[row]
    return np.vstack(parts)


def _ear_clip_batch(boundline: np.ndarray, boundline_idx: np.ndarray) -> np.ndarray:
    """:func:`_ear_clip` on ``M`` loops of one length ``L`` at once: ``boundline`` ``[M, L, 3]`` their points,
    ``boundline_idx`` ``[M, L]`` their vertex indices -> ``[M, L - 2, 3]`` faces, each loop's as the one-loop
    function makes them (the same operations on the same values, so the same bits)."""
    count, length = boundline_idx.shape
    faces = np.empty((count, length - 2, 3), dtype=int)
    rows = np.arange(count)
    for step in range(length - 3):
        n = length - step
        next_pts = np.roll(boundline, -1, axis=1)
        T = next_pts - boundline
        T = T / (np.linalg.norm(T, axis=2, keepdims=True) + 1e-6)
        T_prev = np.roll(T, 1, axis=1)
        N = np.cross(-T_prev, T)
        center = boundline.mean(axis=1, keepdims=True)
        P = next_pts - center
        Q = boundline - center
        sin_sign = np.sign((np.cross(P, Q) * N).sum(axis=2, keepdims=True))
        sin_val = np.linalg.norm(N, axis=2, keepdims=True) * sin_sign
        cos_val = -(T_prev * T).sum(axis=2, keepdims=True)
        A = np.arctan2(sin_val, cos_val).reshape(count, n)
        collapsed = A == 0.0
        score = np.where(collapsed, np.inf, 1.0 / np.where(collapsed, 1.0, A))
        ear = np.argmax(score, axis=1)
        i0 = (ear + 1) % n
        i2 = (ear - 1) % n
        faces[:, step, 0] = boundline_idx[rows, i0]
        faces[:, step, 1] = boundline_idx[rows, ear]
        faces[:, step, 2] = boundline_idx[rows, i2]
        keep = np.arange(n)[None, :] != ear[:, None]
        boundline = boundline[keep].reshape(count, n - 1, 3)
        boundline_idx = boundline_idx[keep].reshape(count, n - 1)
    faces[:, length - 3] = boundline_idx[:, [2, 1, 0]]
    return faces


def _ear_clip(vertices: torch.Tensor, boundary: List[int]) -> np.ndarray:
    """Triangulate one boundary loop, repeatedly clipping its sharpest corner."""
    boundline = vertices[torch.tensor(boundary, device=vertices.device)].cpu().numpy()
    boundline_idx = np.array(boundary, dtype=int)

    faces_hole = []
    while True:
        if len(boundline_idx) == 3:
            faces_hole.append(boundline_idx[[2, 1, 0]])
            break

        next_pts = np.roll(boundline, -1, axis=0)
        T = next_pts - boundline
        T = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-6)
        T_prev = np.roll(T, 1, axis=0)
        N = np.cross(-T_prev, T)

        # Signed interior angle at each corner, relative to the loop centroid.
        center = boundline.mean(axis=0, keepdims=True)
        P = next_pts - center
        Q = boundline - center
        sin_sign = np.sign((np.cross(P, Q) * N).sum(axis=1, keepdims=True))
        sin_val = np.linalg.norm(N, axis=1, keepdims=True) * sin_sign
        cos_val = -(T_prev * T).sum(axis=1, keepdims=True)
        A = np.arctan2(sin_val, cos_val).reshape(-1)

        # Clip the sharpest corner: 1/A ranks the smallest positive angle first and
        # every reflex corner last. Scoring exp(1/A) instead ranks corners the same
        # way, but a folded corner has exactly antiparallel edges, hence A of exactly
        # 0, and dividing by it is fatal rather than merely a warning wherever
        # floating-point traps are unmasked. Such a corner is clipped first, which is
        # where the ranking wants it. Ties among comparably sharp corners can break
        # differently than under exp, which rounds large scores together.
        collapsed = A == 0.0
        score = np.where(collapsed, np.inf, 1.0 / np.where(collapsed, 1.0, A))
        ear = int(np.argmax(score))

        i0 = (ear + 1) % len(boundline_idx)
        i2 = (ear - 1) % len(boundline_idx)
        faces_hole.append(boundline_idx[[i0, ear, i2]])

        boundline = np.delete(boundline, ear, axis=0)
        boundline_idx = np.delete(boundline_idx, ear)

    return np.vstack(faces_hole)
