# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Peak extraction: template-matching score/orientation maps -> motive list.

Port of the peak-finding in sg_tm_generate_motl.m: threshold the score map, sort the
survivors by score (descending), and greedily suppress all voxels within ``d_cut`` of each
accepted peak (distance non-max suppression). Each surviving peak becomes a particle whose
position is the voxel coordinate and whose orientation is decoded from the orientation map
via the angle list. Optional cluster-size filtering, particle cap, and odd/even half-set
split (as in the MATLAB source).
"""
from __future__ import annotations

import numpy as np

from .. import backend
from ..io.motl import empty_motl


def extract_particles(smap, omap, anglist, threshold, d_cut,
                      cluster_size=(0, 0), n_particles=0, split_halfsets=True):
    """Extract particles from ``smap``/``omap`` → motl dict.

    ``anglist`` is ``(3, n_ang)`` ``[phi; psi; the]`` (as loaded from the CSV). Positions
    are 1-based voxel coordinates (MATLAB ``ind2sub`` convention). Greedy distance NMS.
    """
    from scipy.spatial import cKDTree

    smap = backend.to_numpy(smap).astype(np.float64)
    omap = backend.to_numpy(omap).astype(np.int64)
    anglist = np.asarray(anglist, dtype=np.float64)

    flat = smap.ravel(order="F")                       # column-major (MATLAB find order)
    t_idx = np.flatnonzero(flat >= threshold)
    if t_idx.size == 0:
        return empty_motl(0)
    order = np.argsort(-flat[t_idx], kind="stable")    # score descending
    s_ind = t_idx[order]
    scores = flat[s_ind]
    # 1-based (x, y, z) coordinates, column-major unravel
    xyz0 = np.array(np.unravel_index(s_ind, smap.shape, order="F"))  # (3, n) 0-based
    pos = xyz0 + 1                                      # 1-based

    tree = cKDTree(pos.T)
    kept = np.ones(len(scores), dtype=bool)
    hits = []
    cmin, cmax = cluster_size
    for i in range(len(scores)):
        if not kept[i]:
            continue
        nbrs = tree.query_ball_point(pos[:, i], d_cut)
        c_size = len(nbrs)
        ok = True
        if c_size < cmin:
            ok = False
        if cmax > 0 and c_size > cmax:
            ok = False
        kept[np.asarray(nbrs, dtype=np.int64)] = False   # suppress the whole cluster
        if ok:
            hits.append(i)
        if n_particles > 0 and len(hits) >= n_particles:
            break

    n = len(hits)
    motl = empty_motl(n)
    for j, i in enumerate(hits):
        motl["motl_idx"][j] = j + 1
        motl["subtomo_num"][j] = j + 1
        motl["orig_x"][j], motl["orig_y"][j], motl["orig_z"][j] = pos[:, i]
        motl["score"][j] = scores[i]
        o = int(omap[tuple(xyz0[:, i])])                 # 1-based orientation index
        if 1 <= o <= anglist.shape[1]:
            motl["phi"][j], motl["psi"][j], motl["the"][j] = anglist[:, o - 1]
        motl["halfset"][j] = ("A" if j % 2 == 0 else "B") if split_halfsets else "A"
    return motl
