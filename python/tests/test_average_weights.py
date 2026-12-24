# SPDX-License-Identifier: GPL-3.0-or-later
# Part of STOPGAP-python, a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt).
"""Known answers for the edge taper and the CTF^2 averaging weight.

A window that reached into the box, and a weight without CTF^2, both leave the two half maps in
agreement with each other, so a half-map FSC cannot catch either: compare with the true map."""
import numpy as np

from stopgap_py import backend
from stopgap_py.constants import MOTL_FIELDS
from stopgap_py.filters.ctf import ctf_1d, generate_ctf2_weight
from stopgap_py.filters.edge import cube_mask
from stopgap_py.io.relion import read_tilt_ctf
from stopgap_py.pipeline.subtomo_run import _default_filters
from stopgap_py.subtomo.driver import average_iteration

N, APIX, TILTS = 48, 6.0, np.arange(-60.0, 61.0, 6.0)
tn = backend.to_numpy


def test_cube_mask_follows_sg_cube_mask():
    m = tn(cube_mask(128, 3))
    line = m[:, 64, 64]                          # 1-based centre 65, radius 65 - floor(5.4) = 60
    assert np.all(line[4:125] == 1.0)            # distances 0..60
    np.testing.assert_allclose(line[125:128], np.exp(-(np.arange(1, 4) / 3.0) ** 2), rtol=1e-6)
    np.testing.assert_allclose(line[0], np.exp(-(4 / 3.0) ** 2), rtol=1e-6)
    np.testing.assert_allclose(m[1, 2, 64], line[1] * line[2], rtol=1e-6)


def test_default_pipeline_taper_leaves_the_particle_alone():
    m = tn(_default_filters(64)["cube_mask"])
    ax = np.arange(64) - 32
    r = np.sqrt(ax[:, None, None] ** 2 + ax[None, :, None] ** 2 + ax[None, None, :] ** 2)
    assert m[r <= 26].min() == 1.0


def _truth():
    rng = np.random.default_rng(1)
    ax = np.arange(N) - N // 2
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    v = np.zeros((N,) * 3)
    for c, w in zip(rng.uniform(-13, 13, (14, 3)), rng.uniform(2.0, 6.0, 14)):
        v += np.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / (2 * w * w))
    r = np.sqrt(x * x + y * y + z * z)
    return v - v.mean(), 0.5 * (1 + np.cos(np.pi * np.clip((r - 17) / 5, 0, 1)))


def _shell_fsc(a, b):
    f = np.fft.fftfreq(N) * N
    s = np.rint(np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + f[None, None, :] ** 2)).astype(int)
    A, B = np.fft.fftn(a), np.fft.fftn(b)
    n = lambda q: np.bincount(s.ravel(), q.ravel())[:N // 2]
    return n((A * B.conj()).real) / np.sqrt(n(abs(A) ** 2) * n(abs(B) ** 2)), np.sqrt(n(abs(A) ** 2) / n(abs(B) ** 2))


def test_ctf2_weight_restores_the_low_frequencies():
    truth, mask = _truth()
    dose = np.abs(TILTS)
    w = {t: generate_ctf2_weight(N, TILTS, np.full(TILTS.size, df), dose, APIX, 0.1, 2.7, 300.0)
         for t, df in ((1, 2.0), (2, 3.5))}
    # one slice at zero tilt and no dose is CTF^2 itself
    one = tn(generate_ctf2_weight(N, [0.0], [3.0], [0.0], APIX, 0.1, 2.7, 300.0))
    q = np.arange(N // 2) / (N * APIX)
    np.testing.assert_allclose(one[N // 2:, N // 2, N // 2], tn(ctf_1d(3.0, 0.0, 0.1, 2.7, 300.0, q)) ** 2, atol=1e-5)

    F = np.fft.fftn(truth)
    subs = {i + 1: backend.asarray(np.fft.ifftn(F * np.fft.ifftshift(tn(w[t]))).real.astype(np.float32))
            for i, t in enumerate((1, 1, 2, 2))}
    motl = {f: np.zeros(4, dtype=object if f == "halfset" else float) for f in MOTL_FIELDS}
    motl["motl_idx"] = motl["subtomo_num"] = np.arange(1.0, 5.0)
    motl["tomo_num"] = np.array([1.0, 1.0, 2.0, 2.0])
    motl["halfset"] = np.array(["A", "B", "A", "B"], dtype=object)
    ones = backend.asarray(np.ones((N,) * 3, np.float32))
    wedge = backend.asarray((tn(w[1]) > 0).astype(np.float32))
    # unrotated particles never fill the missing wedge, so the best possible answer lacks it too
    best = np.fft.ifftn(F * np.fft.ifftshift(tn(wedge))).real

    def low(rfilt, cube):
        r = tn(average_iteration(motl, subs, backend.asarray(mask.astype(np.float32)), ones, rfilt, ones, cube,
                                 ones, fthresh=1e5)["ref_A"])
        return _shell_fsc(r * mask, best * mask)

    f, amp = low(w, cube_mask(N, 3))
    f0, amp0 = low(wedge, cube_mask(N, 3))
    assert f[1:8].min() > 0.99 and f[1:8].min() > f0[1:8].min()
    assert np.ptp(np.log(amp[1:8])) < 0.5 < np.ptp(np.log(amp0[1:8]))


def test_read_tilt_ctf(tmp_path):
    p = tmp_path / "tomograms.star"
    p.write_text("""
data_global

loop_
_rlnTomoName #1
_rlnVoltage #2
_rlnSphericalAberration #3
_rlnAmplitudeContrast #4
t0 200.0 2.0 0.07
t1 300.0 2.7 0.1

data_t1

loop_
_rlnTomoProjX #1
_rlnTomoNominalStageTiltAngle #2
_rlnDefocusU #3
_rlnDefocusV #4
_rlnMicrographPreExposure #5
[1,0,0,0] -3.0 31000 29000 6.0
[1,0,0,0] 0.0 20000 22000 0.0
""")
    k = read_tilt_ctf(str(p), "t1")
    assert (k["voltage"], k["cs"], k["amp"]) == (300.0, 2.7, 0.1)
    assert k["tilt"].tolist() == [-3.0, 0.0] and k["exposure"].tolist() == [6.0, 0.0]
    np.testing.assert_allclose(k["defocus_um"], [3.0, 2.1])
