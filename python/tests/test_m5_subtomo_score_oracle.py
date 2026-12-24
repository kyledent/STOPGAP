# SPDX-License-Identifier: GPL-3.0-or-later
"""M5 oracle parity: subtomogram alignment scoring vs MATLAB (flcf_subtomo_scoring_function).

Oracle: cd parity && ./oracle_console.sh rungs/subtomo_score.sgcmds dumps/subtomo_score
Inlined from bundled primitives. Skips when the dump is absent.
"""
import pathlib

import numpy as np
import pytest

from stopgap_py import backend
from stopgap_py.subtomo import align

MAT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "parity" / "dumps" / "subtomo_score" / "subtomo_score_oracle.mat"
)


@pytest.fixture(autouse=True)
def _stock_scores(monkeypatch):
    monkeypatch.setattr(align, "STOCK_NORMALISATION", True)


def _load():
    if not MAT.exists():
        pytest.skip(f"oracle dump not found: {MAT} (run parity/oracle_console.sh)")
    return pytest.importorskip("scipy.io").loadmat(str(MAT))


def _score(m):
    angles = m["angles"].astype(np.float64)
    ang_list = [angles[:, a] for a in range(angles.shape[1])]
    cs, cs2 = align.prepare_subtomo(m["subtomo"].astype(np.float32),
                                    m["pfilt"].astype(np.float32), m["bpf"].astype(np.float32))
    return align.score_candidates(cs, cs2, m["ref"].astype(np.float32),
                                  m["mask"].astype(np.float32), m["ccmask"].astype(np.float32),
                                  m["rfilt"].astype(np.float32), m["bpf"].astype(np.float32),
                                  ang_list, 24)


def test_candidate_scores_match():
    m = _load()
    scores = np.array([s for s, _ in _score(m)])
    np.testing.assert_allclose(scores, m["scores"].ravel(), atol=1e-5)


def test_candidate_shifts_match():
    m = _load()
    shifts = np.array([sh for _, sh in _score(m)]).T   # (3, n)
    np.testing.assert_allclose(shifts, m["shifts"], atol=1e-4)


def test_best_candidate_matches():
    m = _load()
    assert align.best_candidate(_score(m)) == int(np.argmax(m["scores"].ravel()))
