# SPDX-License-Identifier: GPL-3.0-or-later
"""M7b: STAR param I/O + resumable job ledger."""
from stopgap_py.io.params import JobLedger, read_params, write_params

STAGES = ["completed_ali", "completed_p_avg", "completed_f_avg"]


def _make_param_star(path, n=3):
    fields = ["iteration", "subtomo_mode", "lp_rad"] + STAGES
    rows = [{"iteration": i + 1, "subtomo_mode": "ali_singleref", "lp_rad": 8.0,
             "completed_ali": 0, "completed_p_avg": 0, "completed_f_avg": 0}
            for i in range(n)]
    write_params(str(path), "stopgap_subtomo_parameters", fields, rows)


def test_read_write_roundtrip(tmp_path):
    p = tmp_path / "param.star"
    _make_param_star(p, 3)
    fields, rows = read_params(str(p), "stopgap_subtomo_parameters")
    assert len(rows) == 3
    assert rows[0]["iteration"] == 1 and rows[0]["subtomo_mode"] == "ali_singleref"
    assert rows[0]["lp_rad"] == 8.0 and rows[0]["completed_ali"] == 0


def test_ledger_next_and_complete(tmp_path):
    p = tmp_path / "param.star"
    _make_param_star(p, 3)
    led = JobLedger(str(p), "stopgap_subtomo_parameters", stages=STAGES)
    assert led.next_job() == 0
    assert led.pending() == [0, 1, 2]
    for st in STAGES:
        led.complete(0, st)
    assert led.next_job() == 1                 # row 0 done -> advance


def test_ledger_resumes_from_disk(tmp_path):
    p = tmp_path / "param.star"
    _make_param_star(p, 3)
    led = JobLedger(str(p), "stopgap_subtomo_parameters", stages=STAGES)
    for st in STAGES:
        led.complete(0, st)                    # writes to disk each time
    led.complete(1, "completed_ali")           # row 1 partially done (not final stage)
    # simulate a fresh process / restart: reload from the same file
    led2 = JobLedger(str(p), "stopgap_subtomo_parameters", stages=STAGES)
    assert led2.next_job() == 1                # row 0 fully done persisted; row 1 not final
    assert led2.stage_done(1, "completed_ali") is True
    assert led2.stage_done(1, "completed_f_avg") is False
