import math
from typing import Any, Dict, Iterable, List

from fugue import FugueWorkflow

from tune import optimize_by_continuous_asha
from tune.concepts.dataset import TuneDatasetBuilder
from tune.concepts.flow import Monitor, Trial, TrialDecision, TrialReport
from tune.concepts.space import Grid, Space
from tune.constants import TUNE_REPORT_METRIC
from tune.iterative.asha import ASHAJudge, BoundedHistory, RungHeap
from tune.iterative.objective import IterativeObjectiveFunc
import pytest


def test_rung_heap():
    h = RungHeap(2)
    assert 2 == h.capacity
    assert not h.full
    assert math.isnan(h.best)
    assert 0 == len(h)
    assert [] == h.bests
    assert h.push(rp("a", 1))
    assert h.push(rp("b", 0.1))
    assert h.push(rp("a", 2))
    assert h.push(rp("c", 0.5))
    assert not h.push(rp("d", 0.6))
    assert 0.1 == h.best
    assert 2 == len(h)
    assert h.full
    assert "a" not in h
    assert "d" not in h
    assert "b" in h
    assert "c" in h
    assert [1.0, 0.1, 0.1, 0.1, 0.1] == h.bests
    assert h.push(rp("e", 0.01))
    assert [1.0, 0.1, 0.1, 0.1, 0.1, 0.01] == h.bests
    assert "b" in h and "e" in h and 2 == len(h)
    assert h.push(rp("e", 5))
    assert [1.0, 0.1, 0.1, 0.1, 0.1, 0.01, 0.01] == h.bests
    values = {x.trial_id: x for x in h.values()}
    assert "b" in values and "e" in values and 2 == len(values)
    assert 5.0 == values["e"].sort_metric


def test_bounded_history():
    # unbounded: plain list behavior, no window metadata
    h = BoundedHistory()
    assert not h.bounded
    assert h.window is None
    for i in range(5):
        h.append(i)
    assert [0, 1, 2, 3, 4] == list(h)
    assert 5 == h.total
    assert 0 == h.dropped
    assert isinstance(h, list)

    # bounded: only the most recent items survive
    h = BoundedHistory(2)
    assert h.bounded
    assert 2 == h.window
    for i in range(5):
        h.append(i)
    assert [3, 4] == list(h)
    assert 5 == h.total
    assert 3 == h.dropped
    assert isinstance(h, list)

    # window 1 keeps just the latest
    h = BoundedHistory(1)
    h.append("a")
    h.append("b")
    assert ["b"] == list(h)
    assert 2 == h.total and 1 == h.dropped


def test_rung_heap_bounded_bests():
    # bounded bests list, but the heap and current best stay accurate
    h = RungHeap(2, bests_window=3)
    bests = h.bests
    assert bests.bounded and 3 == bests.window
    assert h.push(rp("a", 1))
    assert h.push(rp("b", 0.1))
    assert h.push(rp("a", 2))
    assert h.push(rp("c", 0.5))
    assert not h.push(rp("d", 0.6))
    assert 0.1 == h.best  # true best despite the window
    # only last 3 best-so-far values are retained
    assert [0.1, 0.1, 0.1] == list(h.bests)
    assert 5 == h.bests.total
    assert 2 == h.bests.dropped
    # heap still holds the real ranking candidates
    values = {x.trial_id: x for x in h.values()}
    assert {"b", "c"} == set(values)

    assert h.push(rp("e", 0.01))
    assert 0.01 == h.best
    assert [0.1, 0.1, 0.01] == list(h.bests)
    values = {x.trial_id: x for x in h.values()}
    assert {"b", "e"} == set(values)


def test_asha_judge_invalid_history_window():
    with pytest.raises(ValueError):
        ASHAJudge(schedule=[(1.0, 2)], history_window=0)
    with pytest.raises(ValueError):
        ASHAJudge(schedule=[(1.0, 2)], history_window=-1)


def test_asha_judge_default_keeps_full_history():
    seen = []

    def should_stop(report, history, rungs):
        # receives the ordinary full history and can read window metadata
        assert not history.bounded
        assert history.window is None
        assert history.dropped == 0
        seen.append((report.trial_id, len(history), history.total))
        return False

    j = ASHAJudge(
        schedule=[(1.0, 2), (2.0, 1)],
        trial_early_stop=should_stop,
    )
    for i in range(4):
        j.judge(rp("a", 0.9 - i * 0.1, 0))
    # every prior report is visible to the callback
    assert [("a", k, k) for k in range(4)] == seen
    # decision metadata stays empty in default mode
    d = j.judge(rp("a", 0.5, 0))
    assert {} == d.metadata
    # rungs keep the complete best progression too
    rung = j._get_judge(rp("a", 0.5, 0).trial)._rungs[0]
    assert not rung.bests.bounded
    assert 5 == len(rung.bests)


def test_asha_judge_bounded_trial_history():
    seen = []

    def should_stop(report, history, rungs):
        seen.append(
            (
                report.trial_id,
                [x.sort_metric for x in history],
                history.window,
                history.total,
                history.dropped,
            )
        )
        return False

    j = ASHAJudge(
        schedule=[(1.0, 2), (2.0, 1)],
        trial_early_stop=should_stop,
        history_window=2,
    )
    assert 2 == j.history_window
    metrics = [0.9, 0.8, 0.7, 0.6]
    for m in metrics:
        j.judge(rp("a", m, 0))

    # callback only ever sees the 2 most recent prior reports
    assert seen == [
        ("a", [], 2, 0, 0),
        ("a", [0.9], 2, 1, 0),
        ("a", [0.9, 0.8], 2, 2, 0),
        ("a", [0.8, 0.7], 2, 3, 1),
    ]

    # bounded decision metadata allows cross-checking the window coverage:
    # 5 reports seen, only the 2 most recent are retained
    d = j.judge(rp("a", 0.5, 0))
    assert {
        "history_window": 2,
        "history_total": 5,
        "history_dropped": 3,
    } == d.metadata

    # rung bests are bounded, but best/heap ranking remain exact
    rung = j._get_judge(rp("a", 0.5, 0).trial)._rungs[0]
    assert rung.bests.bounded
    assert 2 == len(rung.bests)
    assert 5 == rung.bests.total
    assert 0.5 == rung.best
    assert "a" in rung


def test_asha_judge_bounded_promotion_matches_unbounded():
    # the heap decides promotion, so bounded history must not change outcomes
    def make(window):
        return ASHAJudge(
            schedule=[(1.0, 2), (2.0, 1)],
            always_checkpoint=True,
            history_window=window,
        )

    jb, ju = make(2), make(None)
    reports = [
        rp("a", 0.5, 0),
        rp("b", 0.6, 0),
        rp("a", 0.4, 1),
        rp("c", 0.2, 0),
    ]
    bounded = [jb.judge(r) for r in reports]
    unbounded = [ju.judge(r) for r in reports]
    for db, du in zip(bounded, unbounded):
        assert db.budget == du.budget
        assert db.should_stop == du.should_stop
        assert db.reason == du.reason


def test_asha_judge_bounded_early_stop_uses_recent_window_only():
    # stop only when the most recent prior metric is worse than current
    def should_stop(report, history, rungs):
        return bool(history) and history[-1].sort_metric < report.sort_metric

    j = ASHAJudge(
        schedule=[(1.0, 2), (2.0, 1)],
        trial_early_stop=should_stop,
        history_window=1,
    )
    j.judge(rp("a", 0.9, 0))  # history empty -> promoted
    j.judge(rp("a", 0.8, 0))  # window [0.9], improving -> promoted
    d = j.judge(rp("a", 0.85, 0))  # window [0.8], regression -> stopped
    assert d.should_stop
    assert "trial early stop" in d.reason
    # the stop can be reconciled against exactly the retained window;
    # the stopping report is never appended to the history
    assert 1 == d.metadata["history_window"]
    assert 2 == d.metadata["history_total"]
    assert 1 == d.metadata["history_dropped"]


def test_asha_judge_bounded_monitor_still_sees_all_reports():
    class M(Monitor):
        def __init__(self):
            self.reports: List[TrialReport] = []
            self.decisions: List[TrialDecision] = []

        def on_report(self, report: TrialReport) -> None:
            self.reports.append(report)

        def on_judge(self, decision: TrialDecision) -> None:
            self.decisions.append(decision)

    monitor = M()
    j = ASHAJudge(
        schedule=[(1.0, 2), (2.0, 1)],
        monitor=monitor,
        history_window=1,
    )
    for i in range(4):
        j.judge(rp("a", 0.9 - i * 0.1, 0))
    # monitor receives every real, confirmed report regardless of the window
    assert 4 == len(monitor.reports)
    assert 4 == len(monitor.decisions)
    assert [0.9, 0.8, 0.7, 0.6] == [r.sort_metric for r in monitor.reports]
    for d in monitor.decisions:
        assert 1 == d.metadata["history_window"]


# TODO: test multiple partitions


def test_asha_judge_simple_happy_path():
    j = ASHAJudge(schedule=[(1.0, 2), (2.0, 1)])
    d = j.judge(rp("a", 0.5, 0))
    assert 2.0 == d.budget
    assert not d.should_checkpoint
    d = j.judge(rp("b", 0.6, 0))
    assert 2.0 == d.budget
    assert not d.should_checkpoint
    d = j.judge(rp("a", 0.4, 1))
    assert d.should_stop
    assert d.should_checkpoint
    # stop criteria met, so other jobs won't get more budget
    d = j.judge(rp("c", 0.2, 0))
    assert d.should_stop
    assert d.should_checkpoint


def test_asha_stop():
    def should_stop(keys, rungs):
        metrics = []
        for r in rungs:
            if len(r) == 0:
                break
            if not r.full:
                return False
            metrics.append(r.best)
        if len(metrics) < 2:
            return False
        return metrics[-2] - metrics[-1] < 0.2

    j = ASHAJudge(
        schedule=[(1.0, 2), (2.0, 2), (3.0, 1)],
        always_checkpoint=True,
        study_early_stop=should_stop,
    )
    d = j.judge(rp("a", 0.6, 0))
    assert 2.0 == d.budget
    assert d.should_checkpoint
    d = j.judge(rp("b", 0.5, 0))
    assert 2.0 == d.budget
    assert d.should_checkpoint
    d = j.judge(rp("c", 0.4, 0))
    assert 2.0 == d.budget
    assert d.should_checkpoint
    d = j.judge(rp("b", 0.45, 1))
    assert 3.0 == d.budget
    assert d.should_checkpoint
    d = j.judge(rp("c", 0.39, 1))
    assert 3.0 == d.budget
    assert d.should_checkpoint
    d = j.judge(rp("x", 0.45, 0))
    # rungs[1] and rungs[0] diff so somall
    # no longer accept new trials
    assert 0.0 == d.budget
    assert d.should_checkpoint
    d = j.judge(rp("b", 0.45, 1))
    assert 3.0 == d.budget  # existed ids can still be accepted
    assert d.should_checkpoint
    d = j.judge(rp("a", 0.44, 2))
    assert 0.0 == d.budget  # already stopped
    assert d.should_checkpoint


def test_trial_stop():
    def should_stop(report, history, rungs):
        return not all(report.trial_id in x for x in rungs[: report.rung])

    j = ASHAJudge(
        schedule=[(1.0, 2), (2.0, 2), (3.0, 1)],
        always_checkpoint=True,
        trial_early_stop=should_stop,
    )
    d = j.judge(rp("a", 0.6, 0))
    assert 2.0 == d.budget
    assert d.should_checkpoint
    d = j.judge(rp("b", 0.5, 0))
    assert 2.0 == d.budget
    assert d.should_checkpoint
    d = j.judge(rp("c", 0.4, 0))
    assert 2.0 == d.budget
    assert d.should_checkpoint
    d = j.judge(rp("a", 0.1, 1))
    assert d.should_stop  # kicked out by c
    assert d.should_checkpoint


def test_run_asha(tmpdir):
    class M(Monitor):
        def on_report(self, report: TrialReport) -> None:
            print(report)

    def assert_metric(df: Iterable[Dict[str, Any]], metric: float, ct: int) -> None:
        n = 0
        for row in df:
            assert row[TUNE_REPORT_METRIC] == metric
            n += 1
        assert n == ct

    space = Space(a=Grid(0, 1, 2, 3))
    dag = FugueWorkflow()
    dataset = TuneDatasetBuilder(space, str(tmpdir)).build(dag, shuffle=False)
    obj = F()
    res = optimize_by_continuous_asha(
        obj,
        dataset,
        plan=[[1.0, 3], [1.0, 2], [1.0, 1], [1.0, 1]],
        checkpoint_path=str(tmpdir),
    )
    res.result(1).output(assert_metric, dict(metric=1.0, ct=1))

    res = optimize_by_continuous_asha(
        obj,
        dataset,
        plan=[[2.0, 2], [1.0, 1], [1.0, 1]],
        checkpoint_path=str(tmpdir),
        monitor=M(),
    )
    res.result(1).output(assert_metric, dict(metric=1.0, ct=1))
    dag.run()


def test_run_asha_with_bounded_history(tmpdir):
    class WindowChecker:
        def __init__(self):
            self.max_len = 0
            self.all_bounded = True

        def __call__(self, report, history, rungs):
            self.all_bounded = self.all_bounded and history.bounded
            self.max_len = max(self.max_len, len(history))
            assert len(history) == history.total - history.dropped
            return False

    checker = WindowChecker()

    def assert_metric(df: Iterable[Dict[str, Any]], metric: float, ct: int) -> None:
        n = 0
        for row in df:
            assert row[TUNE_REPORT_METRIC] == metric
            n += 1
        assert n == ct

    space = Space(a=Grid(0, 1, 2, 3))
    dag = FugueWorkflow()
    dataset = TuneDatasetBuilder(space, str(tmpdir)).build(dag, shuffle=False)
    res = optimize_by_continuous_asha(
        F(),
        dataset,
        plan=[[1.0, 3], [1.0, 2], [1.0, 1], [1.0, 1]],
        checkpoint_path=str(tmpdir),
        trial_early_stop=checker,
        history_window=2,
    )
    # promotion is driven by the complete heaps, so the winner is unchanged
    res.result(1).output(assert_metric, dict(metric=1.0, ct=1))
    dag.run()
    assert checker.all_bounded
    assert checker.max_len <= 2


def rp(tid, metric, rung=0, keys=[]):
    t = Trial(tid, {}, keys=keys)
    return TrialReport(t, metric=metric, rung=rung)


class F(IterativeObjectiveFunc):
    def __init__(self):
        super().__init__()
        self._it = 0
        self._all = [
            [9, 3, 1, 1],
            [8, 6, 5, 5],
            [8, 5, 4, 3],
            [7, 4, 3, 4],
        ]

    def save_checkpoint(self, fs):
        with fs.open("x", "w") as f:
            f.write(str(self._it))

    def load_checkpoint(self, fs):
        with fs.open("x", "r") as f:
            self._it = int(f.read())

    def run_single_iteration(self):
        trial = self.current_trial
        metric = self._all[trial.params.simple_value["a"]][self._it]
        self._it += 1
        return TrialReport(trial, metric=metric)

    def copy(self):
        return F()
