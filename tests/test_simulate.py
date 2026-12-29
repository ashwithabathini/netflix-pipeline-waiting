from pipeline.simulate import (
    make_workload,
    run_new_design,
    run_new_design_no_cache_no_coalesce,
    run_old_design,
    summarize,
)


def test_workload_has_overlapping_requests():
    reqs = make_workload(seed=1, seasons=2, episodes_per_season=8)
    assert len(reqs) == 10
    sets = [set(r.episode_ids) for r in reqs]
    assert any(a < b for a in sets for b in sets)  # strict subsets exist


def test_old_design_waiting_dominates():
    reqs = make_workload(seed=3)
    old = run_old_design(reqs, seed=3)
    assert old.compute_share < 0.5
    assert old.median_turnaround > old.median_compute


def test_new_design_is_faster_end_to_end():
    reqs = make_workload(seed=3)
    old = run_old_design(reqs, seed=3)
    new = run_new_design(reqs, seed=3)
    assert new.median_turnaround < old.median_turnaround / 3


def test_cache_and_coalescing_cut_episode_computations():
    reqs = make_workload(seed=3)
    old = run_old_design(reqs, seed=3)
    new = run_new_design(reqs, seed=3)
    assert new.total_episodes_computed < old.total_episodes_computed
    assert new.total_cache_hits > 0


def test_batched_only_between_old_and_new():
    reqs = make_workload(seed=3)
    old = run_old_design(reqs, seed=3)
    batch = run_new_design_no_cache_no_coalesce(reqs, seed=3)
    new = run_new_design(reqs, seed=3)
    assert new.median_turnaround < batch.median_turnaround < old.median_turnaround


def test_coalesced_requests_get_covering_turnaround():
    reqs = make_workload(seed=3)
    new = run_new_design(reqs, seed=3)
    assert any(r.coalesced_away for r in new.runs)
    assert len(new.runs) == len(reqs)


def test_seeded_reproducible():
    a = summarize(range(3))
    b = summarize(range(3))
    assert a == b


def test_summary_shape():
    s = summarize(range(2))
    assert s["end_to_end_speedup"] > s["compute_speedup"] or s["end_to_end_speedup"] > 3
    assert 0 < s["old_compute_share"] < 1
