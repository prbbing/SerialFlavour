from threading import Barrier, Event

from src.runtime.collection import qualify
from src.runtime.scheduler import Job, schedule


def test_idle_slot_runs_independent_seed_and_preserves_cleanup_order():
    finished = Event()
    events = []

    def slow(gpu):
        assert finished.wait(5)
        events.append("parent")

    def independent(gpu):
        events.append("independent")
        finished.set()

    jobs = [Job("parent_5", (), slow, pinned_gpu="1")]
    jobs.extend(qualify([
        Job("prepare", (), lambda gpu: None),
        Job("cache_b_graph_5", ("prepare",), lambda gpu: events.append("dependent")),
        Job("cache_b_graph_1", ("prepare",), independent),
        Job("prune", (), lambda gpu: events.append("cleanup"),
            after_finished=("cache_b_graph_1", "cache_b_graph_5")),
    ], "reuse/", {5: "parent_5"}))
    assert set(schedule(jobs, ["0", "1"]).values()) == {"ok"}
    assert events == ["independent", "parent", "dependent", "cleanup"]


def test_parent_failure_blocks_only_its_own_seed():
    def fail(gpu):
        raise ValueError("failed seed")

    jobs = [Job("upstream_1", (), fail)]
    for prefix in ("small/", "large/"):
        jobs.extend(qualify([Job("cache_y_1", (), lambda gpu: None),
                             Job("cache_y_2", (), lambda gpu: None)],
                            prefix, {1: "upstream_1"}))
    result = schedule(jobs, ["0", "1"])
    for prefix in ("small/", "large/"):
        assert result[prefix + "cache_y_1"] == "blocked"
        assert result[prefix + "cache_y_2"] == "ok"


def test_five_seeds_share_one_gpu_and_fail_individually():
    barrier = Barrier(5, timeout=5)
    used = {}

    def train(seed, gpu):
        used[seed] = gpu
        barrier.wait()
        if seed == 2:
            raise RuntimeError("seed failed")

    names = tuple(f"model_{seed}" for seed in range(5))
    jobs = [Job(name, (), lambda gpu, i=i: train(i, gpu), gpu_group="refiner_1")
            for i, name in enumerate(names)]
    jobs.append(Job("evaluate", names, lambda gpu: None))
    jobs.append(Job("cleanup", (), lambda gpu: None, after_finished=names))
    status = schedule(jobs, ["0", "1"])
    assert len(used) == 5 and len(set(used.values())) == 1
    assert [status[name] for name in names] == ["ok", "ok", "failed: seed failed", "ok", "ok"]
    assert status["evaluate"] == "blocked" and status["cleanup"] == "ok"


def test_10m_groups_separate_configs_recipes_and_upstream_seeds(tmp_path, monkeypatch):
    from collections import Counter
    from pathlib import Path
    from types import SimpleNamespace
    from src.pipeline.experiment_config import load_study_config
    from src.runtime.experiment import plan

    monkeypatch.setenv("POST_REFINE_RUN_ROOT", str(tmp_path))
    opts = SimpleNamespace(mode="auto", dry_run=True, downstream_workers=5)
    groups = Counter()
    for path in Path("configs/experiments/scaling_10m").glob("*.json"):
        study = load_study_config(path)
        for job in qualify(plan(study, opts), path.stem + "/", {}):
            if job.gpu_group:
                assert job.gpu_group == job.name.rsplit("_", 1)[0] + "_batch0"
                groups[job.gpu_group] += 1
    assert len(groups) == 30 and set(groups.values()) == {5}


def test_serial_preparation_can_overlap_gpu_training():
    barrier = Barrier(2, timeout=5)
    seen = []

    def prepare(cpu):
        assert cpu == ""
        seen.append("start")
        barrier.wait()
        seen.append("done")

    jobs = [Job("train", (), lambda gpu: barrier.wait()),
            Job("first", (), prepare, cpu_only=True),
            Job("second", (), lambda cpu: seen.append("next"), cpu_only=True)]
    assert set(schedule(jobs, ["0"]).values()) == {"ok"}
    assert seen == ["start", "done", "next"]


def test_20m_schedule(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    from src.pipeline.experiment_config import load_study_config
    from src.runtime.experiment import plan

    monkeypatch.setenv("POST_REFINE_RUN_ROOT", str(tmp_path))
    opts = SimpleNamespace(mode="auto", dry_run=True, downstream_workers=1,
                           graph_workers=1, serial_prepare=True, workers=1)
    jobs = [job for path in Path("configs/experiments/scaling_20m").glob("*.json")
            for job in qualify(plan(load_study_config(path), opts), path.stem + "/", {})]
    assert sum(j.cpu_only for j in jobs) == 4
    assert sum("/upstream_" in j.name for j in jobs) == 10
    for recipe in ("DNN-ori-pair", "DNN-graph"):
        training = [j for j in jobs if f"/{recipe}_" in j.name]
        assert len(training) == 75 and all(j.gpu_group is None for j in training)
