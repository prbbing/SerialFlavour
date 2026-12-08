"""Exercise the production scheduler without CUDA, training or source data."""

import importlib.util
from pathlib import Path


def test_width_queue_reuses_gpus_across_configs_and_resumes(tmp_path, monkeypatch):
    path = Path("scripts/production/_recipe_queue.py")
    spec = importlib.util.spec_from_file_location("width_queue", path)
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    configs = sorted(Path(
        "configs/parallel_refine/experiments/upstream_model_complexity").glob("*.json"))
    assert len(configs) == 3
    active = set()
    events = []
    max_active = 0

    class Worker:
        def __init__(self, command, **kwargs):
            nonlocal max_active
            assert "--stage" in command, "100/0 must not launch DNN aggregation"
            self.stage = command[command.index("--stage") + 1]
            assert self.stage in {"parallel", "y", "eval", "prune"}
            self.gpu = command[command.index("--gpus") + 1]
            self.config = Path(command[command.index("--config") + 1]).stem
            self.seed = int(command[command.index("--seed") + 1])
            assert self.gpu not in active, "a GPU cannot run two units at once"
            active.add(self.gpu)
            max_active = max(max_active, len(active))
            self.pid = len(events) + 100
            # Keep the first B seed busy while other GPUs advance into F/G.
            self.remaining = (40 if "p142k" in self.config
                              and self.seed == 1 and self.stage == "parallel" else 1)
            events.append(("start", self.config, self.seed, self.stage))

        def poll(self):
            self.remaining -= 1
            if self.remaining >= 0:
                return None
            active.remove(self.gpu)
            events.append(("end", self.config, self.seed, self.stage))
            return 0

    monkeypatch.setattr(queue.subprocess, "Popen", Worker)
    monkeypatch.setattr(queue, "discover_external_parallels", lambda *args: {})
    monkeypatch.setattr(queue.signal, "signal", lambda *args: None)
    monkeypatch.setattr(queue.time, "sleep", lambda *args: None)
    args = [item for config in configs for item in ("--config", str(config))]
    args += ["--gpus", "0", "1", "2", "3", "--max-refine", "3",
             "--log-base", str(tmp_path / "logs"),
             "--state-dir", str(tmp_path / "state")]
    assert queue.main(args) == 0
    assert max_active == 4 and not active
    b1_end = events.index(("end", configs[0].stem, 1, "parallel"))
    assert any(event[0] == "start" and event[1] != configs[0].stem
               and event[3] == "parallel" for event in events[:b1_end])
    for config in configs:
        for seed in range(1, 6):
            assert [stage for event, name, number, stage in events
                    if event == "start" and name == config.stem and number == seed
                    ] == ["parallel", "y", "eval", "prune"]
    assert len(list((tmp_path / "state").glob("*.done"))) == 15
    event_count = len(events)
    assert queue.main(args) == 0
    assert len(events) == event_count, "completed runs should launch no workers"


def test_loss_grid_queues_all_configured_refiners_and_resumes(tmp_path, monkeypatch):
    from scripts.production import _recipe_queue as queue
    from collections import Counter
    from src.parallel_refine.config import EXPERIMENT_CONFIG_DIR, load_study_config

    config = sorted((EXPERIMENT_CONFIG_DIR / "loss_grid_scan").glob("*.json"))[0]
    study = load_study_config(config)
    expected = set(study.refiners["recipes"])
    assert expected == {"DNN-embed", "DNN-origin", "DNN-pair", "DNN-ori-pair", "DNN-graph"}
    commands = []

    class Worker:
        def __init__(self, command, **kwargs):
            self.pid = len(commands) + 100
            commands.append(command)

        def poll(self):
            return 0

    monkeypatch.setattr(queue.subprocess, "Popen", Worker)
    monkeypatch.setattr(queue, "discover_external_parallels", lambda *args: {})
    monkeypatch.setattr(queue.signal, "signal", lambda *args: None)
    monkeypatch.setattr(queue.time, "sleep", lambda *args: None)
    state = tmp_path / "state"
    log = tmp_path / "logs"
    args = ["--config", str(config), "--gpus", "0", "--log-base", str(log),
            "--state-dir", str(state)]

    assert queue.main(args) == 0
    recipe_cmds = [cmd for cmd in commands if "--stage" in cmd and
                   cmd[cmd.index("--stage") + 1] == "recipe"]
    assert Counter(cmd[cmd.index("--recipe") + 1] for cmd in recipe_cmds) == {
        recipe: len(study.seeds) for recipe in expected}
    aggregate, = [cmd for cmd in commands if "--aggregate-parallel-seeds" in cmd]
    assert "--recipe" not in aggregate
    assert len(list(state.glob(config.stem + ".seed*.done"))) == len(study.seeds)
    assert (log / "aggregate" / f"{config.stem}.done").is_file()
    count = len(commands)
    assert queue.main(args) == 0
    assert len(commands) == count
