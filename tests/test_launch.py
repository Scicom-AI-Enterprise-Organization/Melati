import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "serve"))
import launch  # noqa: E402


def test_a_retired_replica_keeps_its_port_and_runs_nothing():
    cfg = {"services": {"align": {"port": 18400, "replicas": [None, [1], [5]]}}}
    assert [(k, g, p) for _, _, k, g, p in launch.replicas(cfg)] == [(1, [1], 18401), (2, [5], 18402)]


def test_a_config_names_its_paths_by_variable(tmp_path, monkeypatch):
    monkeypatch.setenv("MELATI_DATA", "/data/melati")
    monkeypatch.delenv("MELATI_ROOT", raising=False)
    monkeypatch.setattr(launch, "MELATI_ROOT", "/root/melati")      # its default, read at import from a shell that
                                                                    # may export its own (the README's setup does)
    cfg = tmp_path / "cluster.json"
    cfg.write_text('{"run_dir": "${MELATI_DATA}/serve", "services": {"mos": {"venv": "${MELATI_ROOT}/.venv-melati", '
                   '"args": ["--path", "${MELATI_DATA}"], "port": 1, "replicas": [[0]]}}}')
    got = launch.load(cfg)
    assert got["run_dir"] == "/data/melati/serve"
    assert got["services"]["mos"]["venv"] == "/root/melati/.venv-melati"
    assert got["services"]["mos"]["args"] == ["--path", "/data/melati"]


def test_a_config_naming_an_unset_variable_stops(tmp_path, monkeypatch):
    monkeypatch.delenv("NOT_SET_ANYWHERE", raising=False)
    cfg = tmp_path / "cluster.json"
    cfg.write_text('{"run_dir": "${NOT_SET_ANYWHERE}/serve", "services": {}}')
    try:
        launch.load(cfg)
    except SystemExit as e:
        assert "NOT_SET_ANYWHERE" in str(e)
    else:
        raise AssertionError("an unset variable was let through")


def test_a_dropped_replica_leaves_the_config_and_a_moved_one_changes_gpu(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(launch.time, "sleep", lambda s: None)
    monkeypatch.setattr(launch, "healthy", lambda *a, **k: False)
    path = tmp_path / "cluster.json"
    path.write_text(json.dumps({"run_dir": str(tmp_path / "serve"), "endpoints": str(tmp_path / "serve" / "endpoints.json"),
                                "services": {"mos": {"port": 1, "replicas": [[0], [3]]}, "tag": {"port": 9, "replicas": [[1]]}}}))
    (tmp_path / "serve").mkdir()
    launch.drop(path, launch.load(path), ["mos", "tag"])
    left = json.loads(path.read_text())["services"]
    assert left["mos"]["replicas"] == [[0]] and left["tag"]["replicas"] == [[1]]      # a service keeps one
    started = []
    monkeypatch.setattr(launch, "restart", lambda cfg, only, which: started.append((only, which)))
    launch.move(path, launch.load(path), ["tag"], [0, 1], [4])
    assert json.loads(path.read_text())["services"]["tag"]["replicas"] == [[4], [4]]    # the one after the last is new
    assert started == [(["tag"], [0, 1])]
