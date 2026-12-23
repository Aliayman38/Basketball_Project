"""Dashboard checks. They need flask and opencv, but no weights and no GPU."""

import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).parents[1]

STUB_PIPELINE = '''
import csv, json, sys, torch
from pathlib import Path
VIDEO_PATH = 'x.mp4'
MODEL_PATH = 'models/weights/last.pt'
OUTPUT_PATH = 'output_video/tracking_output.mp4'
TRAJECTORIES_PATH = 'output_video/trajectories.json'
DEVICE = torch.device('cuda:0')
TEAM_0_DESC = "a"
TEAM_1_DESC = "b"
assert Path(MODEL_PATH).is_file(), MODEL_PATH
if Path('FAIL').exists():
    sys.exit(1)
out = Path(TRAJECTORIES_PATH).parent
out.mkdir(parents=True, exist_ok=True)
def dump(name, data): (out / name).write_text(json.dumps(data))
dump('trajectories.json', {'players': {'1': [{'team': 'T1'}], '2': [{'team': 'T2'}]}})
dump('possession_report.json', {'summary': {'team_possession': {
    'T1': {'frames': 70, 'percentage': 28.8}, 'T2': {'frames': 30, 'percentage': 12.3}}}})
dump('shots.json', {'made_shots': [
    {'shot': 1, 'frames': '10\\u201320', 'apex_frame': 9, 'confidence': 0.4},
    {'shot': 2, 'frames': '50\\u201360', 'apex_frame': 49, 'confidence': 0.5}]})
dump('scores.json', {'team_0': 0, 'team_1': 2, 'total_shots': 2,
    'shot_events': [{'frame': 20, 'team': 1}, {'frame': 60, 'team': 1}]})
dump('landmarks.json', {'total_frames': 200, 'frames_with_kp': 150, 'avg_kp_per_frame': 10.66, 'per_frame': []})
for name, field, values in (('distance_report', 'total_distance_m', (38.8, 25.8)),
                            ('speed_report', 'avg_speed_m_s', (4.0, 3.0))):
    with open(out / f'{name}.csv', 'w', newline='') as f:
        csv.writer(f).writerows([['player_id', field], ['1', values[0]], ['2', values[1]]])
print('Done')
'''


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A copy of the web app next to a stand-in pipeline that writes known reports."""
    web = tmp_path / "basketball_webapp"
    web.mkdir()
    for name in ("app.py", "results.py"):
        shutil.copy(ROOT / "basketball_webapp" / name, web)
    shutil.copytree(ROOT / "basketball_webapp" / "templates", web / "templates")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "__init__.py").touch()
    shutil.copy(ROOT / "src" / "weights.py", tmp_path / "src")
    (tmp_path / "main.py").write_text(STUB_PIPELINE, encoding="utf-8")
    (tmp_path / "torch.py").write_text(  # stand-in, so the test does not load PyTorch
        "class cuda:\n    is_available = staticmethod(lambda: True)\ndevice = str\n"
    )
    video = cv2.VideoWriter(str(tmp_path / "clip.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for _ in range(5):
        video.write(np.zeros((48, 64, 3), np.uint8))
    video.release()

    monkeypatch.setattr(sys, "path", sys.path[:])
    for name in ("results", "src", "src.weights"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    spec = importlib.util.spec_from_file_location("dashboard_app", web / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield tmp_path, module.app.test_client()
    for name in ("results", "src", "src.weights"):
        sys.modules.pop(name, None)


def add_weights(root):
    folder = root / "models" / "weights"
    folder.mkdir(parents=True)
    for name in ("detector.pt", "court_kp.pt"):
        (folder / name).write_bytes(b"x")


def upload(root, client):
    with open(root / "clip.avi", "rb") as f:
        assert client.post("/upload", data={"file": (f, "clip.avi")}).json["success"]


def run_analysis(root, client):
    upload(root, client)
    model = client.get("/models").json[0]["path"]
    response = client.post("/process", json={"model_path": model})
    assert response.json["success"], response.json
    for _ in range(300):
        status = client.get("/status").json
        if not status["is_processing"]:
            return status
        time.sleep(0.1)
    raise AssertionError("analysis did not finish")


REPORTS = ["possession", "shots", "landmarks", "player_stats", "distance", "speed"]


@pytest.mark.parametrize("report", REPORTS)
def test_no_numbers_before_an_analysis(project, report):
    _, client = project
    assert client.get(f"/analytics/{report}").json == {"available": False}


def test_missing_weights_are_explained(project):
    root, client = project
    upload(root, client)
    response = client.post("/process", json={})
    assert response.status_code == 400
    assert "court_kp.pt" in response.json["error"]
    assert "private" in response.json["error"]


def test_unlisted_model_path_is_refused(project):
    root, client = project
    add_weights(root)
    upload(root, client)
    assert client.post("/process", json={"model_path": "C:\\other.pt"}).status_code == 400


def test_results_come_from_the_pipeline(project):
    root, client = project
    add_weights(root)
    status = run_analysis(root, client)
    assert status["error"] is None and status["has_results"], status["logs"]

    possession = client.get("/analytics/possession").json
    assert (possession["team_0_pct"], possession["team_1_pct"]) == (70.0, 30.0)
    assert [s["team"] for s in client.get("/analytics/shots").json["made_shots"]] == [1, 1]
    assert client.get("/analytics/landmarks").json["visible_pct"] == 75.0
    players = client.get("/analytics/player_stats").json["players"]
    assert [(p["id"], p["team"]) for p in players] == [("1", "T1"), ("2", "T2")]

    stats = client.get("/results").json["stats"]
    assert stats["players_detected"] == 2
    assert stats["shots_made"] == 2
    assert stats["avg_speed_m_s"] == 3.5
    assert stats["total_distance_m"] == 65


def test_failed_run_shows_an_error_and_no_old_results(project):
    root, client = project
    add_weights(root)
    run_analysis(root, client)
    (root / "FAIL").touch()
    status = run_analysis(root, client)
    assert status["error"] and not status["has_results"]
    assert client.get("/analytics/possession").json == {"available": False}


def test_page_has_no_built_in_numbers():
    page = (ROOT / "basketball_webapp/templates/index.html").read_text(encoding="utf-8")
    script = (ROOT / "basketball_webapp/static/js/app.js").read_text(encoding="utf-8")
    for value in (">58%<", ">42%<", ">87%<", ">4.2<", ">2.4<", "10 Players"):
        assert value not in page
    assert "Math.random" not in script


def test_server_is_local_and_not_in_debug_mode():
    source = (ROOT / "basketball_webapp/app.py").read_text(encoding="utf-8")
    assert "host='127.0.0.1'" in source
    assert "debug=True" not in source
