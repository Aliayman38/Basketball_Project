"""Turn the pipeline's report files into the values shown on the dashboard.

Every function returns None (or an empty list) when a report is missing, so the
page can say that there is no data instead of showing made-up numbers.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

TEAM_KEYS = (("T1", "Team 0"), ("T2", "Team 1"))


def _read_json(path):
    if not path or not Path(path).is_file():
        return None
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_rows(path) -> dict[str, dict]:
    if not path or not Path(path).is_file():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {row["player_id"]: row for row in csv.DictReader(f) if row.get("player_id")}


def _number(row: dict, key: str) -> float | None:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return None


def possession(path) -> dict | None:
    """Share of each team among the frames in which a team had the ball."""
    report = _read_json(path)
    if not report:
        return None
    teams = report.get("summary", {}).get("team_possession", {})
    frames = [sum(teams.get(key, {}).get("frames", 0) for key in keys) for keys in TEAM_KEYS]
    total = sum(frames)
    if total == 0:
        return None
    return {
        "team_0_frames": frames[0],
        "team_1_frames": frames[1],
        "team_0_pct": round(100 * frames[0] / total, 1),
        "team_1_pct": round(100 * frames[1] / total, 1),
    }


def shots(shots_path, scores_path) -> list[dict] | None:
    """Made shots, each with the team the pipeline assigned (None if unknown)."""
    report = _read_json(shots_path)
    if report is None:
        return None
    scores = _read_json(scores_path) or {}
    team_by_frame = {e["frame"]: e["team"] for e in scores.get("shot_events", [])}
    result = []
    for shot in report.get("made_shots", []):
        numbers = re.findall(r"\d+", str(shot.get("frames", "")))
        end_frame = int(numbers[-1]) if numbers else None
        result.append({**shot, "team": team_by_frame.get(end_frame)})
    return result


def players(distance_path, speed_path, trajectories_path=None) -> list[dict]:
    distances, speeds = _read_rows(distance_path), _read_rows(speed_path)
    tracks = (_read_json(trajectories_path) or {}).get("players", {})
    result = []
    for pid in sorted({*distances, *speeds}, key=lambda p: (not p.isdigit(), int(p) if p.isdigit() else 0, p)):
        teams = [r["team"] for r in tracks.get(pid, []) if r.get("team")]
        result.append({
            "id": pid,
            "team": max(set(teams), key=teams.count) if teams else None,
            "distance_m": _number(distances.get(pid, {}), "total_distance_m"),
            "speed_m_s": _number(speeds.get(pid, {}), "avg_speed_m_s"),
        })
    return result


def court(landmarks_path) -> dict | None:
    """How often the court was found in the video."""
    report = _read_json(landmarks_path)
    if not report or not report.get("total_frames"):
        return None
    return {
        "total_frames": report["total_frames"],
        "frames_with_court": report["frames_with_kp"],
        "visible_pct": round(100 * report["frames_with_kp"] / report["total_frames"], 1),
        "avg_keypoints": round(report["avg_kp_per_frame"], 1),
    }


def summary(files: dict, trajectories_path=None) -> dict:
    """The four cards at the top of the dashboard. Unknown values are None."""
    found = players(files.get("distance_csv"), files.get("speed_csv"), trajectories_path)
    speeds = [p["speed_m_s"] for p in found if p["speed_m_s"] is not None]
    distances = [p["distance_m"] for p in found if p["distance_m"] is not None]
    made = shots(files.get("shots_json"), files.get("scores_json"))
    return {
        "players_detected": len(found) or None,
        "shots_made": None if made is None else len(made),
        "avg_speed_m_s": round(sum(speeds) / len(speeds), 1) if speeds else None,
        "total_distance_m": round(sum(distances)) if distances else None,
    }
