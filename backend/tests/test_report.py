"""PDF report of a session (FR-13): GET /api/sessions/{id}/report.pdf."""

import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rfea_backend.app import create_app
from rfea_backend.db.repo import Repo
from rfea_backend.report import session_report
from rfea_backend.settings import Settings


def pages(pdf: bytes) -> int:
    return len(re.findall(rb"/Type\s*/Page(?!s)", pdf))


@pytest.fixture
def db(tmp_path: Path) -> str:
    return f"sqlite:///{(tmp_path / 'log.db').as_posix()}"


@pytest.fixture
def client(scenes_dir, model_dir, db) -> TestClient:
    settings = Settings(scenes_dir=scenes_dir, model_dir=model_dir, database_url=db)
    return TestClient(create_app(settings, realtime=False))


def run_session(client: TestClient) -> str:
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "start", "scene": "tone", "params": {}})
        while True:
            msg = ws.receive()
            if msg.get("text") and json.loads(msg["text"])["type"] == "session_ended":
                return json.loads(msg["text"])["session_id"]


def test_report_of_a_session_with_events(client) -> None:
    sid = run_session(client)
    assert len(client.get(f"/api/sessions/{sid}/events").json()) == 1
    r = client.get(f"/api/sessions/{sid}/report.pdf")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert f'filename="session-{sid}.pdf"' in r.headers["content-disposition"]
    assert r.content.startswith(b"%PDF")
    assert pages(r.content) >= 1


def test_report_of_a_session_without_events(client, db) -> None:
    Repo(db).create_session("empty", "tone", "0" * 64, {"gamma_db": 3, "tau": 0.95, "k_max": 20},
                            {"classes": ["BPSK"], "temperature": 1.0, "commit": "test"},
                            datetime.now(UTC))  # fmt: skip
    r = client.get("/api/sessions/empty/report.pdf")
    assert r.status_code == 200
    assert r.content.startswith(b"%PDF") and pages(r.content) >= 1


def test_report_of_a_missing_session_is_404(client) -> None:
    assert client.get("/api/sessions/nope/report.pdf").status_code == 404


def test_long_event_table_continues_on_the_next_pages() -> None:
    session = {"id": "s", "scene": "x", "scene_sha256": "0" * 64, "params": {}, "model": {},
               "started_at": "2026-12-02T10:00:00+00:00", "ended_at": None,
               "end_reason": None, "error": None}  # fmt: skip
    event = {"track_id": 1, "detected_at_s": 1.0, "decided_at_s": 1.15,
             "detected_at": "2026-12-02T10:00:01+00:00", "decided_at": "2026-12-02T10:00:01+00:00",
             "center_freq_hz": 100e6, "bandwidth_hz": 30e3, "status": "unknown", "label": None,
             "confidence": None, "n_frames": 20, "observation_s": 1.0, "snr_db": None,
             "bandwidth_out_of_range": False}  # fmt: skip
    pdf = session_report(session, [event | {"track_id": i} for i in range(200)])
    assert pages(pdf) >= 3
