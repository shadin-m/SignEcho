"""The HTTP layer, driven through Flask's test client.

Skipped (each test returns immediately) when Flask is not installed, so the
rest of the suite still runs on a bare interpreter.
"""

from __future__ import annotations

import importlib.util
import io
import time

import numpy as np

from test_web_engine import (
    PoseLandmarker,
    _png,
    _zip_bytes,
    engine_env,
)

HAVE_FLASK = importlib.util.find_spec("flask") is not None


def _jpeg() -> bytes:
    import cv2

    ok, buf = cv2.imencode(".jpg", np.full((90, 160, 3), 90, dtype=np.uint8))
    assert ok
    return buf.tobytes()


def _client(engine):
    from isl.web.server import create_app

    app = create_app(engine)
    app.testing = True
    return app.test_client()


def _poll(client, job: dict, timeout: float = 90.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        data = client.get(f"/api/jobs/{job['id']}").get_json()
        if data["status"] != "running":
            return data
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_index_page_and_assets_are_served():
    if not HAVE_FLASK:
        return
    with engine_env() as (engine, _, _):
        client = _client(engine)
        page = client.get("/")
        assert page.status_code == 200 and b"<title>" in page.data
        for asset in ("app.js", "style.css"):
            res = client.get(f"/static/{asset}")
            assert res.status_code == 200, asset
        assert client.get("/static/../engine.py").status_code == 404
        assert client.get("/static/nope.js").status_code == 404
        assert page.headers["Cache-Control"] == "no-store"


def test_status_and_labels_endpoints():
    if not HAVE_FLASK:
        return
    with engine_env() as (engine, _, _):
        client = _client(engine)
        status = client.get("/api/status").get_json()
        assert status["models"]["static"]["exists"] is False
        assert status["mirror_preview"] is True and "stable_frames" in status["settings"]
        labels = client.get("/api/labels").get_json()
        assert len(labels["inventory"]) == 100
        expanded = client.get("/api/labels/expand?spec=A-C").get_json()["labels"]
        assert [l["name"] for l in expanded] == ["A", "B", "C"]
        bad = client.get("/api/labels/expand?spec=A,bad name!")
        assert bad.status_code == 400 and "error" in bad.get_json()


def test_recognize_accepts_a_jpeg_and_rejects_garbage():
    if not HAVE_FLASK:
        return
    with engine_env() as (engine, _, _):
        client = _client(engine)
        res = client.post("/api/recognize", data=_jpeg(), content_type="image/jpeg")
        assert res.status_code == 200
        body = res.get_json()
        assert body["ready"] is False and len(body["hands"]) == 1
        for payload in (b"", b"definitely not an image"):
            bad = client.post("/api/recognize", data=payload)
            assert bad.status_code == 400 and "error" in bad.get_json()


def test_missing_hand_model_returns_503_with_a_fix():
    if not HAVE_FLASK:
        return
    from isl.landmarks import LandmarkBackendError
    from isl.web.engine import WebEngine
    from isl.config import Settings

    def broken():
        raise LandmarkBackendError("Could not start a MediaPipe hand backend.")

    client = _client(WebEngine(Settings(), landmarker_factory=broken))
    res = client.post("/api/recognize", data=_jpeg())
    body = res.get_json()
    assert res.status_code == 503 and "hand model" in body["fix"].lower()


def test_unknown_api_routes_return_json_errors():
    if not HAVE_FLASK:
        return
    with engine_env() as (engine, _, _):
        client = _client(engine)
        res = client.get("/api/nope")
        assert res.status_code == 404 and "error" in res.get_json()
        res = client.post("/api/sentence/explode")
        assert res.status_code == 404
        res = client.get("/api/recognize")                 # wrong method
        assert res.status_code == 405 and "error" in res.get_json()


def test_settings_head_and_sentence_endpoints():
    if not HAVE_FLASK:
        return
    with engine_env() as (engine, _, _):
        client = _client(engine)
        ok = client.post("/api/settings", json={"values": {"stable_frames": 6}})
        assert ok.status_code == 200 and ok.get_json()["settings"]["stable_frames"] == 6
        bad = client.post("/api/settings", json={"values": {"stable_frames": 999}})
        assert bad.status_code == 400
        assert client.get("/api/settings").get_json()["settings"]["stable_frames"] == 6
        assert client.post("/api/head", json={"mode": "static"}).get_json() == {"head": "static"}
        assert client.post("/api/head", json={"mode": "x"}).status_code == 400
        assert client.post("/api/sentence/clear").get_json()["text"] == ""


def test_full_enroll_train_recognise_over_http():
    if not HAVE_FLASK:
        return
    with engine_env() as (engine, lm, _):
        client = _client(engine)
        frame = _jpeg()

        start = client.post("/api/enroll/start", json={
            "labels": ["FIST", "OPEN"], "samples": 14, "countdown": 0,
        })
        assert start.status_code == 200 and start.get_json()["total"] == 2
        assert client.get("/api/enroll/state").get_json()["active"] is True

        state = {}
        for _ in range(3000):
            lm.pose = client.get("/api/enroll/state").get_json()["name"]
            if lm.pose not in ("FIST", "OPEN"):
                lm.pose = "OPEN"
            body = client.post("/api/enroll/frame", data=frame).get_json()
            state = body["enroll"]
            if state["finished"]:
                break
        assert state["finished"] and not state["aborted"]
        assert client.post("/api/enroll/frame", data=frame).status_code == 409   # session is over

        job = client.post("/api/train")
        assert job.status_code == 202
        done = _poll(client, job.get_json())
        assert done["status"] == "done", done
        assert client.get("/api/status").get_json()["models"]["static"]["exists"] is True

        lm.pose = "FIST"
        last = {}
        for _ in range(10):
            last = client.post("/api/recognize", data=frame).get_json()
        assert last["label"] == "FIST" and last["ready"] is True


def test_enroll_endpoints_validate_input():
    if not HAVE_FLASK:
        return
    with engine_env() as (engine, _, _):
        client = _client(engine)
        assert client.post("/api/enroll/start", json={"labels": "A-Z"}).status_code == 400
        assert client.post("/api/enroll/start", json={"labels": []}).status_code == 400
        assert client.post("/api/enroll/skip").status_code == 409
        assert client.post("/api/enroll/start", json={"labels": ["A"], "countdown": 0}).status_code == 200
        assert client.post("/api/enroll/start", json={"labels": ["B"]}).status_code == 409
        assert client.post("/api/enroll/stop").get_json()["finished"] is True
        assert client.post("/api/enroll/explode").status_code in (404, 409)


def test_multipart_upload_with_folder_paths():
    if not HAVE_FLASK:
        return
    with engine_env() as (engine, _, _):
        client = _client(engine)
        png = _png()
        files = [(io.BytesIO(png), "1.png"), (io.BytesIO(png), "2.png"), (io.BytesIO(png), "3.png")]
        res = client.post("/api/ingest", data={
            "files": files,
            "paths": ["root/A/1.png", "root/A/2.png", "root/B/3.png"],
            "mirror": "0",
        }, content_type="multipart/form-data")
        assert res.status_code == 202, res.get_json()
        done = _poll(client, res.get_json())
        assert done["status"] == "done", done
        counts = client.get("/api/data").get_json()["heads"]["static"]["per_label"]
        assert counts == {"A": 2, "B": 1}


def test_multipart_upload_with_label_field_and_zip():
    if not HAVE_FLASK:
        return
    with engine_env() as (engine, _, _):
        client = _client(engine)
        png = _png()
        res = client.post("/api/ingest", data={
            "files": [(io.BytesIO(png), "x.png"), (io.BytesIO(png), "y.png")],
            "label": "hello", "mirror": "0",
        }, content_type="multipart/form-data")
        assert _poll(client, res.get_json())["status"] == "done"
        archive = _zip_bytes({"D/1.png": png, "E/1.png": png})
        res = client.post("/api/ingest", data={
            "files": [(io.BytesIO(archive), "more.zip")], "mirror": "0",
        }, content_type="multipart/form-data")
        assert _poll(client, res.get_json())["status"] == "done"
        counts = client.get("/api/data").get_json()["heads"]["static"]["per_label"]
        assert counts == {"HELLO": 2, "D": 1, "E": 1}


def test_upload_errors_are_json():
    if not HAVE_FLASK:
        return
    with engine_env() as (engine, _, _):
        client = _client(engine)
        res = client.post("/api/ingest", data={}, content_type="multipart/form-data")
        assert res.status_code == 400 and "error" in res.get_json()
        res = client.post("/api/ingest", data={
            "files": [(io.BytesIO(b"hi"), "notes.txt")],
        }, content_type="multipart/form-data")
        assert res.status_code == 400 and "No usable files" in res.get_json()["error"]


def test_oversized_upload_is_rejected_with_a_readable_message():
    if not HAVE_FLASK:
        return
    from isl.web.server import create_app

    with engine_env() as (engine, _, _):
        app = create_app(engine)
        app.config["MAX_CONTENT_LENGTH"] = 1024
        res = app.test_client().post("/api/ingest", data={
            "files": [(io.BytesIO(b"x" * 5000), "big.png")],
        }, content_type="multipart/form-data")
        assert res.status_code == 413 and "too large" in res.get_json()["error"]


def test_data_endpoints_edit_and_export():
    if not HAVE_FLASK:
        return
    with engine_env() as (engine, lm, _):
        client = _client(engine)
        png = _png()
        res = client.post("/api/ingest", data={
            "files": [(io.BytesIO(png), f"{i}.png") for i in range(5)],
            "label": "A", "mirror": "1",
        }, content_type="multipart/form-data")
        _poll(client, res.get_json())
        overview = client.get("/api/data").get_json()
        assert overview["heads"]["static"]["per_label"]["A"] == 10
        assert overview["heads"]["static"]["per_source"]["mirror"] == 5

        assert client.post("/api/data/delete-last", json={"kind": "static", "label": "A", "n": 3}).get_json()["removed"] == 3
        assert client.post("/api/data/delete-source", json={"kind": "static", "prefix": "mirror"}).status_code == 200

        csv = client.get("/api/data/export/static")
        assert csv.status_code == 200 and "text/csv" in csv.headers["Content-Type"]
        assert csv.data.decode().startswith("label,source,f0")
        assert client.get("/api/data/export/dynamic").status_code == 404
        assert client.get("/api/data/export/sideways").status_code == 400

        assert client.post("/api/data/delete-label", json={"kind": "static", "label": "A"}).get_json()["removed"] > 0
        assert client.post("/api/data/delete-label", json={"kind": "oops", "label": "A"}).status_code == 400


def test_reset_requires_explicit_confirmation():
    if not HAVE_FLASK:
        return
    with engine_env() as (engine, _, root):
        client = _client(engine)
        png = _png()
        _poll(client, client.post("/api/ingest", data={
            "files": [(io.BytesIO(png), "1.png")], "label": "A",
        }, content_type="multipart/form-data").get_json())
        assert (root / "static.npz").exists()
        assert client.post("/api/data/reset", json={"stores": True}).status_code == 400
        assert client.post("/api/data/reset", json={"stores": True, "confirm": "yes"}).status_code == 400
        assert (root / "static.npz").exists()
        ok = client.post("/api/data/reset", json={"stores": True, "confirm": True})
        assert ok.status_code == 200 and not (root / "static.npz").exists()


def test_job_lookup_and_busy_status():
    if not HAVE_FLASK:
        return
    import threading

    with engine_env() as (engine, _, _):
        client = _client(engine)
        assert client.get("/api/jobs/doesnotexist").status_code == 404
        gate = threading.Event()
        job = engine._start_job("slow", lambda j: (gate.wait(5), {})[1]).to_dict()
        assert client.get("/api/status").get_json()["job"]["id"] == job["id"]
        assert client.post("/api/train").status_code == 409
        gate.set()
        assert _poll(client, job)["status"] == "done"
        assert client.get("/api/status").get_json()["job"] is None


def test_system_and_doctor_endpoints():
    if not HAVE_FLASK:
        return
    with engine_env() as (engine, _, _):
        client = _client(engine)
        system = client.get("/api/system").get_json()
        assert "versions" in system and system["hand_model"]["path"].endswith("hand_landmarker.task")
        doctor = client.get("/api/doctor").get_json()
        assert doctor["checks"][0]["name"] == "python" and "failures" in doctor


def test_fetch_model_failure_is_reported_as_a_job_error():
    if not HAVE_FLASK:
        return
    import isl.landmarks as landmarks_module

    original = landmarks_module.fetch_task_model

    def offline(*a, **k):
        raise OSError("network is unreachable")

    landmarks_module.fetch_task_model = offline
    try:
        with engine_env() as (engine, _, _):
            client = _client(engine)
            res = client.post("/api/system/fetch-model")
            assert res.status_code == 202
            done = _poll(client, res.get_json())
            assert done["status"] == "error" and "Download failed" in done["error"]
    finally:
        landmarks_module.fetch_task_model = original
