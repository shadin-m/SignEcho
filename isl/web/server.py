"""Flask server for the browser frontend.

Run it with ``python -m isl web``. Everything interesting lives in
:class:`isl.web.engine.WebEngine`; this module only maps HTTP onto it.
"""

from __future__ import annotations

import atexit
import threading
import webbrowser
from pathlib import Path

from .engine import EngineError, WebEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 700 * 1024 * 1024


def _flag(value, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def create_app(engine: WebEngine | None = None):
    try:
        from flask import Flask, jsonify, request, send_file, send_from_directory
        from werkzeug.exceptions import HTTPException
    except ImportError as exc:  # pragma: no cover - exercised only without flask
        raise RuntimeError(
            "The web frontend needs Flask.\n  pip install flask\n"
            "(or: pip install -r requirements.txt)"
        ) from exc

    engine = engine or WebEngine()
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    app.json.sort_keys = False
    app.extensions["isl_engine"] = engine

    # -- errors -----------------------------------------------------------

    @app.errorhandler(EngineError)
    def engine_error(exc: EngineError):
        body = {"error": exc.message}
        if exc.fix:
            body["fix"] = exc.fix
        return jsonify(body), exc.status

    @app.errorhandler(HTTPException)
    def http_error(exc: HTTPException):
        if request.path.startswith("/api/"):
            message = exc.description or exc.name
            if exc.code == 413:
                message = "That upload is too large (limit 700 MB). Split it into smaller zips."
            return jsonify({"error": message}), exc.code
        return exc

    @app.errorhandler(Exception)
    def unexpected(exc: Exception):
        app.logger.exception("unhandled error")
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500

    @app.after_request
    def no_cache(response):
        response.headers["Cache-Control"] = "no-store"
        return response

    def body_json() -> dict:
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else {}

    # -- pages ------------------------------------------------------------

    @app.get("/")
    def index():
        return send_from_directory(STATIC_DIR, "index.html")

    @app.get("/static/<path:filename>")
    def assets(filename: str):
        return send_from_directory(STATIC_DIR, filename)

    # -- status & labels --------------------------------------------------

    @app.get("/api/status")
    def status():
        return jsonify(engine.status())

    @app.get("/api/labels")
    def labels():
        return jsonify(engine.labels())

    @app.get("/api/labels/expand")
    def labels_expand():
        return jsonify({"labels": engine.expand_spec(request.args.get("spec", ""))})

    # -- live recognition -------------------------------------------------

    @app.post("/api/recognize")
    def recognize():
        frame = engine.decode(request.get_data())
        return jsonify(engine.recognize(frame))

    @app.post("/api/sentence/<action>")
    def sentence(action: str):
        return jsonify(engine.sentence_action(action))

    @app.post("/api/head")
    def head():
        return jsonify(engine.set_head(str(body_json().get("mode", ""))))

    @app.route("/api/settings", methods=["GET", "POST"])
    def settings():
        if request.method == "GET":
            return jsonify({"settings": engine.tunables()})
        data = body_json()
        return jsonify(engine.update_settings(data.get("values") or {}, save=bool(data.get("save"))))

    # -- enrollment -------------------------------------------------------

    @app.post("/api/enroll/start")
    def enroll_start():
        data = body_json()
        labels = data.get("labels")
        if not isinstance(labels, list):
            raise EngineError("labels must be a list of sign names")
        state = engine.enroll_start(
            labels,
            kinds=data.get("kinds") if isinstance(data.get("kinds"), dict) else None,
            samples=data.get("samples", 40),
            takes=data.get("takes", 8),
            replace=bool(data.get("replace", False)),
            countdown=data.get("countdown", 3.0),
            mirror=data.get("mirror") if isinstance(data.get("mirror"), bool) else None,
        )
        return jsonify(state)

    @app.post("/api/enroll/frame")
    def enroll_frame():
        frame = engine.decode(request.get_data())
        return jsonify(engine.enroll_frame(frame))

    @app.get("/api/enroll/state")
    def enroll_state():
        return jsonify(engine.enroll_state())

    @app.post("/api/enroll/<action>")
    def enroll_control(action: str):
        return jsonify(engine.enroll_control(action))

    # -- upload / train ---------------------------------------------------

    @app.post("/api/ingest")
    def ingest():
        files = [f for f in request.files.getlist("files") if f and f.filename]
        paths = request.form.getlist("paths")
        entries = []
        for i, f in enumerate(files):
            name = paths[i] if i < len(paths) and paths[i] else f.filename
            entries.append((name, f.save))
        job = engine.start_ingest(
            entries,
            label=request.form.get("label") or None,
            replace=_flag(request.form.get("replace")),
            mirror=_flag(request.form.get("mirror"), default=True),
            train_after=_flag(request.form.get("train")),
        )
        return jsonify(job), 202

    @app.post("/api/train")
    def train():
        return jsonify(engine.start_train()), 202

    @app.get("/api/jobs/<job_id>")
    def job(job_id: str):
        return jsonify(engine.job(job_id))

    # -- data manager -----------------------------------------------------

    @app.get("/api/data")
    def data():
        return jsonify(engine.data())

    @app.post("/api/data/delete-label")
    def delete_label():
        b = body_json()
        return jsonify(engine.delete_label(str(b.get("kind", "")), str(b.get("label", ""))))

    @app.post("/api/data/delete-last")
    def delete_last():
        b = body_json()
        return jsonify(engine.delete_last(str(b.get("kind", "")), str(b.get("label", "")), b.get("n", 10)))

    @app.post("/api/data/delete-source")
    def delete_source():
        b = body_json()
        return jsonify(engine.delete_source(str(b.get("kind", "")), str(b.get("prefix", ""))))

    @app.post("/api/data/reset")
    def reset():
        b = body_json()
        if b.get("confirm") is not True:
            raise EngineError("reset needs confirmation")
        return jsonify(engine.reset(bool(b.get("stores")), bool(b.get("models"))))

    @app.get("/api/data/export/<kind>")
    def export(kind: str):
        path = engine.export_csv(kind)
        return send_file(path, as_attachment=True, download_name=f"isl_{kind}_samples.csv",
                         mimetype="text/csv")

    # -- system -----------------------------------------------------------

    @app.get("/api/doctor")
    def doctor():
        return jsonify(engine.doctor())

    @app.get("/api/system")
    def system():
        return jsonify(engine.system())

    @app.post("/api/system/fetch-model")
    def fetch_model():
        return jsonify(engine.start_fetch_model()), 202

    atexit.register(engine.close)
    return app


def run(host: str = "127.0.0.1", port: int = 5000, open_browser: bool = True) -> None:
    app = create_app()
    url = f"http://{host if host not in ('0.0.0.0', '') else '127.0.0.1'}:{port}"
    print(f"ISL web app running at {url}")
    print("Press Ctrl+C to stop.\n")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    # threaded: the page polls jobs while frames stream; the engine has its own lock.
    app.run(host=host, port=port, threaded=True, debug=False, use_reloader=False)
