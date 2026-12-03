#!/usr/bin/env python3
"""End-to-end browser test of the web app (optional; needs Playwright + Chromium).

    pip install playwright && playwright install chromium
    python tests/e2e_browser.py [--shots DIR]

Starts the real Flask app on a free port with a *stub* hand detector (so no
MediaPipe model download is needed), then drives the real page in headless
Chromium with a fake camera: live view, browser enrollment, training,
recognition, upload, data editing and the system checks. Not collected by
``run_tests.py`` because it needs a browser.
"""

from __future__ import annotations

import argparse
import io
import sys
import tempfile
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

import isl.train as train_module  # noqa: E402
import isl.web.enrollment as enrollment_module  # noqa: E402
from conftest import pose_frame  # noqa: E402
from isl.config import Settings  # noqa: E402
from isl.landmarks import FrameObservation  # noqa: E402
from isl.web.engine import Paths, WebEngine  # noqa: E402
from isl.web.server import create_app  # noqa: E402

# Which synthetic pose a sign "looks like" while it is being recorded.
POSE_FOR = {"A": "FIST", "B": "OPEN", "HELLO": "POINT"}


class BrowserStub:
    """Pretends to be MediaPipe: the pose follows the sign being enrolled."""

    def __init__(self) -> None:
        self.engine: WebEngine | None = None
        self.pose = "OPEN"
        self.hands = True
        self.calls = 0
        self.backend = "stub"

    def detect(self, frame, timestamp_ms: int = 0) -> FrameObservation:
        self.calls += 1
        if not self.hands:
            return FrameObservation.empty(timestamp_ms / 1000.0)
        pose = self.pose
        enroll = self.engine._enroll if self.engine else None
        if enroll is not None and enroll.active:
            pose = POSE_FOR.get(enroll.item.name, "PEACE")
        return pose_frame(pose, seed=self.calls, two_handed=True)

    def close(self) -> None:
        pass


def png_bytes() -> bytes:
    import cv2

    ok, buf = cv2.imencode(".png", np.full((24, 32, 3), 120, dtype=np.uint8))
    assert ok
    return buf.tobytes()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shots", default="", help="save a screenshot of every tab here")
    args = parser.parse_args()
    shots = Path(args.shots) if args.shots else None
    if shots:
        shots.mkdir(parents=True, exist_ok=True)

    from playwright.sync_api import sync_playwright
    from werkzeug.serving import make_server

    old_report = train_module.REPORT_DIR
    old_done, old_gap = enrollment_module.DONE_SECONDS, enrollment_module.GAP_SECONDS
    enrollment_module.DONE_SECONDS = 0.1
    enrollment_module.GAP_SECONDS = 0.1

    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        print(("  ok    " if condition else "  FAIL  ") + message)
        if not condition:
            failures.append(message)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        train_module.REPORT_DIR = root / "reports"
        settings = Settings()
        settings.mlp_max_iter = 120
        settings.stable_frames = 3
        settings.static_confidence = 0.55
        settings.commit_cooldown_s = 0.0
        stub = BrowserStub()
        engine = WebEngine(
            settings,
            paths=Paths(
                static_store=root / "static.npz", dynamic_store=root / "dynamic.npz",
                static_model=root / "static.joblib", dynamic_model=root / "dynamic.joblib",
                meta=root / "meta.json", export_dir=root / "exports", report_dir=root / "reports",
            ),
            landmarker_factory=lambda: stub,
            ingest_landmarker_factory=lambda: stub,
        )
        stub.engine = engine
        server = make_server("127.0.0.1", 0, create_app(engine), threaded=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"server: {url}")

        console_errors: list[str] = []
        with sync_playwright() as pw:
            browser = pw.chromium.launch(args=[
                "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
            ])
            ctx = browser.new_context(permissions=["camera"], viewport={"width": 1360, "height": 900})
            page = ctx.new_page()
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: console_errors.append(f"pageerror: {e}"))
            page.on("dialog", lambda d: d.accept())

            def shot(name: str) -> None:
                if shots:
                    page.screenshot(path=str(shots / f"{name}.png"), full_page=True)

            # ---------------------------------------------------------- boot
            print("boot")
            page.goto(url)
            page.wait_for_selector("#chipStatic")
            check(page.title() == "ISL Sign Recognition", "page title")
            check(page.locator(".tab-btn").count() == 6, "six tabs")
            page.wait_for_function("document.querySelector('#chipStatic').textContent.includes('not trained')")
            check(True, "status chips show 'not trained'")
            check(page.locator("#tuneBox input[type=range]").count() == 6, "tuning sliders built")
            shot("01-live-idle")

            # ---------------------------------------------------------- live, no model
            print("live (no model yet)")
            page.click("#liveStart")
            page.wait_for_function("!document.querySelector('#livePill').classList.contains('hidden')", timeout=15000)
            check("hand" in page.inner_text("#livePill"), "hand detected pill: " + page.inner_text("#livePill"))
            page.wait_for_function("!document.querySelector('#liveHint').classList.contains('hidden')")
            check("No trained model" in page.inner_text("#liveHint"), "no-model hint is shown")
            check(page.evaluate("document.querySelector('#liveOverlay').width") > 0, "overlay canvas sized")
            drawn = page.evaluate("""() => {
                const c = document.querySelector('#liveOverlay');
                const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                for (let i = 3; i < d.length; i += 4) if (d[i] > 0) return true;
                return false; }""")
            check(drawn, "landmarks are drawn on the overlay")
            check("frames/s" in page.inner_text("#liveStats"), "fps/latency readout: " + page.inner_text("#liveStats"))
            shot("02-live-running")
            page.click("#liveStop")

            # ---------------------------------------------------------- enroll
            print("enroll")
            page.click(".tab-btn[data-tab=enroll]")
            page.wait_for_selector("#enrollSetup:not(.hidden)")
            check(page.is_disabled("#enrollStart"), "start disabled until something is selected")
            page.fill("#specInput", "A,B")
            page.click("#specAdd")
            page.wait_for_function("document.querySelectorAll('#selectedList .sel-chip').length === 2")
            page.fill("#customName", "wave!")
            page.click("#customAdd")
            page.wait_for_function("document.querySelectorAll('.toast.bad').length >= 1")
            check(page.locator("#selectedList .sel-chip").count() == 2, "invalid custom name rejected")
            page.click("text=Rest pose")
            page.wait_for_function("document.querySelectorAll('#selectedList .sel-chip').length === 3")
            check(not page.is_disabled("#enrollStart"), "start enabled")
            page.fill("#optSamples", "12")
            page.fill("#optCountdown", "0")
            shot("03-enroll-setup")
            page.click("#enrollStart")
            page.wait_for_selector("#enrollSession:not(.hidden)")
            page.wait_for_function("document.querySelector('#enrollTitle').textContent.includes('of 3')")
            check(True, "session started: " + page.inner_text("#enrollTitle"))
            shot("04-enroll-recording")
            page.wait_for_selector("#enrollSummary:not(.hidden)", timeout=60000)
            summary = page.inner_text("#enrollSummary")
            check("Recording finished" in summary, "recording finished")
            check("A" in summary and "B" in summary and "REST POSE" in summary, "summary lists the signs")
            shot("05-enroll-summary")

            # ---------------------------------------------------------- train
            print("train")
            page.click("#enrollSummary >> text=Train now")
            page.wait_for_selector("#trainResults .result-card", timeout=90000)
            page.wait_for_function("document.querySelector('#trainStatus').textContent.includes('Finished')", timeout=90000)
            body = page.inner_text("#trainResults")
            check("static head" in body.lower() and "trained" in body.lower(), "static head trained")
            check("accuracy on held-out samples" in body, "accuracy card is shown")
            check(page.locator("#trainResults table tbody tr").count() >= 3, "per-sign table rows")
            shot("06-train")
            page.wait_for_function("document.querySelector('#chipStatic').className.includes('ok')")
            check(True, "chip turns green after training: " + page.inner_text("#chipStatic"))

            # ---------------------------------------------------------- live with a model
            print("live (with model)")
            page.click(".tab-btn[data-tab=live]")
            stub.pose = "FIST"   # looks like A
            page.click("#liveStart")
            page.wait_for_function("document.querySelector('#sentence').textContent.includes('A')", timeout=30000)
            check(True, "sentence shows A: " + repr(page.inner_text("#sentence")))
            check(page.inner_text("#predLabel").strip() == "A", "current sign is A: " + page.inner_text("#predLabel"))
            check(page.locator("#topList li").count() >= 1, "top predictions listed")
            check(page.locator("#liveHint.hidden").count() == 1, "no-model hint is gone")
            shot("07-live-recognising")

            stub.pose = "OPEN"   # looks like B
            page.wait_for_function("document.querySelector('#sentence').textContent.includes('AB')", timeout=30000)
            check(True, "sentence shows AB: " + repr(page.inner_text("#sentence")))
            page.click("#btnBackspace")
            page.wait_for_function("document.querySelector('#sentence').textContent.trim() === 'A'", timeout=10000)
            check(True, "backspace removes the last letter")
            page.click("#btnClear")
            page.wait_for_function("document.querySelector('#sentence').textContent === ''", timeout=10000)
            check(True, "clear empties the sentence")

            page.click("#headSeg button[data-head=dynamic]")
            page.wait_for_function("document.querySelector('#headSeg button[data-head=dynamic]').classList.contains('on')")
            check(True, "head mode switch")
            page.click("#headSeg button[data-head=auto]")

            page.evaluate("""() => { const r = document.querySelector('#tune-stable_frames'); r.value = 7;
                                    r.dispatchEvent(new Event('input', {bubbles: true})); }""")
            page.wait_for_timeout(700)
            check(engine.settings.stable_frames == 7, f"tuning slider reaches the server (stable_frames={engine.settings.stable_frames})")
            engine.update_settings({"stable_frames": 3})

            stub.hands = False
            page.wait_for_function("document.querySelector('#livePill').textContent.includes('No hands')", timeout=10000)
            check(page.inner_text("#predLabel").strip() == "\u2014", "no hands -> dash")
            stub.hands = True
            page.click("#liveStop")

            # ---------------------------------------------------------- upload
            print("upload")
            page.click(".tab-btn[data-tab=upload]")
            png = png_bytes()
            page.set_input_files("#inFiles", [
                {"name": "one.png", "mimeType": "image/png", "buffer": png},
                {"name": "two.png", "mimeType": "image/png", "buffer": png},
                {"name": "notes.txt", "mimeType": "text/plain", "buffer": b"x"},
            ])
            page.wait_for_function("document.querySelector('#uploadSummary').textContent.includes('no sign')")
            check(page.is_disabled("#upStart"), "upload disabled while files have no sign")
            page.fill("#uploadLabel", "c")
            page.wait_for_function("!document.querySelector('#upStart').disabled")
            check("2 images" in page.inner_text("#uploadSummary").lower(), "summary counts images: " + page.inner_text("#uploadSummary").replace("\n", " | "))
            page.uncheck("#upTrain")
            shot("08-upload-ready")
            page.click("#upStart")
            page.wait_for_selector("#upResult:not(.hidden)", timeout=60000)
            result = page.inner_text("#upResult")
            check("import result" in result.lower() and "samples added" in result.lower(), "import result card")
            check("C" in result, "result lists sign C")
            shot("09-upload-result")

            # ---------------------------------------------------------- data
            print("data")
            page.click(".tab-btn[data-tab=data]")
            page.wait_for_selector("#dataHeads .card table", timeout=15000)
            data_text = page.inner_text("#dataHeads")
            check("Static head" in data_text and "Dynamic head" in data_text, "both heads shown")
            check(page.locator("#coverage .tile").count() >= 100, "coverage grid lists the whole inventory")
            check(page.locator("#coverage .tile.ok, #coverage .tile.thin").count() >= 3, "recorded signs are coloured")
            shot("10-data")
            before = engine.data()["heads"]["static"]["total"]
            page.locator("#dataHeads .card").first.locator("button:has-text('\u221210')").first.click()
            page.wait_for_function("document.querySelectorAll('.toast.ok').length >= 1")
            after = engine.data()["heads"]["static"]["total"]
            check(after < before, f"'-10' removed samples ({before} -> {after})")
            with page.expect_download() as dl:
                page.locator("#dataHeads .card").first.locator("button:has-text('Export CSV')").click()
            check(dl.value.suggested_filename == "isl_static_samples.csv", "CSV download: " + dl.value.suggested_filename)
            page.locator("#coverage .tile", has_text="HELLO").first.click()
            page.click(".tab-btn[data-tab=enroll]")
            page.wait_for_selector("#selectedList .sel-chip.dynamic")
            check(True, "clicking a coverage tile adds that sign (movement) to Enroll")

            # ---------------------------------------------------------- guard rails
            print("guard rails")

            def wait_until(fn, seconds: float = 6.0) -> bool:
                import time

                end_at = time.time() + seconds
                while time.time() < end_at:
                    if fn():
                        return True
                    time.sleep(0.1)
                return False

            # leaving the Enroll tab mid-recording must end the session, keeping progress
            page.click(".tab-btn[data-tab=enroll]")
            page.click("#enrollStart")
            page.wait_for_selector("#enrollSession:not(.hidden)")
            check(engine.enroll_state().get("active") is True, "a recording session is running on the server")
            page.click(".tab-btn[data-tab=data]")
            check(wait_until(lambda: not engine.enroll_state().get("active")), "leaving the Enroll tab ends the session")
            page.wait_for_function("document.querySelector('#toasts').textContent.includes('Recording stopped')")
            check(True, "...and tells the user")
            page.wait_for_selector("#dataHeads .card table")
            engine.delete_label("static", "A")        # data edits are allowed again straight away
            check(True, "data edits are not blocked afterwards")

            # a session orphaned by a closed tab is cleaned up on the next page load
            engine.enroll_start(["A"], countdown=0.0)
            page.reload()
            page.wait_for_selector("#chipStatic")
            check(wait_until(lambda: not engine.enroll_state().get("active")), "an orphaned session is closed on page load")

            # ---------------------------------------------------------- train tab, saved view
            page.click(".tab-btn[data-tab=train]")
            page.wait_for_selector("#trainResults .result-card")
            shot("11-train-after")

            # ---------------------------------------------------------- system
            print("system")
            page.click(".tab-btn[data-tab=system]")
            page.click("#sysRun")
            page.wait_for_selector("#sysChecks .check-item", timeout=30000)
            check("python" in page.inner_text("#sysChecks"), "environment checks listed")
            page.click("#camTest")
            page.wait_for_function("document.querySelector('#camResult').textContent.includes('camera works')", timeout=15000)
            check("Resolution" in page.inner_text("#camResult"), "camera test: " + page.inner_text("#camResult").replace("\n", " | ")[:90])
            page.wait_for_function("document.querySelector('#sysInfo').textContent.includes('Python')")
            shot("12-system")

            # ---------------------------------------------------------- danger zone
            page.click(".tab-btn[data-tab=data]")
            page.wait_for_selector("#dataHeads .card")
            page.click("#resetAll")
            page.wait_for_function("document.querySelector('#dataHeads').textContent.includes('No samples yet')", timeout=15000)
            check(engine.data()["heads"]["static"]["total"] == 0, "reset deletes everything")
            page.wait_for_function("document.querySelector('#chipStatic').className.includes('warn')")
            check(True, "chips go back to 'not trained'")

            real_errors = [e for e in console_errors if "favicon" not in e.lower()]
            check(not real_errors, "no console errors" + (": " + "; ".join(real_errors[:3]) if real_errors else ""))
            browser.close()

        server.shutdown()
        engine.close()

    train_module.REPORT_DIR = old_report
    enrollment_module.DONE_SECONDS, enrollment_module.GAP_SECONDS = old_done, old_gap

    print()
    if failures:
        print(f"{len(failures)} check(s) failed:")
        for f in failures:
            print("  -", f)
        return 1
    print("all browser checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
