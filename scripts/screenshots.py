"""Capture screenshots of the running dashboard for the README (docs/images/).

    python app/server.py --port 5057 &
    python scripts/screenshots.py --url http://127.0.0.1:5057
"""
import argparse
import json
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent.parent / "docs" / "images"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:5057")
    ap.add_argument("--chrome", default=None, help="path to a Chrome binary (optional)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    runs = json.loads(urllib.request.urlopen(f"{a.url}/api/runs").read())
    hard = next((r for r in runs if r.get("eval_set") == "hard"), runs[0])

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=a.chrome) if a.chrome else p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)

        page.goto(a.url + "/")
        page.wait_for_load_state("networkidle")
        page.screenshot(path=OUT / "ui_dashboard.png")
        page.screenshot(path=OUT / "ui_dashboard_full.png", full_page=True)

        page.goto(f"{a.url}/runs/{hard['run_id']}")
        page.wait_for_load_state("networkidle")
        page.screenshot(path=OUT / "ui_run_detail.png")
        page.select_option("#flt", "miss")
        first = page.locator("details.q:visible").first
        first.locator("summary").click()
        first.scroll_into_view_if_needed()
        page.evaluate("window.scrollBy(0, -90)")
        page.screenshot(path=OUT / "ui_question_drilldown.png")

        page.goto(a.url + "/runs")
        page.wait_for_load_state("networkidle")
        page.screenshot(path=OUT / "ui_runs.png")

        page.goto(a.url + "/playground")
        page.click("#go")
        page.wait_for_selector(".answer")
        page.screenshot(path=OUT / "ui_playground.png")

        page.goto(a.url + "/evaluate")
        page.select_option("select[name=eval_set]", "hard")
        page.select_option("select[name=retriever]", "bm25")
        page.click("#go")
        page.wait_for_function("document.getElementById('stxt').textContent.includes('of')", timeout=20000)
        page.screenshot(path=OUT / "ui_evaluate_running.png")
        page.wait_for_url("**/runs/**", timeout=60000)

        page.goto(a.url + "/report")
        page.wait_for_load_state("networkidle")
        page.screenshot(path=OUT / "ui_report.png")
        browser.close()
    print("saved screenshots to", OUT)


if __name__ == "__main__":
    main()
