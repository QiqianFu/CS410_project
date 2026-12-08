"""Scripted walkthrough of the LinuxLens web UI and search service for the tutorial video.

Opens a browser window and performs the demonstration on a fixed timeline, so a narration
recorded against these timings lines up with the screen. Start the software first (`./run.sh --service`),
then run this through `demo.sh`. The window waits on a "ready" page; press Space in it to begin.

Usage: demo.sh [intro|ui|service|all|team] [--ui URL] [--api URL] [--delay SECONDS]
"""
import argparse
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from playwright.sync_api import Error as PlaywrightError, sync_playwright

HERE = Path(__file__).resolve().parent
READY = (HERE / "ready.html").as_uri()
SLIDES = (HERE / "slides.html").as_uri()
RESULTS_SLIDE = SLIDES + "#6"
LAYOUT_WIDTH = 1463  # CSS pixels the pages are laid out at; wider windows are zoomed to match
UI_SECONDS = 115
INTRO_SECONDS = 42
TEAM_SECONDS = 55

FIT = "document.documentElement.style.zoom = Math.max(1, innerWidth / %d).toFixed(3)" % LAYOUT_WIDTH
# Streamlit's developer-facing pop-up is not part of the application.
HIDE_STREAMLIT_PROMPTS = '[data-testid="stSkillsNudgeAnchor"] { display: none !important; }'
PRETTY_JSON = """
const pre = document.querySelector('pre');
pre.textContent = JSON.stringify(JSON.parse(pre.textContent), null, 2);
pre.style.cssText = 'white-space:pre-wrap;word-break:break-word;font-size:15px;line-height:1.35;margin:0';
document.querySelectorAll('body > :not(pre)').forEach(e => e.style.display = 'none');
document.body.style.margin = '16px 24px';
"""


class Timeline:
    """Runs steps at fixed offsets from a start time, so delays do not accumulate."""

    def __init__(self, speed: float = 1.0):
        self.speed = speed
        self.start = time.monotonic()

    def at(self, seconds: float) -> None:
        remaining = self.start + seconds / self.speed - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)


def search(page, query: str, speed: float) -> None:
    box = page.get_by_label("Describe your problem")
    box.click()
    box.press("ControlOrMeta+a")
    box.type(query, delay=45 / speed)
    box.press("Enter")


def scroll(page, pixels: int, speed: float) -> None:
    page.mouse.move(700, 450)
    for _ in range(12):
        page.mouse.wheel(0, pixels / 12)
        time.sleep(0.06 / speed)


def clip_ui(page, ui_url: str, tl: Timeline, offset: float = 0.0, shots=None) -> None:
    """Clip 2: empty UI, three queries, single mode and the results slider (1 min 55 s)."""
    speed = tl.speed
    tl.at(offset)
    page.goto(ui_url)
    page.evaluate(FIT)
    page.add_style_tag(content=HIDE_STREAMLIT_PROMPTS)
    page.get_by_label("Describe your problem").wait_for()

    tl.at(offset + 15.4)   # results on screen at 0:18
    search(page, "how to find which process is using a port", speed)
    tl.at(offset + 30); shots and shots(page, "ui_query1")
    tl.at(offset + 42)
    scroll(page, 520, speed)
    tl.at(offset + 47)
    scroll(page, -900, speed)

    tl.at(offset + 49.5)   # results on screen at 0:52
    search(page, "How to find reason a notebook wakes up?", speed)
    tl.at(offset + 70); shots and shots(page, "ui_query2")

    modes = page.get_by_role("radiogroup")
    tl.at(offset + 86)
    modes.get_by_text("bm25", exact=True).click()
    tl.at(offset + 91)     # slider reaches 20 at 1:32
    slider = page.get_by_role("slider")
    slider.focus()
    for _ in range(10):
        slider.press("ArrowRight")
        time.sleep(0.08 / speed)
    tl.at(offset + 95); shots and shots(page, "ui_bm25_only")

    tl.at(offset + 97.2)   # results on screen at 1:40
    modes.get_by_text("Compare all three", exact=True).click()
    search(page, "Write failed: Broken pipe", speed)
    tl.at(offset + 110); shots and shots(page, "ui_query3")
    tl.at(offset + UI_SECONDS)


def clip_service(page, api_url: str, tl: Timeline, offset: float = 0.0, shots=None) -> None:
    """Clip 3: API documentation, a JSON response and the results page (1 min 23 s)."""
    tl.at(offset)
    page.goto(f"{api_url}/docs")
    page.evaluate(FIT)
    tl.at(offset + 8); shots and shots(page, "service_docs")

    tl.at(offset + 16)
    page.goto(f"{api_url}/search?q=mount+usb+drive&mode=hybrid&k=3")
    page.evaluate(PRETTY_JSON)
    page.evaluate(FIT)
    tl.at(offset + 22); shots and shots(page, "service_json")

    tl.at(offset + 27)
    page.goto(RESULTS_SLIDE)
    tl.at(offset + 40); shots and shots(page, "results")
    tl.at(offset + 83)


def clip_intro(page, tl: Timeline, shots=None) -> None:
    """Opening clip: title slide, then the project overview (42 s)."""
    tl.at(0)
    page.goto(SLIDES + "#1")
    tl.at(5); shots and shots(page, "intro_title")
    tl.at(12)
    page.goto(SLIDES + "#2")
    tl.at(20); shots and shots(page, "intro_overview")
    tl.at(INTRO_SECONDS)


def clip_team(page, tl: Timeline, shots=None) -> None:
    """Closing clip: how the work was divided (55 s)."""
    tl.at(0)
    page.goto(SLIDES + "#7")
    tl.at(10); shots and shots(page, "team")
    tl.at(TEAM_SECONDS)


def wait_for_start(page) -> None:
    """Block until Space or Enter is pressed on the ready page; survive reloads of that page."""
    while True:
        try:
            page.evaluate("new Promise(done => addEventListener('keydown', "
                          "e => { if (e.code === 'Space' || e.code === 'Enter') done(); }))")
            return
        except PlaywrightError as e:
            if "Execution context was destroyed" not in str(e):
                raise
            page.wait_for_load_state()
            if not page.url.startswith(READY):
                page.goto(READY)


def check_running(clip: str, ui_url: str, api_url: str) -> None:
    """Stop with a clear message if the software the demo drives is not running."""
    targets = []
    if clip in ("intro", "team"):
        return  # slides only
    if clip in ("ui", "all"):
        targets.append(("web UI", ui_url))
    if clip in ("service", "all"):
        targets.append(("search service", f"{api_url}/health"))
    down = []
    for name, url in targets:
        try:
            urllib.request.urlopen(url, timeout=5)
        except (urllib.error.URLError, OSError):
            down.append(f"{name} ({url})")
    if down:
        sys.exit("Cannot reach the " + " and the ".join(down) + ".\n"
                 "Start LinuxLens first in another terminal and leave it running:  ./run.sh --service")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("clip", nargs="?", default="all", choices=["intro", "ui", "service", "all", "team"])
    parser.add_argument("--ui", default="http://localhost:8501", help="web UI address")
    parser.add_argument("--api", default="http://localhost:8000", help="search service address")
    parser.add_argument("--delay", type=float, help="start after this many seconds instead of waiting for Space")
    parser.add_argument("--speed", type=float, default=1.0, help="time multiplier, for testing the script")
    parser.add_argument("--headless", action="store_true", help="no window, for testing the script")
    parser.add_argument("--shots", help="directory for test screenshots")
    args = parser.parse_args()

    def shots(page, name):
        Path(args.shots).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(Path(args.shots) / f"{name}.png"))

    check_running(args.clip, args.ui, args.api)
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="chrome", headless=args.headless,
            chromium_sandbox=True,  # otherwise Chrome shows a "--no-sandbox" warning bar
            ignore_default_args=["--enable-automation"],
            args=["--start-maximized", "--disable-infobars", "--no-first-run", "--no-default-browser-check"],
        )
        context = browser.new_context(
            **({"viewport": {"width": 2560, "height": 1266}} if args.headless else {"no_viewport": True})
        )
        page = context.new_page()
        page.goto(READY)
        if args.delay is not None:
            time.sleep(args.delay)
        else:
            print("Browser is on the ready page. Start recording, click the page, then press Space.")
            wait_for_start(page)

        tl = Timeline(args.speed)
        take = shots if args.shots else None
        if args.clip == "intro":
            clip_intro(page, tl, take)
        if args.clip == "team":
            clip_team(page, tl, take)
        if args.clip in ("ui", "all"):
            clip_ui(page, args.ui, tl, 0.0, take)
        if args.clip in ("service", "all"):
            clip_service(page, args.api, tl, UI_SECONDS if args.clip == "all" else 0.0, take)
        page.goto(READY + "#done")
        time.sleep(4 / args.speed)
        browser.close()


if __name__ == "__main__":
    main()
