"""Take the README screenshots of the running app.

Needs the API and the UI running, and Playwright (not in requirements.txt):
    .\\.venv\\Scripts\\python.exe -m pip install -r requirements-dev.txt
    .\\.venv\\Scripts\\python.exe -m scripts.take_screenshots
    .\\.venv\\Scripts\\python.exe -m scripts.take_screenshots --browser chrome

Uses an installed Edge or Chrome, so no browser download is needed.
Images are written to docs/images/. Each answer takes about 30 s on CPU.
"""

from __future__ import annotations

import argparse
import sys

from app.client import ApiError, DocuMindClient
from src.config import PROJECT_ROOT, settings
from src.generation.llm import OllamaLLM

OUT_DIR = PROJECT_ROOT / "docs" / "images"
DEFAULT_UI_URL = "http://127.0.0.1:8501"

ANSWER_QUESTION = "How many days per week can I work remotely?"
FILTERED_QUESTION = "How quickly must a lost laptop be reported?"
ABSTAIN_QUESTION = "What is the company pension plan?"
# not one of the questions above, so their timings are not from the prompt cache
WARMUP_QUESTION = "What is the meal allowance for business trips?"


def ask(page, ui_url: str, question: str, only: str | None = None, timeout_s: int = 300) -> None:
    page.goto(ui_url)
    page.get_by_text("chunks", exact=False).first.wait_for(timeout=60_000)
    box = page.get_by_label("Question")
    box.fill(question)
    if only:
        page.get_by_role("combobox", name="Only search these documents (optional)").click()
        page.get_by_role("option", name=only).click()
        page.keyboard.press("Escape")
    page.get_by_role("button", name="Ask").click()
    page.get_by_text("Passages shown to the model").wait_for(timeout=timeout_s * 1000)
    page.wait_for_timeout(500)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--browser", choices=["msedge", "chrome"], default="msedge")
    parser.add_argument("--ui-url", default=DEFAULT_UI_URL)
    args = parser.parse_args(argv)

    try:
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Playwright is not installed: .\\.venv\\Scripts\\python.exe -m pip install -r requirements-dev.txt")
        return 1

    # clear Ollama's prompt cache, then load the model with an unrelated question,
    # so the timings in the screenshots are typical
    print("Unloading the LLM and warming up...", flush=True)
    OllamaLLM.from_settings().unload()
    try:
        DocuMindClient(settings.api_url).ask(WARMUP_QUESTION)
    except ApiError as exc:
        print(f"[FAIL] warm-up question: {exc.detail}")
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel=args.browser)
        except PlaywrightError as exc:
            print(f"[FAIL] could not start {args.browser}: {exc}")
            return 1
        page = browser.new_page(viewport={"width": 1400, "height": 1100}, device_scale_factor=1)

        try:
            print(f"API docs ({settings.api_url}/docs)")
            page.goto(f"{settings.api_url}/docs")
            page.get_by_text("POST").first.wait_for(timeout=30_000)
            page.screenshot(path=OUT_DIR / "api_docs.png")

            print(f"Answer: {ANSWER_QUESTION}")
            ask(page, args.ui_url, ANSWER_QUESTION)
            page.screenshot(path=OUT_DIR / "ui_answer.png")
            page.get_by_text("Passages shown to the model").click()
            page.wait_for_timeout(800)
            page.screenshot(path=OUT_DIR / "ui_passages.png", full_page=True)

            print(f"Filtered: {FILTERED_QUESTION}")
            ask(page, args.ui_url, FILTERED_QUESTION, only="it_security_policy.pdf")
            page.screenshot(path=OUT_DIR / "ui_filtered.png")

            print(f"Abstention: {ABSTAIN_QUESTION}")
            ask(page, args.ui_url, ABSTAIN_QUESTION)
            page.screenshot(path=OUT_DIR / "ui_abstain.png")
        except PlaywrightError as exc:
            print(f"[FAIL] {exc}\nAre the API ({settings.api_url}) and the UI ({args.ui_url}) running?")
            return 1
        finally:
            browser.close()

    for f in sorted(OUT_DIR.glob("*.png")):
        print(f"  {f.relative_to(PROJECT_ROOT)}  {f.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
