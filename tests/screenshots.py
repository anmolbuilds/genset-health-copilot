"""Capture the screenshots used in RUNBOOK.md.  pip install playwright && playwright install chromium
Run from the repo root:  python tests/screenshots.py"""
import asyncio, pathlib
from playwright.async_api import async_playwright
ROOT = pathlib.Path(__file__).resolve().parents[1]; OUT = ROOT / "docs/screenshots"; OUT.mkdir(parents=True, exist_ok=True)
URL = (ROOT / "web/index.html").as_uri()

async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(viewport={"width": 1280, "height": 860}, device_scale_factor=1)
        errs = []; pg.on("pageerror", lambda e: errs.append(str(e)))
        await pg.goto(URL); await pg.wait_for_timeout(1200); await pg.add_style_tag(content=".navbar{position:static!important}")
        await pg.screenshot(path=OUT / "01-fleet.png")
        await pg.locator("#unit").screenshot(path=OUT / "02-unit-detail.png")
        await pg.click("[data-task=diagnose]"); await pg.wait_for_timeout(300)
        await pg.locator("#copilot").screenshot(path=OUT / "03-copilot.png")
        for sec, name in [("#results", "04-results"), ("#nasa", "05-nasa-real-data"), ("#impact", "06-business-case"), ("#how", "07-how-it-works")]:
            await pg.locator(sec).screenshot(path=OUT / f"{name}.png")
        await pg.click('[data-id="DG-07"]'); await pg.wait_for_timeout(200)
        await pg.locator("#unit").screenshot(path=OUT / "09-data-quality.png")
        await pg.click('[data-id="DG-04"]'); await pg.select_option("#fmode", "lubrication"); await pg.click("#injBtn"); await pg.click("#play")
        for _ in range(42): await pg.click("#stepBtn")
        await pg.locator("#unit").screenshot(path=OUT / "08-fault-injection.png")
        await pg.click("#beBtn"); await pg.wait_for_timeout(200); await pg.screenshot(path=OUT / "10-ai-settings.png"); await pg.click("#dlgX")
        m = await b.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2)
        await m.goto(URL); await m.wait_for_timeout(1000); await m.screenshot(path=OUT / "11-mobile.png")
        print("page errors:", errs); await b.close()
asyncio.run(main())
