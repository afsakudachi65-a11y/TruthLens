"""End-to-end real-browser CDP verification and screenshot capture for TruthLens Phase 5."""

import asyncio
import base64
import json
import os
import subprocess
import time
import urllib.request

import websockets

CHROME_EXE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCREENSHOTS_DIR = os.path.join(ROOT_DIR, "reports", "screenshots")
USER_DATA_DIR = os.path.join(ROOT_DIR, "scratch", "chrome_cdp_verify")


async def cdp_call(ws, msg_id: int, method: str, params: dict | None = None) -> dict:
    payload = {"id": msg_id, "method": method, "params": params or {}}
    await ws.send(json.dumps(payload))
    while True:
        raw = await ws.recv()
        data = json.loads(raw)
        if data.get("id") == msg_id:
            return data


async def eval_js(ws, msg_id: int, expr: str):
    msg_id += 1
    res = await cdp_call(
        ws,
        msg_id,
        "Runtime.evaluate",
        {"expression": expr, "returnByValue": True, "awaitPromise": True},
    )
    return msg_id, res.get("result", {}).get("result", {}).get("value")


async def wait_ready(ws, msg_id: int, min_main_len: int = 120, timeout: float = 35.0) -> int:
    start = time.time()
    while time.time() - start < timeout:
        msg_id, val = await eval_js(
            ws,
            msg_id,
            """(() => {
                const status = document.querySelector('[data-testid="stStatusWidget"]');
                const stTxt = status ? status.innerText : '';
                const running = stTxt.includes('Running') || stTxt.includes('Stop') || !!document.querySelector('[data-testid="stSpinner"]');
                const skeletons = document.querySelectorAll('[data-testid="stSkeleton"]').length;
                const mainEl = document.querySelector('[data-testid="stMainBlockContainer"]');
                const mainLen = mainEl ? mainEl.innerText.trim().length : 0;
                return { running: !!running, skeletons, mainLen };
            })()""",
        )
        if val and not val.get("running") and val.get("skeletons", 1) == 0 and val.get("mainLen", 0) >= min_main_len:
            await asyncio.sleep(1.0)
            return msg_id
        await asyncio.sleep(0.4)
    return msg_id


async def snap(ws, msg_id: int, filename: str) -> int:
    msg_id += 1
    shot = await cdp_call(ws, msg_id, "Page.captureScreenshot", {"format": "png"})
    b64 = shot.get("result", {}).get("data", "")
    out_path = os.path.join(SCREENSHOTS_DIR, filename)
    with open(out_path, "wb") as f:
        f.write(base64.b64decode(b64))
    print(f"[SNAP] {filename}: {os.path.getsize(out_path)} bytes", flush=True)
    return msg_id


async def click_button_by_text(ws, msg_id: int, substr: str) -> tuple[int, bool]:
    js = f"""(() => {{
        const btns = Array.from(document.querySelectorAll('button'));
        const target = btns.find(b => (b.innerText || '').includes({json.dumps(substr)}));
        if (!target) return false;
        target.scrollIntoView({{ block: 'center' }});
        target.click();
        return true;
    }})()"""
    return await eval_js(ws, msg_id, js)


async def main():
    os.makedirs(SCREENSHOTS_DIR, exist_ok=True)
    os.makedirs(USER_DATA_DIR, exist_ok=True)
    proc = subprocess.Popen(
        [
            CHROME_EXE,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--remote-debugging-port=9235",
            f"--user-data-dir={USER_DATA_DIR}",
            "--window-size=1440,960",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        targets = None
        for _ in range(30):
            try:
                targets = json.loads(urllib.request.urlopen("http://127.0.0.1:9235/json/list", timeout=2).read())
                if targets:
                    break
            except Exception:
                time.sleep(0.3)
        if not targets:
            raise RuntimeError("Could not connect to Chrome CDP")

        async with websockets.connect(targets[0]["webSocketDebuggerUrl"], max_size=50 * 1024 * 1024) as ws:
            msg_id = 1
            await cdp_call(ws, msg_id, "Page.enable")
            msg_id += 1
            await cdp_call(
                ws,
                msg_id,
                "Emulation.setDeviceMetricsOverride",
                {"width": 1440, "height": 960, "deviceScaleFactor": 1, "mobile": False},
            )

            # 1. Static / Dashboard Pages
            for path, shot_name in [
                ("", "after_home.png"),
                ("Dataset_Analytics", "after_analytics.png"),
                ("Model_Evaluation", "after_evaluation.png"),
                ("About", "after_about.png"),
                ("Latest_News", "after_latest_news.png"),
            ]:
                msg_id += 1
                await cdp_call(ws, msg_id, "Page.navigate", {"url": f"http://localhost:8501/{path}"})
                await asyncio.sleep(1.0)
                msg_id = await wait_ready(ws, msg_id, timeout=40.0)
                msg_id = await snap(ws, msg_id, shot_name)

            # 2. Test Latest News -> Category Filter ("Sports") & Analyze with TruthLens automatic handoff
            msg_id, card_count = await eval_js(
                ws,
                msg_id,
                """document.querySelectorAll('button').length""",
            )
            # Scroll down to show rendered news cards clearly
            msg_id, _ = await eval_js(ws, msg_id, "window.scrollTo(0, 880); true;")
            await asyncio.sleep(0.5)
            msg_id = await snap(ws, msg_id, "after_latest_news_cards.png")

            msg_id, clicked_handoff = await click_button_by_text(ws, msg_id, "Analyze with TruthLens")
            print(f"[TEST] Latest News buttons={card_count}, clicked_handoff={clicked_handoff}", flush=True)
            if clicked_handoff:
                # Wait up to 45s for navigation away from Latest_News to Home and extraction/prediction completion
                start_nav = time.time()
                while time.time() - start_nav < 45.0:
                    msg_id, cur_url = await eval_js(ws, msg_id, "window.location.href")
                    if "Latest_News" not in (cur_url or ""):
                        break
                    await asyncio.sleep(0.5)
                msg_id = await wait_ready(ws, msg_id, timeout=45.0)
                msg_id, cur_url = await eval_js(ws, msg_id, "window.location.href")
                msg_id, has_result = await eval_js(
                    ws,
                    msg_id,
                    """(() => {
                        const t = document.body.innerText;
                        const activeCard = document.querySelector('.fake-card, .real-card');
                        if (activeCard) activeCard.scrollIntoView({ block: 'center' });
                        return {
                            hasFakeOrReal: t.includes('REAL') || t.includes('FAKE'),
                            hasExtErr: t.includes('Extraction Failed'),
                            hasActiveTitle: t.includes('Active News') || !!activeCard,
                        };
                    })()""",
                )
                await asyncio.sleep(0.5)
                print(f"[TEST] Handoff -> url={cur_url}, status={has_result}", flush=True)
                msg_id = await snap(ws, msg_id, "after_handoff_prediction.png")

            # 3. Direct Text Analysis on Home (Sample Fake -> Analyze News -> LIME)
            msg_id += 1
            await cdp_call(ws, msg_id, "Page.navigate", {"url": "http://localhost:8501/"})
            await asyncio.sleep(1.0)
            msg_id = await wait_ready(ws, msg_id, timeout=30.0)

            msg_id, c1 = await click_button_by_text(ws, msg_id, "Load Sample Fake News")
            await asyncio.sleep(1.0)
            msg_id = await wait_ready(ws, msg_id, timeout=20.0)
            msg_id, c2 = await click_button_by_text(ws, msg_id, "Analyze News")
            await asyncio.sleep(1.5)
            msg_id = await wait_ready(ws, msg_id, timeout=45.0)
            msg_id, pred_check = await eval_js(
                ws,
                msg_id,
                """(() => {
                    const card = document.querySelector('.fake-card, .real-card');
                    const imgs = document.querySelectorAll('[data-testid="stImage"] img, [data-testid="stPyplot"] img').length;
                    if (card) card.scrollIntoView({ block: 'start' });
                    return {
                        cardText: card ? card.innerText.slice(0, 120) : null,
                        probBar: !!document.querySelector('.tl-prob-container'),
                        images: imgs,
                    };
                })()""",
            )
            await asyncio.sleep(0.6)
            print(f"[TEST] Direct text sample fake={c1}, analyze={c2}, result={pred_check}", flush=True)
            msg_id = await snap(ws, msg_id, "after_prediction_fake.png")

            # 3B. Scroll to LIME chart and capture LIME chart view
            msg_id, _ = await eval_js(
                ws,
                msg_id,
                """(() => {
                    const img = document.querySelector('[data-testid="stImage"] img, [data-testid="stPyplot"] img');
                    if (img) img.scrollIntoView({ block: 'center' });
                    return !!img;
                })()""",
            )
            await asyncio.sleep(0.5)
            msg_id = await snap(ws, msg_id, "after_lime_chart.png")

            # 3C. Switch Language to Hindi in Sidebar & Verify
            msg_id, lang_opened = await eval_js(
                ws,
                msg_id,
                """(() => {
                    const sel = document.querySelector('section[data-testid="stSidebar"] div[data-testid="stSelectbox"] input');
                    if (!sel) return false;
                    sel.click();
                    return true;
                })()""",
            )
            await asyncio.sleep(0.5)
            msg_id, hi_picked = await eval_js(
                ws,
                msg_id,
                """(() => {
                    const opts = Array.from(document.querySelectorAll('[role="option"]'));
                    const hi = opts.find(o => (o.innerText || '').includes('हिन्दी'));
                    if (!hi) return false;
                    hi.click();
                    return true;
                })()""",
            )
            if hi_picked:
                await asyncio.sleep(1.5)
                msg_id = await wait_ready(ws, msg_id, timeout=30.0)
                msg_id, _ = await eval_js(ws, msg_id, "window.scrollTo(0, 0); true;")
                await asyncio.sleep(0.4)
                msg_id, hi_check = await eval_js(ws, msg_id, "document.querySelector('h1') ? document.querySelector('h1').innerText : ''")
                print(f"[TEST] Hindi switch={hi_picked}, h1={hi_check}", flush=True)
                msg_id = await snap(ws, msg_id, "after_hindi_ui.png")
                # Switch back to English cleanly
                await eval_js(ws, msg_id, "document.querySelector('section[data-testid=\"stSidebar\"] div[data-testid=\"stSelectbox\"] input')?.click(); true;")
                await asyncio.sleep(0.4)
                await eval_js(ws, msg_id + 1, "Array.from(document.querySelectorAll('[role=\"option\"]')).find(o => (o.innerText||'').includes('English'))?.click(); true;")
                msg_id += 2
                await asyncio.sleep(1.0)
                msg_id = await wait_ready(ws, msg_id, timeout=20.0)

            # 4. Mobile Responsive Check (390x844)
            msg_id += 1
            await cdp_call(
                ws,
                msg_id,
                "Emulation.setDeviceMetricsOverride",
                {"width": 390, "height": 844, "deviceScaleFactor": 2, "mobile": True},
            )
            msg_id += 1
            await cdp_call(ws, msg_id, "Page.navigate", {"url": "http://localhost:8501/"})
            await asyncio.sleep(1.0)
            msg_id = await wait_ready(ws, msg_id, timeout=30.0)
            msg_id, overflow_px = await eval_js(
                ws,
                msg_id,
                "document.documentElement.scrollWidth - document.documentElement.clientWidth",
            )
            print(f"[TEST] Mobile 390px horizontal overflow px = {overflow_px}", flush=True)
            msg_id = await snap(ws, msg_id, "after_mobile_home.png")

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    asyncio.run(main())
