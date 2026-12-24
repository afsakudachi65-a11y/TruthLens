"""Real Chrome CDP verification of English, Hindi, Kannada, and Marathi Live News Feed Translation."""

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
USER_DATA_DIR = os.path.join(ROOT_DIR, "scratch", "chrome_cdp_i18n_live")


async def cdp(ws, mid: int, method: str, params: dict | None = None) -> dict:
    await ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
    while True:
        d = json.loads(await ws.recv())
        if d.get("id") == mid:
            return d


async def eval_js(ws, mid: int, expr: str):
    mid += 1
    r = await cdp(ws, mid, "Runtime.evaluate", {"expression": expr, "returnByValue": True})
    return mid, r.get("result", {}).get("result", {}).get("value")


async def click_xy(ws, mid: int, x: float, y: float) -> int:
    mid += 1
    await cdp(ws, mid, "Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1})
    mid += 1
    await cdp(ws, mid, "Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1})
    return mid


async def wait_ready(ws, mid: int, timeout: float = 45.0) -> int:
    t0 = time.time()
    while time.time() - t0 < timeout:
        mid, v = await eval_js(
            ws,
            mid,
            """(() => {
                const sw = document.querySelector('[data-testid="stStatusWidget"]');
                const stTxt = sw ? sw.innerText : '';
                const running = stTxt.includes('Running') || stTxt.includes('Stop') || !!document.querySelector('[data-testid="stSpinner"]');
                const skel = document.querySelectorAll('[data-testid="stSkeleton"]').length;
                const mainEl = document.querySelector('[data-testid="stMainBlockContainer"]');
                return { running: !!running, skel, mainLen: mainEl ? mainEl.innerText.trim().length : 0 };
            })()""",
        )
        if v and not v["running"] and v["skel"] == 0 and v["mainLen"] > 120:
            await asyncio.sleep(0.8)
            return mid
        await asyncio.sleep(0.4)
    return mid


async def snap(ws, mid: int, name: str) -> int:
    mid += 1
    s = await cdp(ws, mid, "Page.captureScreenshot", {"format": "png"})
    p = os.path.join(SCREENSHOTS_DIR, name)
    with open(p, "wb") as f:
        f.write(base64.b64decode(s["result"]["data"]))
    print(f"[SNAP] {name}: {os.path.getsize(p)} bytes", flush=True)
    return mid


async def select_sidebar_language(ws, mid: int, option_substring: str) -> tuple[int, bool]:
    # Streamlit 1.66 renders st.selectbox using react-aria-ComboBox
    mid, box = await eval_js(
        ws,
        mid,
        """(() => {
            const sb = document.querySelector('section[data-testid="stSidebar"] div[data-testid="stSelectbox"]');
            if (!sb) return null;
            const target = sb.querySelector('.react-aria-ComboBox button, .react-aria-ComboBox [role="group"], [data-baseweb="select"], input');
            if (!target) return null;
            target.scrollIntoView({block:'center'});
            const r = target.getBoundingClientRect();
            return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
        })()""",
    )
    if not box or box["x"] == 0:
        return mid, False
    mid = await click_xy(ws, mid, box["x"], box["y"])
    await asyncio.sleep(0.6)
    mid, opt_box = await eval_js(
        ws,
        mid,
        f"""(() => {{
            const opts = Array.from(document.querySelectorAll('[role="option"], [data-testid="stSelectboxVirtualDropdown"] li, .react-aria-ListBoxItem'));
            const match = opts.find(o => (o.innerText || '').includes({json.dumps(option_substring)}));
            if (!match) return null;
            const r = match.getBoundingClientRect();
            return {{ x: r.left + r.width / 2, y: r.top + r.height / 2, label: match.innerText.trim() }};
        }})()""",
    )
    if not opt_box:
        return mid, False
    mid = await click_xy(ws, mid, opt_box["x"], opt_box["y"])
    await asyncio.sleep(1.5)
    mid = await wait_ready(ws, mid, timeout=45.0)
    return mid, True


async def scroll_to_first_card(ws, mid: int) -> int:
    mid, _ = await eval_js(
        ws,
        mid,
        """(() => {
            const h5 = document.querySelector('[data-testid="stMainBlockContainer"] h5');
            if (h5) h5.scrollIntoView({block:'center'});
            return !!h5;
        })()""",
    )
    await asyncio.sleep(0.5)
    return mid


async def main():
    os.makedirs(SCREENSHOTS_DIR, exist_ok=True)
    os.makedirs(USER_DATA_DIR, exist_ok=True)
    proc = subprocess.Popen(
        [
            CHROME_EXE,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--remote-debugging-port=9243",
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
                targets = json.loads(urllib.request.urlopen("http://127.0.0.1:9243/json/list", timeout=2).read())
                if targets:
                    break
            except Exception:
                time.sleep(0.3)
        if not targets:
            raise RuntimeError("Chrome CDP failed to start")

        async with websockets.connect(targets[0]["webSocketDebuggerUrl"], max_size=50 * 1024 * 1024) as ws:
            mid = 1
            await cdp(ws, mid, "Page.enable")
            msg_id = mid + 1
            await cdp(
                ws,
                msg_id,
                "Emulation.setDeviceMetricsOverride",
                {"width": 1440, "height": 960, "deviceScaleFactor": 1, "mobile": False},
            )
            mid = msg_id

            # 1. Open Home -> Go to Latest News
            mid += 1
            await cdp(ws, mid, "Page.navigate", {"url": "http://localhost:8501/"})
            mid = await wait_ready(ws, mid, timeout=30.0)
            mid, _ = await eval_js(
                ws,
                mid,
                "Array.from(document.querySelectorAll('[data-testid=\"stSidebarNav\"] a')).find(a => a.innerText.includes('Latest News'))?.click(); true;",
            )
            await asyncio.sleep(1.5)
            mid = await wait_ready(ws, mid, timeout=40.0)

            # 2. Switch to Hindi & inspect cards + toggle Show Original
            t0 = time.perf_counter()
            mid, ok_hi = await select_sidebar_language(ws, mid, "हिन्दी")
            mid = await scroll_to_first_card(ws, mid)
            mid, hi_sample = await eval_js(
                ws,
                mid,
                """(() => {
                    const h1 = document.querySelector('h1')?.innerText;
                    const titles = Array.from(document.querySelectorAll('[data-testid="stMainBlockContainer"] h5')).slice(0, 2).map(x => x.innerText);
                    return { h1, titles, hasTranslatedBadge: document.body.innerText.includes('अनूदित') };
                })()""",
            )
            print(f"[HI] switched={ok_hi} ({time.perf_counter()-t0:.2f}s) -> {hi_sample}", flush=True)
            mid = await snap(ws, mid, "after_news_hi.png")

            # Test Original <-> Translated per-card switch on first card
            mid, orig_toggled = await eval_js(
                ws,
                mid,
                """(() => {
                    const b = Array.from(document.querySelectorAll('button')).find(x => x.innerText.includes('मूल दिखाएं'));
                    if (!b) return false;
                    b.click();
                    return true;
                })()""",
            )
            await asyncio.sleep(1.0)
            mid = await wait_ready(ws, mid)
            mid, toggled_title = await eval_js(
                ws,
                mid,
                "document.querySelector('[data-testid=\"stMainBlockContainer\"] h5')?.innerText",
            )
            print(f"[HI TOGGLE ORIGINAL] clicked={orig_toggled}, card0_title={toggled_title[:70] if toggled_title else None}", flush=True)

            # 3. Switch to Kannada
            t0 = time.perf_counter()
            mid, ok_kn = await select_sidebar_language(ws, mid, "ಕನ್ನಡ")
            mid = await scroll_to_first_card(ws, mid)
            mid, kn_sample = await eval_js(
                ws,
                mid,
                """(() => {
                    const h1 = document.querySelector('h1')?.innerText;
                    const titles = Array.from(document.querySelectorAll('[data-testid="stMainBlockContainer"] h5')).slice(0, 2).map(x => x.innerText);
                    return { h1, titles, hasTranslatedBadge: document.body.innerText.includes('ಅನುವಾದಿಸಲಾಗಿದೆ') };
                })()""",
            )
            print(f"[KN] switched={ok_kn} ({time.perf_counter()-t0:.2f}s) -> {kn_sample}", flush=True)
            mid = await snap(ws, mid, "after_news_kn.png")

            # 4. Switch to Marathi
            t0 = time.perf_counter()
            mid, ok_mr = await select_sidebar_language(ws, mid, "मराठी")
            mid = await scroll_to_first_card(ws, mid)
            mid, mr_sample = await eval_js(
                ws,
                mid,
                """(() => {
                    const h1 = document.querySelector('h1')?.innerText;
                    const titles = Array.from(document.querySelectorAll('[data-testid="stMainBlockContainer"] h5')).slice(0, 2).map(x => x.innerText);
                    return { h1, titles, hasTranslatedBadge: document.body.innerText.includes('भाषांतरित') };
                })()""",
            )
            print(f"[MR] switched={ok_mr} ({time.perf_counter()-t0:.2f}s) -> {mr_sample}", flush=True)
            mid = await snap(ws, mid, "after_news_mr.png")

            # 5. Click Analyze with TruthLens while Marathi is active -> Home handoff in Marathi!
            mid, mr_handoff_clicked = await eval_js(
                ws,
                mid,
                """(() => {
                    const b = Array.from(document.querySelectorAll('button')).find(x => x.innerText.includes('TruthLens'));
                    if (!b) return false;
                    b.scrollIntoView({block:'center'});
                    b.click();
                    return true;
                })()""",
            )
            if mr_handoff_clicked:
                for _ in range(90):
                    await asyncio.sleep(0.4)
                    mid, hv = await eval_js(
                        ws,
                        mid,
                        """(() => {
                            const sw = document.querySelector('[data-testid="stStatusWidget"]');
                            const stTxt = sw ? sw.innerText : '';
                            const running = stTxt.includes('Running') || stTxt.includes('Stop');
                            const card = document.querySelector('.fake-card, .real-card');
                            return { running, hasCard: !!card, h3: document.querySelector('h3')?.innerText };
                        })()""",
                    )
                    if hv and not hv["running"] and hv["hasCard"]:
                        break
                await asyncio.sleep(0.7)
                mid, home_mr = await eval_js(
                    ws,
                    mid,
                    """(() => {
                        const h3 = document.querySelector('h3')?.innerText;
                        const card = document.querySelector('.fake-card, .real-card');
                        if (card) card.scrollIntoView({block:'center'});
                        return { h3, card: card ? card.innerText.replace(/\\n/g, ' ') : null };
                    })()""",
                )
                print(f"[MR HANDOFF] -> {home_mr}", flush=True)
                mid = await snap(ws, mid, "after_home_mr_handoff.png")

            # 6. Restore English cleanly for user session
            mid, ok_en = await select_sidebar_language(ws, mid, "English")
            print(f"[RESET EN] {ok_en}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    asyncio.run(main())
