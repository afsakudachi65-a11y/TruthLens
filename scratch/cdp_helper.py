"""Headless Chrome CDP screenshot & verification helper for TruthLens."""

import asyncio
import base64
import json
import os
import subprocess
import sys
import time
import urllib.request

import websockets

CHROME_EXE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCREENSHOTS_DIR = os.path.join(ROOT_DIR, "reports", "screenshots")
USER_DATA_DIR = os.path.join(ROOT_DIR, "scratch", "chrome_cdp_profile")


async def cdp_call(ws, msg_id: int, method: str, params: dict | None = None) -> dict:
    payload = {"id": msg_id, "method": method, "params": params or {}}
    await ws.send(json.dumps(payload))
    while True:
        raw = await ws.recv()
        data = json.loads(raw)
        if data.get("id") == msg_id:
            return data


async def wait_streamlit_ready(ws, msg_id: int, timeout: float = 30.0) -> int:
    start = time.time()
    while time.time() - start < timeout:
        msg_id += 1
        res = await cdp_call(
            ws,
            msg_id,
            "Runtime.evaluate",
            {
                "expression": """(() => {
                    const status = document.querySelector('[data-testid="stStatusWidget"]');
                    const statusText = status ? status.innerText : '';
                    const running = statusText.includes('Running') || statusText.includes('Stop') || document.querySelector('[data-testid="stApp"] [data-testid="stSpinner"]');
                    const skeletons = document.querySelectorAll('[data-testid="stSkeleton"]').length;
                    const mainEl = document.querySelector('[data-testid="stMainBlockContainer"]');
                    const mainLen = mainEl ? mainEl.innerText.trim().length : 0;
                    return { running: !!running, skeletons, mainLen };
                })()""",
                "returnByValue": True,
            },
        )
        val = res.get("result", {}).get("result", {}).get("value", {})
        if not val.get("running") and val.get("skeletons", 1) == 0 and val.get("mainLen", 0) > 120:
            await asyncio.sleep(1.2)
            return msg_id
        await asyncio.sleep(0.4)
    return msg_id


async def capture_pages(pages_to_capture: list[tuple[str, str]], width: int = 1440, height: int = 960):
    os.makedirs(SCREENSHOTS_DIR, exist_ok=True)
    os.makedirs(USER_DATA_DIR, exist_ok=True)
    proc = subprocess.Popen(
        [
            CHROME_EXE,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--remote-debugging-port=9233",
            f"--user-data-dir={USER_DATA_DIR}",
            f"--window-size={width},{height}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        targets = None
        for _ in range(30):
            try:
                raw = urllib.request.urlopen("http://127.0.0.1:9233/json/list", timeout=2).read()
                targets = json.loads(raw)
                if targets:
                    break
            except Exception:
                time.sleep(0.3)
        if not targets:
            raise RuntimeError("Failed to connect to headless Chrome CDP on port 9233")

        ws_url = targets[0]["webSocketDebuggerUrl"]
        async with websockets.connect(ws_url, max_size=50 * 1024 * 1024) as ws:
            msg_id = 1
            await cdp_call(ws, msg_id, "Page.enable")
            msg_id += 1
            await cdp_call(
                ws,
                msg_id,
                "Emulation.setDeviceMetricsOverride",
                {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": False},
            )

            for url, out_name in pages_to_capture:
                msg_id += 1
                await cdp_call(ws, msg_id, "Page.navigate", {"url": url})
                await asyncio.sleep(1.0)
                msg_id = await wait_streamlit_ready(ws, msg_id, timeout=30.0)
                msg_id += 1
                shot = await cdp_call(ws, msg_id, "Page.captureScreenshot", {"format": "png"})
                b64 = shot.get("result", {}).get("data", "")
                out_path = os.path.join(SCREENSHOTS_DIR, out_name)
                with open(out_path, "wb") as f:
                    f.write(base64.b64decode(b64))
                print(f"Captured {out_name} ({os.path.getsize(out_path)} bytes)")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    # Usage: python scratch/cdp_helper.py url1,out1 url2,out2 [--width=1440 --height=960]
    w, h = 1440, 960
    pairs = []
    for arg in sys.argv[1:]:
        if arg.startswith("--width="):
            w = int(arg.split("=", 1)[1])
        elif arg.startswith("--height="):
            h = int(arg.split("=", 1)[1])
        elif "," in arg:
            u, o = arg.split(",", 1)
            pairs.append((u, o))
    asyncio.run(capture_pages(pairs, width=w, height=h))
