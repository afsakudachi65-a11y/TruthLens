"""Final comprehensive end-to-end Chrome CDP Functional QA suite for TruthLens."""

import asyncio
import base64
import json
import os
import re
import subprocess
import time
import urllib.request

import websockets

CHROME_EXE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCREENSHOTS_DIR = os.path.join(ROOT_DIR, "reports", "screenshots")
USER_DATA_DIR = os.path.join(ROOT_DIR, "scratch", "chrome_cdp_final_qa")
SAMPLE_OCR_IMG = os.path.join(SCREENSHOTS_DIR, "sample_news_image.png")

RESULTS: list[dict] = []


def record(name: str, passed: bool, detail: str = ""):
    RESULTS.append({"test": name, "passed": passed, "detail": detail})
    tag = "PASS" if passed else "FAIL"
    print(f"[{tag}] {name}: {detail}", flush=True)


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
        if v and not v["running"] and v["skel"] == 0 and v["mainLen"] > 80:
            await asyncio.sleep(0.8)
            return mid
        await asyncio.sleep(0.35)
    return mid


async def snap(ws, mid: int, name: str) -> int:
    mid += 1
    s = await cdp(ws, mid, "Page.captureScreenshot", {"format": "png"})
    p = os.path.join(SCREENSHOTS_DIR, name)
    with open(p, "wb") as f:
        f.write(base64.b64decode(s["result"]["data"]))
    return mid


async def click_sidebar_page(ws, mid: int, label_sub: str) -> tuple[int, bool]:
    mid, ok = await eval_js(
        ws,
        mid,
        f"""(() => {{
            const a = Array.from(document.querySelectorAll('[data-testid="stSidebarNav"] a')).find(x => (x.innerText || '').includes({json.dumps(label_sub)}));
            if (!a) return false;
            a.click();
            return true;
        }})()""",
    )
    await asyncio.sleep(1.2)
    mid = await wait_ready(ws, mid)
    return mid, bool(ok)


async def click_btn(ws, mid: int, substr: str, index: int = 0) -> tuple[int, bool]:
    mid, found = await eval_js(
        ws,
        mid,
        f"""(() => {{
            const btns = Array.from(document.querySelectorAll('button')).filter(b => (b.innerText || '').includes({json.dumps(substr)}) && !b.disabled);
            const b = btns[{index}];
            if (!b) return false;
            b.scrollIntoView({{block:'center'}});
            return true;
        }})()""",
    )
    if not found:
        return mid, False
    await asyncio.sleep(0.3)
    mid, box = await eval_js(
        ws,
        mid,
        f"""(() => {{
            const btns = Array.from(document.querySelectorAll('button')).filter(b => (b.innerText || '').includes({json.dumps(substr)}) && !b.disabled);
            const b = btns[{index}];
            if (!b) return null;
            const r = b.getBoundingClientRect();
            return {{ x: r.left + r.width/2, y: r.top + r.height/2 }};
        }})()""",
    )
    if not box or box["x"] == 0:
        return mid, False
    mid = await click_xy(ws, mid, box["x"], box["y"])
    await asyncio.sleep(1.0)
    mid = await wait_ready(ws, mid)
    return mid, True


async def click_tab(ws, mid: int, substr: str) -> tuple[int, bool]:
    mid, found = await eval_js(
        ws,
        mid,
        f"""(() => {{
            const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
            const t = tabs.find(x => (x.innerText || '').includes({json.dumps(substr)}));
            if (!t) return false;
            t.scrollIntoView({{block:'center'}});
            return true;
        }})()""",
    )
    if not found:
        return mid, False
    await asyncio.sleep(0.3)
    mid, box = await eval_js(
        ws,
        mid,
        f"""(() => {{
            const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
            const t = tabs.find(x => (x.innerText || '').includes({json.dumps(substr)}));
            if (!t) return null;
            const r = t.getBoundingClientRect();
            return {{ x: r.left + r.width/2, y: r.top + r.height/2 }};
        }})()""",
    )
    if not box or box["x"] == 0:
        return mid, False
    mid = await click_xy(ws, mid, box["x"], box["y"])
    await asyncio.sleep(0.8)
    mid = await wait_ready(ws, mid)
    return mid, True


async def select_combo_by_label(ws, mid: int, container_css: str, option_substr: str) -> tuple[int, bool]:
    mid, found = await eval_js(
        ws,
        mid,
        f"""(() => {{
            const sb = document.querySelector({json.dumps(container_css)});
            if (!sb) return false;
            const target = sb.querySelector('button[aria-label="Open"]') || sb.querySelector('.react-aria-ComboBox button') || sb.querySelector('[data-baseweb="select"]') || sb.querySelector('input');
            if (!target) return false;
            target.scrollIntoView({{block:'center'}});
            return true;
        }})()""",
    )
    if not found:
        return mid, False
    await asyncio.sleep(0.35)
    mid, box = await eval_js(
        ws,
        mid,
        f"""(() => {{
            const sb = document.querySelector({json.dumps(container_css)});
            if (!sb) return null;
            const target = sb.querySelector('button[aria-label="Open"]') || sb.querySelector('.react-aria-ComboBox button') || sb.querySelector('[data-baseweb="select"]') || sb.querySelector('input');
            if (!target) return null;
            const r = target.getBoundingClientRect();
            return {{ x: r.left + r.width/2, y: r.top + r.height/2 }};
        }})()""",
    )
    if not box or box["x"] == 0:
        return mid, False
    mid = await click_xy(ws, mid, box["x"], box["y"])
    await asyncio.sleep(0.6)
    mid, opt = await eval_js(
        ws,
        mid,
        f"""(() => {{
            const opts = Array.from(document.querySelectorAll('[role="option"], [data-testid="stSelectboxVirtualDropdown"] li, .react-aria-ListBoxItem'));
            const match = opts.find(o => (o.innerText || '').includes({json.dumps(option_substr)}));
            if (!match) return null;
            const r = match.getBoundingClientRect();
            return {{ x: r.left + r.width/2, y: r.top + r.height/2 }};
        }})()""",
    )
    if not opt:
        return mid, False
    mid = await click_xy(ws, mid, opt["x"], opt["y"])
    await asyncio.sleep(1.2)
    mid = await wait_ready(ws, mid)
    return mid, True


async def select_main_selectbox(ws, mid: int, box_index: int, option_substr: str) -> tuple[int, bool]:
    mid, found = await eval_js(
        ws,
        mid,
        f"""(() => {{
            const boxes = Array.from(document.querySelectorAll('[data-testid="stMainBlockContainer"] div[data-testid="stSelectbox"]'));
            const sb = boxes[{box_index}];
            if (!sb) return false;
            const target = sb.querySelector('button[aria-label="Open"]') || sb.querySelector('.react-aria-ComboBox button') || sb.querySelector('[data-baseweb="select"]') || sb.querySelector('input');
            if (!target) return false;
            target.scrollIntoView({{block:'center'}});
            return true;
        }})()""",
    )
    if not found:
        return mid, False
    await asyncio.sleep(0.35)
    mid, box = await eval_js(
        ws,
        mid,
        f"""(() => {{
            const boxes = Array.from(document.querySelectorAll('[data-testid="stMainBlockContainer"] div[data-testid="stSelectbox"]'));
            const sb = boxes[{box_index}];
            if (!sb) return null;
            const target = sb.querySelector('button[aria-label="Open"]') || sb.querySelector('.react-aria-ComboBox button') || sb.querySelector('[data-baseweb="select"]') || sb.querySelector('input');
            if (!target) return null;
            const r = target.getBoundingClientRect();
            return {{ x: r.left + r.width/2, y: r.top + r.height/2 }};
        }})()""",
    )
    if not box or box["x"] == 0:
        return mid, False
    mid = await click_xy(ws, mid, box["x"], box["y"])
    await asyncio.sleep(0.6)
    mid, opt = await eval_js(
        ws,
        mid,
        f"""(() => {{
            const opts = Array.from(document.querySelectorAll('[role="option"], [data-testid="stSelectboxVirtualDropdown"] li, .react-aria-ListBoxItem'));
            const match = opts.find(o => (o.innerText || '').includes({json.dumps(option_substr)}));
            if (!match) return null;
            const r = match.getBoundingClientRect();
            return {{ x: r.left + r.width/2, y: r.top + r.height/2 }};
        }})()""",
    )
    if not opt:
        return mid, False
    mid = await click_xy(ws, mid, opt["x"], opt["y"])
    await asyncio.sleep(1.2)
    mid = await wait_ready(ws, mid)
    return mid, True


async def main():
    os.makedirs(SCREENSHOTS_DIR, exist_ok=True)
    os.makedirs(USER_DATA_DIR, exist_ok=True)
    proc = subprocess.Popen(
        [
            CHROME_EXE,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--remote-debugging-port=9245",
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
                targets = json.loads(urllib.request.urlopen("http://127.0.0.1:9245/json/list", timeout=2).read())
                if targets:
                    break
            except Exception:
                time.sleep(0.3)
        if not targets:
            raise RuntimeError("Chrome CDP failed to connect")

        async with websockets.connect(targets[0]["webSocketDebuggerUrl"], max_size=50 * 1024 * 1024) as ws:
            mid = 1
            await cdp(ws, mid, "Page.enable")
            mid += 1
            await cdp(ws, mid, "DOM.enable")
            mid += 1
            await cdp(ws, mid, "Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 960, "deviceScaleFactor": 1, "mobile": False})

            # ---------------------------------------------------------
            # 1. ALL-PAGE NAVIGATION & ZERO EXCEPTIONS
            # ---------------------------------------------------------
            mid += 1
            await cdp(ws, mid, "Page.navigate", {"url": "http://localhost:8501/"})
            mid = await wait_ready(ws, mid)

            for nav_lbl, expected_h1, shot in [
                ("Dataset Analytics", "Dataset Analytics", "qa_analytics.png"),
                ("Model Evaluation", "Model Evaluation", "qa_evaluation.png"),
                ("About TruthLens", "About TruthLens", None),
                ("Methodology", "Methodology", "qa_methodology.png"),
                ("System Limitations", "Limitations", None),
                ("Latest News Feed", "News Feed", None),
                ("Home", "Headlines", "qa_home_hero.png"),
            ]:
                mid, nav_clicked = await click_sidebar_page(ws, mid, nav_lbl)
                mid, page_info = await eval_js(
                    ws,
                    mid,
                    """(() => {
                        const h1 = document.querySelector('h1')?.innerText || '';
                        const exc = document.querySelectorAll('[data-testid="stException"]').length;
                        const imgs = document.querySelectorAll('[data-testid="stMainBlockContainer"] img, svg').length;
                        return { h1, exc, imgs };
                    })()""",
                )
                ok_nav = nav_clicked and page_info["exc"] == 0 and expected_h1.lower() in page_info["h1"].lower()
                record(f"Nav -> {nav_lbl}", ok_nav, f"h1={page_info['h1']!r}, exceptions={page_info['exc']}, visualNodes={page_info['imgs']}")
                if shot:
                    mid = await snap(ws, mid, shot)

            # ---------------------------------------------------------
            # 2. DIRECT TEXT ANALYSIS + PROBABILITIES + LIME (REAL & FAKE)
            # ---------------------------------------------------------
            mid, _ = await click_btn(ws, mid, "Load Sample Real News")
            await asyncio.sleep(0.6)
            mid, _ = await click_btn(ws, mid, "Analyze News")
            for _ in range(30):
                await asyncio.sleep(0.35)
                mid, has_c = await eval_js(ws, mid, "!!document.querySelector('.real-card, .fake-card')")
                if has_c:
                    break
            await asyncio.sleep(0.5)
            mid, real_res = await eval_js(
                ws,
                mid,
                """(() => {
                    const card = document.querySelector('.real-card, .fake-card');
                    const probTxt = document.querySelector('.tl-prob-header')?.innerText || '';
                    const imgs = document.querySelectorAll('[data-testid="stImage"] img, [data-testid="stPyplot"] img').length;
                    if (card) card.scrollIntoView({block:'center'});
                    return { card: card ? card.innerText.replace(/\\n/g, ' ') : '', probTxt, imgs, has500: document.body.innerText.includes('500') };
                })()""",
            )
            mid = await snap(ws, mid, "qa_direct_real_lime.png")
            record(
                "Direct Text (Sample Real + LIME)",
                "REAL" in real_res["card"] and real_res["imgs"] >= 1 and real_res["has500"],
                f"{real_res['card'][:60]} | {real_res['probTxt'].replace(chr(10), ' ')} | imgs={real_res['imgs']}",
            )

            mid, _ = await click_btn(ws, mid, "Load Sample Fake News")
            mid, _ = await click_btn(ws, mid, "Analyze News")
            mid, fake_res = await eval_js(
                ws,
                mid,
                """(() => {
                    const card = document.querySelector('.real-card, .fake-card');
                    const probTxt = document.querySelector('.tl-prob-header')?.innerText || '';
                    return { card: card ? card.innerText.replace(/\\n/g, ' ') : '', probTxt };
                })()""",
            )
            record(
                "Direct Text (Sample Fake)",
                "FAKE" in fake_res["card"],
                f"{fake_res['card'][:60]} | {fake_res['probTxt'].replace(chr(10), ' ')}",
            )

            # Verify Evidence Discovery & Fact Checking on "Person X has won Bigg Boss."
            mid, _ = await eval_js(
                ws,
                mid,
                """(() => {
                    const ta = document.querySelector('[data-testid="stMainBlockContainer"] div[data-testid="stTextArea"] textarea');
                    if (!ta) return false;
                    ta.focus();
                    const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;
                    setter.call(ta, 'Person X has won Bigg Boss.');
                    ta.dispatchEvent(new Event('input', { bubbles: true }));
                    ta.dispatchEvent(new Event('change', { bubbles: true }));
                    ta.blur();
                    return true;
                })()""",
            )
            await asyncio.sleep(0.8)
            mid, _ = await click_btn(ws, mid, "Analyze News")
            await asyncio.sleep(1.0)
            mid = await wait_ready(ws, mid)
            mid, ev_btn_ok = await click_btn(ws, mid, "Discover Real News & Verify Evidence")
            await asyncio.sleep(2.5)
            mid = await wait_ready(ws, mid, timeout=50.0)
            mid, ev_res = await eval_js(
                ws,
                mid,
                """(() => {
                    const txt = document.body.innerText || '';
                    const h3s = Array.from(document.querySelectorAll('h3')).map(x => x.innerText);
                    const evIdx = h3s.findIndex(x => x.includes('Conflicting') || x.includes('Insufficient') || x.includes('Multiple') || x.includes('Official') || x.includes('No Matching'));
                    if (evIdx >= 0) document.querySelectorAll('h3')[evIdx].scrollIntoView({block:'start'});
                    const srcLinks = Array.from(document.querySelectorAll('a')).filter(a => (a.innerText || '').includes('Read Source')).length;
                    return {
                        hasReported: txt.includes('What Is Actually Reported?'),
                        hasComparison: txt.includes('Evidence Comparison'),
                        hasStatus: evIdx >= 0,
                        statusText: evIdx >= 0 ? h3s[evIdx] : '',
                        srcLinks,
                    };
                })()""",
            )
            mid = await snap(ws, mid, "qa_evidence_discovery.png")
            record(
                "Evidence Discovery (Bigg Boss Claim)",
                ev_btn_ok and ev_res["hasReported"] and ev_res["hasComparison"] and ev_res["hasStatus"] and ev_res["srcLinks"] >= 1,
                f"status={ev_res['statusText']!r}, links={ev_res['srcLinks']}, comp={ev_res['hasComparison']}",
            )
            mid, _ = await click_btn(ws, mid, "Clear Input")

            # ---------------------------------------------------------
            # 3. OCR IMAGE ANALYSIS
            # ---------------------------------------------------------
            mid, ocr_tab_ok = await click_tab(ws, mid, "News Screenshot")
            mid += 1
            doc = await cdp(ws, mid, "DOM.getDocument", {"depth": -1})
            mid += 1
            inp_node = await cdp(
                ws,
                mid,
                "DOM.querySelector",
                {"nodeId": doc["result"]["root"]["nodeId"], "selector": 'input[type="file"]'},
            )
            file_node_id = inp_node.get("result", {}).get("nodeId", 0)
            ocr_ok = False
            ocr_detail = f"tab={ocr_tab_ok}, fileNode={file_node_id}"
            if file_node_id and os.path.exists(SAMPLE_OCR_IMG):
                mid += 1
                await cdp(ws, mid, "DOM.setFileInputFiles", {"nodeId": file_node_id, "files": [SAMPLE_OCR_IMG]})
                await asyncio.sleep(1.5)
                mid = await wait_ready(ws, mid)
                mid, ext_clicked = await click_btn(ws, mid, "Extract Text from Image")
                await asyncio.sleep(1.5)
                mid = await wait_ready(ws, mid)
                mid, anal_clicked = await click_btn(ws, mid, "Analyze Extracted Text")
                await asyncio.sleep(1.5)
                mid = await wait_ready(ws, mid)
                mid, ocr_res = await eval_js(
                    ws,
                    mid,
                    """(() => {
                        const card = document.querySelector('.real-card, .fake-card');
                        if (card) card.scrollIntoView({block:'center'});
                        return {
                            hasISRO: document.body.innerText.includes('ISRO') || document.body.innerText.includes('Sriharikota'),
                            card: card ? card.innerText.replace(/\\n/g, ' ') : ''
                        };
                    })()""",
                )
                ocr_ok = ext_clicked and anal_clicked and bool(ocr_res["card"])
                ocr_detail = f"hasISRO={ocr_res['hasISRO']}, card={ocr_res['card'][:75]}"
                mid = await snap(ws, mid, "qa_ocr_analysis.png")
            record("OCR Image Upload -> Extract -> Analyze", ocr_ok, ocr_detail)

            # ---------------------------------------------------------
            # 4. MANUAL URL EXTRACTION ANALYSIS (Using reliable public Hindu link from RSS)
            # ---------------------------------------------------------
            # First grab a live Hindu URL from Latest News so we test manual URL tab too
            mid, _ = await click_sidebar_page(ws, mid, "Latest News Feed")
            mid, first_url = await eval_js(
                ws,
                mid,
                """(() => {
                    const links = Array.from(document.querySelectorAll('a')).filter(x => (x.innerText || '').includes('Read Original'));
                    const a = links.find(x => /thehindu|indianexpress|bbc\\.|theguardian|aljazeera|npr\\./.test(x.href)) || links[0];
                    return a ? a.href : '';
                })()""",
            )
            mid, _ = await click_sidebar_page(ws, mid, "Home")
            mid, url_tab_ok = await click_tab(ws, mid, "News Article URL")
            url_ok = False
            url_detail = f"tab={url_tab_ok}, url={first_url}"
            if url_tab_ok and first_url:
                mid, typed = await eval_js(
                    ws,
                    mid,
                    f"""(() => {{
                        const inp = document.querySelector('[data-testid="stMainBlockContainer"] div[data-testid="stTextInput"] input');
                        if (!inp) return false;
                        inp.focus();
                        const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
                        setter.call(inp, {json.dumps(first_url)});
                        inp.dispatchEvent(new Event('input', {{ bubbles: true }}));
                        inp.dispatchEvent(new Event('change', {{ bubbles: true }}));
                        inp.dispatchEvent(new KeyboardEvent('keydown', {{ key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true }}));
                        inp.blur();
                        return true;
                    }})()""",
                )
                await asyncio.sleep(1.0)
                mid = await wait_ready(ws, mid)
                mid, f_btn = await click_btn(ws, mid, "Fetch")
                await asyncio.sleep(2.0)
                mid = await wait_ready(ws, mid)
                mid, a_btn = await click_btn(ws, mid, "Analyze Extracted Article")
                await asyncio.sleep(2.0)
                mid = await wait_ready(ws, mid)
                mid, u_res = await eval_js(
                    ws,
                    mid,
                    """(() => {
                        const card = document.querySelector('.real-card, .fake-card');
                        if (card) card.scrollIntoView({block:'center'});
                        return { typed: true, card: card ? card.innerText.replace(/\\n/g, ' ') : '' };
                    })()""",
                )
                mid = await snap(ws, mid, "qa_url_analysis.png")
                url_ok = typed and f_btn and a_btn and bool(u_res["card"])
                url_detail = f"fetched={f_btn}, analyzed={a_btn}, card={u_res['card'][:75]}"
            record("Manual URL Extraction -> Predict", url_ok, url_detail)

            # ---------------------------------------------------------
            # 5. LATEST NEWS: FILTERS, TRENDING, BOOKMARKS, HISTORY & AUTOMATIC HANDOFF
            # ---------------------------------------------------------
            mid, _ = await click_sidebar_page(ws, mid, "Latest News Feed")
            mid, baseline_cnt = await eval_js(ws, mid, "document.body.innerText.match(/(\\d+) articles loaded/)?.[1] || '0'")

            # 5A. Category Filter = Sports (index 1 in main selectboxes: 0=Region, 1=Category, 2=Publisher, 3=FeedLang, 4=Date)
            mid, sp_ok = await select_main_selectbox(ws, mid, 1, "Sports")
            mid, sp_cnt = await eval_js(ws, mid, "document.body.innerText.match(/(\\d+) articles loaded/)?.[1] || '0'")
            mid = await snap(ws, mid, "qa_filter_sports.png")
            record("Filter Category = Sports", sp_ok and int(sp_cnt) < int(baseline_cnt), f"{baseline_cnt} -> {sp_cnt} sports articles")

            # 5B. Date Filter = Yesterday (while Sports or All; clear first then Yesterday)
            mid, _ = await click_btn(ws, mid, "Clear All Filters")
            mid, y_ok = await select_main_selectbox(ws, mid, 4, "Yesterday")
            mid, y_info = await eval_js(ws, mid, "({ cnt: document.body.innerText.match(/(\\d+) articles loaded/)?.[1] || '0', badge: document.body.innerText.includes('Published Yesterday') })")
            mid = await snap(ws, mid, "qa_filter_yesterday.png")
            record("Filter Date = Yesterday", y_ok and y_info["badge"], f"Yesterday articles={y_info['cnt']}, badge={y_info['badge']}")

            mid, _ = await click_btn(ws, mid, "Clear All Filters")

            # 5C. Trending Topic click & clear
            mid, tr_clicked = await eval_js(
                ws,
                mid,
                """(() => {
                    const b = Array.from(document.querySelectorAll('button')).find(x => (x.innerText || '').trim().startsWith('#'));
                    if (!b) return null;
                    b.scrollIntoView({block:'center'});
                    b.click();
                    return b.innerText.trim();
                })()""",
            )
            await asyncio.sleep(1.0)
            mid = await wait_ready(ws, mid)
            mid, tr_cnt = await eval_js(ws, mid, "document.body.innerText.match(/(\\d+) articles loaded/)?.[1] || '0'")
            record("Trending Topic Filter", bool(tr_clicked) and int(tr_cnt) < int(baseline_cnt), f"topic={tr_clicked} -> {tr_cnt} articles")
            mid, _ = await click_btn(ws, mid, "Clear Topic")

            # 5D. Bookmarks: Save -> Verify Saved News Tab -> Remove
            mid, save_box = await eval_js(
                ws,
                mid,
                """(() => {
                    const b = Array.from(document.querySelectorAll('button')).find(x => {
                        const t = (x.innerText || '').trim();
                        return t.endsWith('Save') && !t.includes('Saved') && !x.disabled;
                    });
                    if (!b) return null;
                    b.scrollIntoView({block:'center'});
                    return true;
                })()""",
            )
            save_ok = False
            if save_box:
                await asyncio.sleep(0.3)
                mid, sbox = await eval_js(
                    ws,
                    mid,
                    """(() => {
                        const b = Array.from(document.querySelectorAll('button')).find(x => {
                            const t = (x.innerText || '').trim();
                            return t.endsWith('Save') && !t.includes('Saved') && !x.disabled;
                        });
                        if (!b) return null;
                        const r = b.getBoundingClientRect();
                        return { x: r.left + r.width/2, y: r.top + r.height/2 };
                    })()""",
                )
                if sbox and sbox["x"] > 0:
                    mid = await click_xy(ws, mid, sbox["x"], sbox["y"])
                    await asyncio.sleep(1.0)
                    mid = await wait_ready(ws, mid)
                    save_ok = True
            mid, bm_tab_ok = await click_tab(ws, mid, "Saved News")
            mid, bm_cnt = await eval_js(ws, mid, "document.body.innerText.includes('Total Bookmarked Articles') ? 'SAVED_OK' : 'MISSING'")
            mid = await snap(ws, mid, "qa_bookmarks_tab.png")
            mid, _ = await click_btn(ws, mid, "Remove", index=0)
            record("Bookmarks Save / View / Remove", save_ok and bm_tab_ok and bm_cnt == "SAVED_OK", f"save={save_ok}, tab={bm_tab_ok}, state={bm_cnt}")

            # 5E. Analysis History tab
            mid, hist_tab_ok = await click_tab(ws, mid, "Analysis History")
            mid, hist_present = await eval_js(ws, mid, "document.body.innerText.includes('Total Analyses Recorded')")
            mid = await snap(ws, mid, "qa_history_tab.png")
            record("Analysis History Tab", hist_tab_ok and bool(hist_present), f"tab={hist_tab_ok}, recorded={hist_present}")

            # 5F. Automatic Latest News -> Home Handoff #1 & #2 WITHOUT Copy-Paste
            mid, _ = await click_tab(ws, mid, "Live Feed")
            mid, _ = await click_btn(ws, mid, "Clear All Filters")
            mid, _ = await select_main_selectbox(ws, mid, 2, "The Hindu")
            mid, h1_click = await click_btn(ws, mid, "Analyze with TruthLens", index=0)
            for _ in range(90):
                await asyncio.sleep(0.35)
                mid, hv = await eval_js(ws, mid, "({ h1: document.querySelector('h1')?.innerText || '', card: document.querySelector('.real-card, .fake-card')?.innerText || '', running: (document.querySelector('[data-testid=\"stStatusWidget\"]')?.innerText || '').includes('Running') })")
                if "Headlines" in hv["h1"] and not hv["running"] and hv["card"]:
                    break
            await asyncio.sleep(0.6)
            mid, h1_res = await eval_js(
                ws,
                mid,
                """(() => {
                    const card = document.querySelector('.real-card, .fake-card');
                    if (card) card.scrollIntoView({block:'center'});
                    return {
                        title: document.querySelector('[data-testid="stMainBlockContainer"] h3')?.innerText || '',
                        card: card ? card.innerText.replace(/\\n/g, ' ') : '',
                        imgs: document.querySelectorAll('[data-testid="stImage"] img, [data-testid="stPyplot"] img').length
                    };
                })()""",
            )
            mid = await snap(ws, mid, "qa_auto_handoff_1.png")
            record("Auto Handoff #1 (Latest News -> Home)", h1_click and bool(h1_res["card"]) and h1_res["imgs"] >= 1, f"{h1_res['card'][:60]} | imgs={h1_res['imgs']}")

            # Back to Latest News & click 2nd card (The Hindu)
            mid, _ = await click_btn(ws, mid, "Live Feed")
            mid, h2_click = await click_btn(ws, mid, "Analyze with TruthLens", index=1)
            for _ in range(90):
                await asyncio.sleep(0.35)
                mid, hv2 = await eval_js(ws, mid, "({ h1: document.querySelector('h1')?.innerText || '', card: document.querySelector('.real-card, .fake-card')?.innerText || '', running: (document.querySelector('[data-testid=\"stStatusWidget\"]')?.innerText || '').includes('Running') })")
                if "Headlines" in hv2["h1"] and not hv2["running"] and hv2["card"]:
                    break
            await asyncio.sleep(0.6)
            mid, h2_res = await eval_js(ws, mid, "({ title: document.querySelector('[data-testid=\"stMainBlockContainer\"] h3')?.innerText || '', card: (document.querySelector('.real-card, .fake-card')?.innerText || '').replace(/\\n/g, ' ') })")
            record("Auto Handoff #2 (2nd Article Replaces 1st)", h2_click and bool(h2_res["card"]), f"{h2_res['card'][:65]}")
            mid, _ = await click_btn(ws, mid, "Clear Analysis")

            # ---------------------------------------------------------
            # 6. ALL 4 LANGUAGES ON LIVE NEWS FEED
            # ---------------------------------------------------------
            mid, _ = await click_sidebar_page(ws, mid, "Latest News Feed")
            mid, _ = await click_btn(ws, mid, "Clear All Filters")
            for lang_opt, expected_badge, shot_name, code in [
                ("हिन्दी", "अनूदित", "qa_lang_hi.png", "hi"),
                ("ಕನ್ನಡ", "ಅನುವಾದಿಸಲಾಗಿದೆ", "qa_lang_kn.png", "kn"),
                ("मराठी", "भाषांतरित", "qa_lang_mr.png", "mr"),
                ("English", "LIVE FEED", "qa_lang_en.png", "en"),
            ]:
                mid, lok = await select_combo_by_label(ws, mid, 'section[data-testid="stSidebar"] div[data-testid="stSelectbox"]', lang_opt)
                mid, _ = await eval_js(ws, mid, "document.querySelector('[data-testid=\"stMainBlockContainer\"] h5')?.scrollIntoView({block:'center'}); true;")
                await asyncio.sleep(0.5)
                mid, linfo = await eval_js(
                    ws,
                    mid,
                    f"""(() => {{
                        const h1 = document.querySelector('h1')?.innerText || '';
                        const t0 = document.querySelector('[data-testid="stMainBlockContainer"] h5')?.innerText || '';
                        const hasExpected = document.body.innerText.includes({json.dumps(expected_badge)});
                        return {{ h1, t0: t0.slice(0, 65), hasExpected }};
                    }})()""",
                )
                mid = await snap(ws, mid, shot_name)
                record(f"Multilingual Feed ({code})", lok and linfo["hasExpected"], f"h1={linfo['h1']} | card0={linfo['t0']}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    asyncio.run(main())
