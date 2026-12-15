"""v19: loop submit -> (nine-grid | slider) -> login sukses -> download PDF."""

import json
import time
from pathlib import Path
import faulthandler
faulthandler.dump_traceback_later(280, exit=True)
from playwright.sync_api import sync_playwright

OUT = Path("/tmp/opencode/skd-kemkes-full.pdf")
STATE = "/home/ubuntu/dev/cpnsFormasi/.secrets/storage_state_wps.json"
SHARE = "https://ap.wps.com/l/cbCaibvMq5N0PiOJ"
OFFICE = "https://www.kdocs.cn/office/d/110229891517794"
EMAIL = "gusnaldisyah@gmail.com"
PW = "gifaldy12"
SIG = Path("/tmp/opencode/tiles.json")
SLIDE = Path("/tmp/opencode/slide.json")


def wait_sig(path, key, limit=150):
    if path.exists():
        path.unlink()
    t0 = time.time()
    while time.time() - t0 < limit:
        if path.exists():
            try:
                return json.loads(path.read_text())[key]
            except Exception:
                pass
        time.sleep(1.5)
    return None


with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    ctx = browser.new_context(
        storage_state=STATE,
        user_agent="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        accept_downloads=True, viewport={"width": 1600, "height": 950},
    )
    page = ctx.new_page()
    page.goto(SHARE, wait_until="domcontentloaded", timeout=60000)
    page.wait_for_timeout(6000)
    page.locator("button:has-text('Sign in Now')").first.click(timeout=5000, force=True)
    page.wait_for_timeout(2000)
    page.locator("button:has-text('Sign In with Email')").first.click(timeout=5000, force=True)
    page.wait_for_timeout(2500)
    try:
        em = page.locator("input[type=email]").first
        if not em.input_value():
            em.fill(EMAIL)
        page.locator("button:has-text('Next')").first.click(timeout=5000, force=True)
        page.wait_for_timeout(2500)
    except Exception:
        pass
    sw = page.locator("button:has-text('Switch to Password Verification'), a:has-text('Switch to Password Verification'), span:has-text('Switch to Password Verification')")
    if sw.count():
        sw.first.click(timeout=4000, force=True)
        page.wait_for_timeout(1500)

    def body():
        try:
            return page.inner_text("body")[:600]
        except Exception:
            return ""

    def nine_grid():
        return "Select" in body()[:400] and page.locator("div[style*='background-image']").count() >= 9

    def slider_present():
        return "Drag to complete" in body()

    def logged_in():
        return "signin" not in page.url and page.locator("button:has-text('Sign in Now')").count() == 0

    def do_grid():
        tiles = page.locator("div[style*='background-image']").all()
        boxes = [t.bounding_box() for t in tiles[:9]]
        boxes = [b for b in boxes if b]
        if len(boxes) >= 4:
            x0 = min(b["x"] for b in boxes) - 30
            y0 = min(b["y"] for b in boxes) - 90
            x1 = max(b["x"] + b["width"] for b in boxes) + 40
            y1 = max(b["y"] + b["height"] for b in boxes) + 50
            page.screenshot(timeout=15000, animations='disabled', path="/tmp/opencode/cap19g.png", clip={"x": max(0, x0), "y": max(0, y0), "width": x1 - x0, "height": y1 - y0})
        else:
            page.screenshot(timeout=15000, animations='disabled', path="/tmp/opencode/cap19g.png")
        sel = wait_sig(SIG, "tiles")
        if sel is None:
            return False
        for idx in sel:
            if idx < len(tiles):
                try:
                    tiles[idx].click(timeout=4000, force=True)
                    page.wait_for_timeout(400)
                except Exception:
                    pass
        page.wait_for_timeout(2000)
        return True

    def do_slide():
        page.wait_for_timeout(1500)
        page.screenshot(timeout=15000, animations='disabled', path="/tmp/opencode/cap19s.png")
        sig = None
        t0 = time.time()
        while time.time() - t0 < 150:
            if SLIDE.exists():
                try:
                    sig = json.loads(SLIDE.read_text())
                    SLIDE.unlink()
                    break
                except Exception:
                    pass
            time.sleep(1.5)
        gap = sig.get("gap_x")
        delta = sig.get("delta")
        if gap is None and delta is None:
            return False
        xs = None
        y = None
        track = page.locator("div[class*='sliding-text-box']").first
        if track.count():
            tb = track.bounding_box()
            if tb:
                xs = tb["x"] + 16
                y = tb["y"] + tb["height"] / 2
                print(f"track drag from {xs:.0f},{y:.0f}")
        if xs is None:
            for tsel in ["div[class*='slider' i]", "div[class*='track' i]"]:
                loc = page.locator(tsel)
                if loc.count():
                    tb = loc.first.bounding_box()
                    if tb:
                        xs = tb["x"] + 16
                        y = tb["y"] + tb["height"] / 2
                        print(f"track {tsel} drag from {xs:.0f},{y:.0f}")
                        break
        pop = page.locator("div:has-text('Please complete the captcha')").last
        if xs is None:
            best = None
            for sel in ["div[class*='handler' i]", "div[class*='drag' i]", "span[class*='btn' i]", "div[class*='btn' i]"]:
                for el in pop.locator(sel).all()[:12]:
                    try:
                        bb = el.bounding_box()
                    except Exception:
                        continue
                    if bb and 15 < bb["width"] < 95 and 15 < bb["height"] < 95:
                        area = bb["width"] * bb["height"]
                        if best is None or area < best[0]:
                            best = (area, bb)
            if best:
                xs = best[1]["x"] + best[1]["width"] / 2
                y = best[1]["y"] + best[1]["height"] / 2
        if xs is None:
            print("no handle; dumping:")
            print(page.evaluate("""() => Array.from(document.querySelectorAll('div')).filter(d => {
                const r = d.getBoundingClientRect(); return r.width > 20 && r.height > 10 && r.height < 80 && getComputedStyle(d).cursor === 'pointer';
              }).map(d => (d.className || '').slice(0, 60)).slice(0, 12)"""))
            return False
        target = xs + delta if delta is not None else gap
        print(f"drag xs={xs:.0f} y={y:.0f} target={target:.0f}")
        page.mouse.move(xs, y)
        page.wait_for_timeout(200)
        page.mouse.down()
        page.wait_for_timeout(300)
        for i in range(1, 41):
            page.mouse.move(xs + (target - xs) * i / 40, y, steps=2)
            page.wait_for_timeout(45)
        page.wait_for_timeout(800)
        page.mouse.up()
        page.wait_for_timeout(1500)
        page.screenshot(timeout=15000, animations='disabled', path="/tmp/opencode/cap19s_after.png")
        page.wait_for_timeout(2000)
        return True

    def submit():
        try:
            pwf = page.locator("input[type=password]").first
            if pwf.count():
                if not pwf.input_value():
                    pwf.fill(PW)
                print("submit: pw_len=", len(pwf.input_value()))
                try:
                    pwf.press("Enter")
                except Exception:
                    pass
                page.wait_for_timeout(1500)
            page.locator("button:has-text('Log In')").first.click(timeout=5000, force=True)
            page.wait_for_timeout(1500)
            page.locator("button:has-text('Log In')").first.click(timeout=5000, force=True)
        except Exception as e:
            print("submit err:", str(e)[:120])
        page.wait_for_timeout(3500)

    # mulai: submit pertama
    if page.locator("input[type=password]").count():
        submit()
    for it in range(8):
        if logged_in():
            print(f"iter{it}: LOGGED IN url={page.url[:100]}")
            break
        if nine_grid():
            print(f"iter{it}: grid")
            do_grid()
            submit()
            continue
        if slider_present():
            print(f"iter{it}: slide")
            do_slide()
            submit()
            continue
        # tidak ada captcha & belum login -> submit lagi
        print(f"iter{it}: no captcha, not logged in; resubmit")
        submit()

    print("FINAL URL:", page.url[:140])
    print("FINAL BODY:", body()[:600].replace("\n", " | "))
    ctx.storage_state(path=STATE)

    saved = False
    for target in (SHARE, OFFICE):
        page.goto(target, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(8000)
        page.screenshot(timeout=15000, animations='disabled', path=f"/tmp/opencode/v19_{'share' if target == SHARE else 'office'}.png")
        for sel in ["button:has-text('Download')", "a:has-text('Download')", "[class*='download' i]:visible", "[title*='Download' i]", "[aria-label*='download' i]"]:
            n = page.locator(sel).count()
            if n:
                print(f"FOUND {sel} x{n} @ {target[:40]}")
                try:
                    with page.expect_download(timeout=45000) as dl:
                        page.locator(sel).first.click(timeout=5000, force=True)
                    d = dl.value
                    d.save_as(OUT)
                    print(f"SAVED: {d.suggested_filename} {OUT.stat().st_size}")
                    saved = True
                except Exception as e:
                    print("dl fail:", str(e)[:120])
                break
        if saved:
            break
        for msel in ["[class*='hamburger' i]", "[class*='menu' i] button", "button[aria-label*='menu' i]"]:
            try:
                if page.locator(msel).count():
                    page.locator(msel).first.click(timeout=4000, force=True)
                    page.wait_for_timeout(1500)
                    break
            except Exception:
                pass
        for isel in ["li:has-text('Download')", "[role=menuitem]:has-text('Download')", "div:has-text('Download')"]:
            try:
                if page.locator(isel).count():
                    with page.expect_download(timeout=45000) as dl:
                        page.locator(isel).first.click(timeout=5000, force=True)
                    d = dl.value
                    d.save_as(OUT)
                    print(f"SAVED via menu @ {target[:40]}: {d.suggested_filename} {OUT.stat().st_size}")
                    saved = True
                    break
            except Exception:
                pass
        if saved:
            break
    if not saved:
        print("NO DOWNLOAD FOUND")
    browser.close()