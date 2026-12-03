"""Run a JavaScript probe inside a page with headless Chrome (Windows chrome.exe from WSL).

    from chrome import run_probe
    result = run_probe(page_path, "out.title = document.title;", tmp_path)

The page is copied with two insertions: an error catcher at the top of <head>
(window.__errs) and the probe before the LAST </body> (report templates hold another
one). The probe body runs after `wait_ms` of page time, fills the object `out` and may
set `out.later = () => {...}` to run once more `later_ms` after. The result is read back
from a <pre id="probe"> element of the dumped DOM.

Chrome runs on virtual time (--virtual-time-budget): timers fire, but real work such as
MP3 decoding may stall, so pages that decode audio get a stub (stub_audio=True).
"""
import html
import json
import os
import shutil
import subprocess
from pathlib import Path

CANDIDATES = ["/mnt/c/Program Files/Google/Chrome/Application/chrome.exe",
              "/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
              shutil.which("google-chrome") or "", shutil.which("chromium") or ""]
HEAD = """<script>window.__errs = []; window.addEventListener("error", e => window.__errs.push(String(e.message)));
window.addEventListener("unhandledrejection", e => window.__errs.push("promise: " + String(e.reason)));
HTMLAnchorElement.prototype.click = function () { window.__downloads = window.__downloads || [];
  const name = this.download; fetch(this.href).then(r => r.text()).then(t => window.__downloads.push([name, t])); };
</script>"""
STUB_AUDIO = """<script>(() => { const fake = (ctx) => { const sr = ctx.sampleRate || 16000, n = sr * 2,
    data = new Float32Array(n).map((_, i) => Math.sin(i / 3) * 0.1);
    return {sampleRate: sr, length: n, duration: n / sr, numberOfChannels: 1, getChannelData: () => data}; };
  for (const C of [window.OfflineAudioContext, window.AudioContext].filter(Boolean)) {
    C.prototype.decodeAudioData = function (buf, ok) { const b = fake(this); if (ok) ok(b); return Promise.resolve(b); }; }
  HTMLMediaElement.prototype.play = function () { return Promise.resolve(); }; })();</script>"""
PROBE = """<script>setTimeout(() => {{ const out = {{}};
  const finish = () => {{ out.errs = window.__errs; out.downloads = window.__downloads || [];
    const pre = document.createElement("pre"); pre.id = "probe"; pre.textContent = JSON.stringify(out);
    document.body.append(pre); }};
  try {{ {body} }} catch (e) {{ window.__errs.push("probe: " + e.message); }}
  if (out.later) {{ const later = out.later; delete out.later;
    setTimeout(() => {{ try {{ later(); }} catch (e) {{ window.__errs.push("probe later: " + e.message); }} finish(); }}, {later_ms});
  }} else finish(); }}, {wait_ms});</script>"""


def browser():
    """The first headless-capable browser found.

    Returns:
        str: Executable path, "" if none.
    """
    return next((path for path in CANDIDATES if path and os.path.exists(path)), "")


def windows_url(path):
    """file: URL of a WSL path, as the Windows browser sees it.

    Args:
        path (Path): File in the WSL filesystem.

    Returns:
        str: URL (or a plain file URL when the browser is a Linux one).
    """
    if not browser().startswith("/mnt/"):
        return Path(path).resolve().as_uri()
    windows = subprocess.run(["wslpath", "-w", str(path)], capture_output=True, text=True, check=True).stdout.strip()
    return "file:" + windows.replace("\\", "/")


def run_probe(page, body, work_dir, wait_ms=2500, later_ms=1000, budget_ms=20000, stub_audio=False):
    """Load a page in headless Chrome, run a probe, return what it collected.

    Args:
        page (Path): HTML page.
        body (str): JavaScript filling `out` (and maybe `out.later`).
        work_dir (Path): Temporary folder (page copy and browser profile).
        wait_ms (int): Page time before the probe runs.
        later_ms (int): Page time before out.later runs.
        budget_ms (int): Virtual time budget of the whole run.
        stub_audio (bool): Replace audio decoding and playback by stubs.

    Returns:
        dict: The probe's `out`, plus errs (page errors) and downloads ([file name, text]).

    Raises:
        AssertionError: If the probe result is missing from the dumped page.
    """
    text = Path(page).read_text(encoding="utf-8")
    head = HEAD + (STUB_AUDIO if stub_audio else "")
    text = text.replace("<head>", "<head>" + head, 1) if "<head>" in text else head + text
    cut = text.rfind("</body>")
    probe = PROBE.format(body=body, wait_ms=wait_ms, later_ms=later_ms)
    text = text[:cut] + probe + text[cut:] if cut >= 0 else text + probe
    copy = Path(work_dir) / f"probe_{Path(page).name}"
    copy.write_text(text, encoding="utf-8")
    profile = Path(work_dir) / "browser_profile"
    profile_arg = subprocess.run(["wslpath", "-w", str(profile)], capture_output=True, text=True).stdout.strip() \
        if browser().startswith("/mnt/") else str(profile)
    done = subprocess.run([browser(), "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
                           f"--user-data-dir={profile_arg}", f"--virtual-time-budget={budget_ms}", "--dump-dom",
                           windows_url(copy)], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=180)
    start = done.stdout.rfind('<pre id="probe">')
    if start < 0:
        raise AssertionError(f"no probe result (exit {done.returncode}); stderr: {done.stderr.strip()[-300:]}")
    raw = done.stdout[start + len('<pre id="probe">'):done.stdout.index("</pre>", start)]
    return json.loads(html.unescape(raw))
