#!/usr/bin/env python3
"""全画面のゲームを遊んでいるあいだ、測定や学習を休ませる。
loop フォルダに stop.txt を置くと、測定や学習を止める (Claude が離れたところから止めるときに使う)。
"""
import ctypes, os, threading, time
from pathlib import Path

ROOT = Path(os.environ.get("RETUNE_ROOT", r"C:\MuseWorkspace"))
STOP = ROOT / "loop" / "stop.txt"
# 全画面にしていても、ゲームではないもの
QUIET = {"windowsterminal.exe", "openconsole.exe", "conhost.exe", "cmd.exe", "powershell.exe", "pwsh.exe", "python.exe", "py.exe", "explorer.exe",
         "claude.exe", "chrome.exe", "msedge.exe", "firefox.exe", "lockapp.exe", "searchhost.exe", "shellexperiencehost.exe", "startmenuexperiencehost.exe"}


def playing():
    """全画面のゲームなどが前に出ていれば、その名前。なければ空"""
    if os.name != "nt":
        f = os.environ.get("REST_FAKE")  # 動作確認用
        return "てすと" if f and os.path.exists(f) else ""
    try:
        from ctypes import wintypes as w
        s = ctypes.c_int(0)
        if ctypes.WinDLL("shell32").SHQueryUserNotificationState(ctypes.byref(s)) != 0 or s.value not in (2, 3):
            return ""  # 2: 全画面のアプリ、3: 全画面の Direct3D
        u, k = ctypes.WinDLL("user32"), ctypes.WinDLL("kernel32")
        u.GetForegroundWindow.restype = w.HWND
        u.GetWindowThreadProcessId.argtypes = [w.HWND, ctypes.POINTER(w.DWORD)]
        k.OpenProcess.argtypes, k.OpenProcess.restype = [w.DWORD, w.BOOL, w.DWORD], w.HANDLE
        k.QueryFullProcessImageNameW.argtypes = [w.HANDLE, w.DWORD, w.LPWSTR, ctypes.POINTER(w.DWORD)]
        k.CloseHandle.argtypes = [w.HANDLE]
        pid, name = w.DWORD(0), ""
        u.GetWindowThreadProcessId(u.GetForegroundWindow(), ctypes.byref(pid))
        h = k.OpenProcess(0x1000, False, pid.value)  # 名前を見るだけの権限
        if h:
            b, n = ctypes.create_unicode_buffer(1024), w.DWORD(1024)
            if k.QueryFullProcessImageNameW(h, 0, b, ctypes.byref(n)):
                name = os.path.basename(b.value)
            k.CloseHandle(h)
        return "" if name.lower() in QUIET else name or "全画面のアプリ"
    except Exception:
        return ""


def stopped():
    return STOP.exists()


def clear():  # 画面を開いたときに、前の「止める」を消す
    try:
        STOP.unlink()
    except OSError:
        pass


def watch(act, every=3, need=3):
    """見張りを始める。ゲームが 3回続けて見つかるか、stop.txt が置かれたら act(わけ) を呼ぶ"""
    def run():
        n = 0
        while True:
            g = playing()
            n = n + 1 if g else 0
            if stopped():
                act("stop")
            elif n >= need:
                act(g)
            time.sleep(every)
    threading.Thread(target=run, daemon=True).start()


def wait(quiet=120, every=5):
    """ゲームが終わって2分たつまで待つ。止める指示が来たら False"""
    t = time.time()
    while time.time() - t < quiet:
        if stopped():
            return False
        if playing():
            t = time.time()
        time.sleep(every)
    return True


if __name__ == "__main__":
    import sys
    print("ゲームのあいだ、休んでいます。終わって2分たつと、続きから始めます。", flush=True)
    sys.exit(0 if wait() else 3)
