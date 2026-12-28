#!/usr/bin/env python3
"""Glimmer に、会話をまたいで覚えさせる道具 (MCP)。Glimmer-search.bat から自動で動く。
覚えたことは、このPCの glimmer/memory.txt に1行ずつ書く。メモ帳で直接、直したり消したりしてよい。外には送らない。
起動したときに覚えていることは、道具の説明文に入れておくので、Glimmer ははじめから知っている。"""
import os, time
from pathlib import Path
import glimmer_web as w

F = Path(os.environ.get("GLIMMER_MEMORY", str(Path(__file__).resolve().parent / "glimmer" / "memory.txt")))
MAX = 60  # 覚える数の上限。多すぎると会話が遅くなる


def read():
    try:
        return [x.strip() for x in F.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    except OSError:
        return []


def write(a):
    F.parent.mkdir(parents=True, exist_ok=True)
    t = F.with_suffix(".part")
    t.write_text("\n".join(a) + "\n", encoding="utf-8")
    os.replace(t, F)


def show(a):
    return "\n".join(f"{i}. {x}" for i, x in enumerate(a, 1)) or "まだ何も覚えていません。"


def call(name, a):
    m = read()
    if name == "remember":
        t = " ".join(str(a["text"]).split())[:200]
        if not t:
            raise ValueError("覚えることが空です")
        if any(t in x for x in m):
            return "もう覚えています。", False
        if len(m) >= MAX:
            return "いっぱいです。いらないものを forget で消してください。\n" + show(m), True
        write(m + [f"{t} ({time.strftime('%Y-%m-%d')})"])
        return f"覚えました: {t}", False
    if name == "recall":
        return show(m), False
    if name == "forget":
        i = int(a["number"])
        if not 1 <= i <= len(m):
            return "その番号はありません。\n" + show(m), True
        x = m.pop(i - 1); write(m)
        return f"忘れました: {x}\n残り:\n{show(m)}", False
    raise ValueError("知らない道具です")


now = show(read())[:2500]
S = lambda **p: {"type": "object", "properties": p, "required": list(p)}
w.TOOLS = [
    {"name": "remember", "description": "Save one short fact about the user for future chats. Use it when the user says 「覚えて」 or states a lasting preference. Never save passwords or card numbers. "
     "What you already remember about the user (use it naturally when relevant, and never put it into web searches):\n" + now,
     "inputSchema": S(text={"type": "string", "description": "One short sentence in Japanese"})},
    {"name": "recall", "description": "Show the latest list of everything remembered about the user, with numbers.", "inputSchema": S()},
    {"name": "forget", "description": "Delete one remembered item by its number (call recall first).", "inputSchema": S(number={"type": "integer"})}]
w.call = call

if __name__ == "__main__":
    w.main()
