#!/usr/bin/env python3
"""C: のどのフォルダが大きいかを数えるだけ。何も消さない、ファイルの中身も読まない。結果は loop/disk-size.txt"""
import os, time
from pathlib import Path
ROOT = os.environ.get("SIZE_ROOT", "C:\\")
OUT = Path(__file__).resolve().parent / "loop" / "disk-size.txt"
S, F, n = {}, [], [0]
t0 = time.time()


def walk(p, depth):
    total = 0
    try:
        it = list(os.scandir(p))
    except OSError:
        return 0
    for e in it:
        try:
            st = e.stat(follow_symlinks=False)
            if e.is_symlink() or getattr(st, "st_file_attributes", 0) & 0x400:  # リンクと、クラウドにだけあるファイルは数えない
                continue
            if e.is_dir(follow_symlinks=False):
                total += walk(e.path, depth + 1)
            else:
                if getattr(st, "st_file_attributes", 0) & 0x400000:
                    continue
                total += st.st_size; n[0] += 1
                if st.st_size > 1e9:
                    F.append((st.st_size, e.path))
                if n[0] % 50000 == 0:
                    print(f"  {n[0]:,} 個  {time.time() - t0:.0f}秒  {p[:70]}", flush=True)
        except OSError:
            pass
    if total > 2e9 and depth <= 6:
        S[p] = total
    return total


if __name__ == "__main__":
    print("C: の大きいフォルダを数えています。数分かかります。何も消しません。", flush=True)
    a = walk(ROOT, 0)
    x = [f"全部 {a / 1e9:.0f}GB、{n[0]:,}個、{time.time() - t0:.0f}秒", "", "大きいフォルダ（中の分も入れた大きさ）"]
    x += [f"{v / 1e9:7.1f}GB  {k}" for k, v in sorted(S.items(), key=lambda z: -z[1])]
    x += ["", "1GB より大きいファイル"] + [f"{v / 1e9:7.1f}GB  {k}" for v, k in sorted(F, reverse=True)]
    OUT.write_text("\n".join(x), encoding="utf-8")
    print("\n".join(x[:45])); print("\n終わりました。この画面は閉じてかまいません。")
