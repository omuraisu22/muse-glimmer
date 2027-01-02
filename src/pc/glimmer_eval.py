#!/usr/bin/env python3
"""モデルのファイルの賢さを、元のモデルとのずれで測る。TR_LIST に、測るものを「,」で並べる (IQ3=最初の3bit版、UMIX=Glimmer-smart、V110、V130 など)。
結果は loop/eval-result.json に足していく。V170+e7!F170 のように書くと「清書」つき (muse-fine-F170.bin。!F170*0.5 なら、しきい値を 0.5倍にして、選ぶ数を増やす)。"""
from glimmer_core import *

RES = ROOT / "loop" / "eval-result.json"
FILES = {"IQ3": r"D:\MuseWorkspace\glimmer-old\Muse-Glimmer-1.5-30B-IQ3_XXS.gguf", "V110": str(OLD)}


def find(k):
    if k in FILES:
        return Path(FILES[k])
    p = [f for r in (G, Path(r"D:\MuseWorkspace")) for f in r.rglob(f"Muse-Glimmer-1.5-30B-*{k}.gguf")]
    return p[0] if p else None


def main():
    begin()
    z = np.load(DATA)
    keep = z["keep"]
    ev, val = Docs(z, "ev"), Docs(z, "val")
    T8 = Gguf(Q8)
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep))
    uni = np.unique(np.concatenate([ev.ids.ravel(), val.ids.ravel()]))
    T = torch.load(OUT / "teacher.pt")
    R = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    for k in env("TR_LIST", "IQ3").split(","):
        p, _, fine = k.partition("!"); fine, _, gain = fine.partition("*"); p, _, kv = p.partition("~"); KVQ[0] = kv.replace("kv", "")  # ~kv4 = 会話の記録を q4_0 で持ったとき
        p, _, sparse = p.partition("+")  # +20 = 「効いている部品だけ」の計算つき、+名前 = 見積もりを作り直したもの (est-名前.pt)
        hy = p if p[:2] in ("HY", "HZ", "HM") else None  # V141 の一部の重みだけを Ora のものに取りかえた、計算上のモデル (loop/hybrid.json)
        made = OUT / p if (OUT / p).is_dir() and any((OUT / p).glob("blk.*")) else None  # glimmer_remake.py で作り直したもの
        p = Path(r"D:\MuseWorkspace\ora19") if p == "ORA19" else find("V141" if hy or made else p)
        if k in R or p is None:
            say(f"{k}: {'測定ずみ' if k in R else 'ファイルが見つかりません'}"); continue
        t0 = time.time()
        if p.is_dir():  # Ora の形式 (safetensors)
            from glimmer_ora import Ora
            A = Ora(p, T8, DEV, decode)
            for x in ("blk.0.attn_norm", "blk.30.post_ffw_norm", "output_norm"):
                print(f"  {x}: 元との差の最大 {float((A.w(x + '.weight') - T8.w(x + '.weight')).abs().max()):.1e}", flush=True)
            r8, r1 = T8.rows("token_embd.weight", [1000, 50000]), A.rows("token_embd.weight", [1000, 50000])
            for l in (0, 30):
                e_ = {}
                for x in AT + FF:
                    q8, q1 = T8.w(f"blk.{l}.{x}.weight").float(), A.w(f"blk.{l}.{x}.weight").float()
                    e_[x] = round(float(((q1 - q8) ** 2).sum() / (q8 ** 2).sum()), 3); del q8, q1; free()
                print(f"  {l}層 元との誤差: {e_}", flush=True)
                if max(e_.values()) > .5:
                    raise RuntimeError("読み方が合っていません")
            print(f"  単語の表: 元との誤差 {float(((r1 - r8) ** 2).sum() / (r8 ** 2).sum()):.3f}", flush=True)
        elif made:
            from glimmer_remake import Patched
            A = Patched(made, T8)
        else:
            A = Gguf(p)
        if hy and hy.startswith("HM"):  # 重み1枚ごとに、どのモデルのものを使うかを loop/mix.json で決める ({"HM1": {重みの名前: "V160" や "ORA19"}})
            import glimmer_remake as re_, glimmer_lab as lab
            from glimmer_ora import Ora, hadamard
            lab.HAD = hadamard(DEV); re_.signs(); enc = re_.Enc(); mp = json.loads((ROOT / "loop" / "mix.json").read_text())[hy]
            ora = Ora(Path(r"D:\MuseWorkspace\ora19"), T8, DEV, decode) if "ORA19" in mp.values() else None

            class Mix:
                def w(self, nm):
                    s_ = mp[nm]
                    return ora.w(nm) if s_ == "ORA19" else T8.w(nm).to(BF) if s_ == "Q8" else re_.reopen(enc, OUT / s_ / nm)
            A.take, A.other = set(mp), Mix()
        elif hy and hy.startswith("HZ"):  # V141 の一部だけを、作り直した V160 のものにする。HZA=注意、HZF=FFN、HZB=注意は V160、FFN は HYB と同じ Ora
            import glimmer_remake as re_, glimmer_lab as lab
            from glimmer_ora import Ora, hadamard
            lab.HAD = hadamard(DEV); re_.signs(); enc = re_.Enc(); dz = OUT / env("TR_FROM", "V160"); ora = Ora(Path(r"D:\MuseWorkspace\ora19"), T8, DEV, decode)
            hb = set(json.loads((ROOT / "loop" / "hybrid.json").read_text())["HYB"])
            A.take = {f.name for f in dz.glob("blk.*") if (".attn_" in f.name) == (hy != "HZF")} | ({n for n in hb if ".ffn_" in n} if hy == "HZB" else set())

            class Part:
                def w(self, nm):
                    return ora.w(nm) if hy == "HZB" and ".ffn_" in nm else re_.reopen(enc, dz / nm)
            A.other = Part()
        elif hy:
            from glimmer_ora import Ora
            A.other = Ora(Path(r"D:\MuseWorkspace\ora19"), T8, DEV, decode); A.take = set(json.loads((ROOT / "loop" / "hybrid.json").read_text())[hy])
        small = A.t["token_embd.weight"][0][1] == len(keep); FL, late, cn = None, {}, [0., 0]
        if fine:
            from glimmer_fine import Load, ffn2, NOW
            FL = Load(fine)
        e = table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni)
        XE, XV, sp = ev.embed(e), val.embed(e), Sparse(SPARSE, OUT / f"est-{sparse}.pt" if sparse != "20" else None) if sparse else None
        for l in range(LAYERS):
            n_ = lambda x: f"blk.{l}.{x}.weight"
            g = norms(A, l)
            for names in (AT, FF):
                w = {x: load(A, n_(x)) for x in names}
                zs, fi = sp.load(l) if sp and names is FF and l in sp.l else None, FL.load(l) if FL and names is FF and l in FL.t else None
                for D, S in ((ev, XE), (val, XV)):
                    for i in range(len(S)):
                        x, q = S[i].to(DEV).float(), (D is ev, i)
                        if fi:  # 清書: 足りない分は、次の層の注意のあとで足す
                            x, c, m = ffn2(fi, x, g, w, float(gain or 1)); cn[0] += m; cn[1] += x.shape[0] * x.shape[1]; S[i] = (x + c if l == LAYERS - 1 or NOW else x).to(BF).to("cpu"); late.update({} if NOW else {q: c.to(BF).to("cpu")}); continue
                        if names is AT and q in late:
                            S[i] = (att(x, g, w) + late.pop(q).to(DEV).float()).to(BF).to("cpu"); continue
                        S[i] = (att(x, g, w) if names is AT else ffn(x, g, w, zs, D.ans(i) if zs is not None else None)).to(BF).to("cpu")
                del w, zs, fi; free()
            if l % 13 == 12:
                print(f"  {k} {l + 1}/{LAYERS}層 {time.time() - t0:.0f}秒", flush=True)
        if FL:
            say(f"  {k}: 1語あたり {cn[0] / cn[1]:.0f}個")
        O, on, new = head(T8, keep), T8.w("output_norm.weight"), A.w("output_norm.weight")
        r = score(ev, XE, T["ev"], on, O, new, pos)
        R[k] = {"文章ごと": r.tolist(), "選ぶ用": score(val, XV, T["val"], on, O, new, pos).tolist(), "GB": (A.size_all() if p.is_dir() else p.stat().st_size) / 2**30}
        R["日本語か"] = ev.ja.tolist()
        del O; free()
        put(RES, json.dumps(R, ensure_ascii=False, indent=1))
        say(f"{k:<10} {show(r, ev.ja)}")


def load(A, nm):  # V130 などの、自作の形式の FFN も読む
    if nm in getattr(A, "take", ()):
        return A.other.w(nm)
    if Path(A.path).is_dir():
        return A.w(nm)
    d, t, _ = A.t[nm]
    if t == 16 and ".ffn_" in nm and "-TR-" in str(A.path):
        from glimmer_make import dense
        return dense(torch.from_numpy(A.raw(nm)).view(d[1], -1))
    return A.w(nm).to(BF)


if __name__ == "__main__":
    main()
