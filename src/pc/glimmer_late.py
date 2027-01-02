#!/usr/bin/env python3
"""「遅れて足す部品」の検討: FFN の部品のうち、あまり大きく動かないもの (TR_BASE の parts-*.npz の大きさの小さい順に k個) の分だけ、次の層の注意のあとで足すと、答えがどれだけ変わるか。
変わらなければ、その部品は CPU に回せる (GPU が次の層の注意を計算しているあいだに計算すればよい)。重みは TR_BASE のまま。TR_VARS=0,1024,2304,4096。0 は今のまま。「2304x」なら、遅れた分を足さない (その部品をなくす)"""
from concurrent.futures import ThreadPoolExecutor
from glimmer_core import *
from glimmer_attr import open_
from glimmer_eval import load

BASE, VARS, L0, BB = env("TR_BASE", "V170"), env("TR_VARS", "0,1024,2304,4096,2304x").split(","), int(env("TR_L0", "11")), 2048
PARTS, RES = env("TR_PARTS", "parts-V170.npz"), ROOT / "loop" / "late-result.json"


def main():
    begin(); z = np.load(DATA); keep, tiny = z["keep"], int(env("V2_TEST", "0")) > 0; T8 = Gguf(Q8); A = open_(BASE, T8); Z = np.load(ROOT / "loop" / PARTS)
    ev, val = Docs(z, "ev", pick=np.array([0, 1, 20, 21]) if tiny else None), Docs(z, "val", pick=np.array([0, 9]) if tiny else None); Ds = (val, ev)
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep)); uni = np.unique(np.concatenate([d.ids.ravel() for d in Ds])); small = A.t["token_embd.weight"][0][1] == len(keep)
    tab = table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni); XS = {s: [d.embed(tab) for d in Ds] for s in VARS}; del tab; free(); LATE, t0 = {}, time.time()
    nm = lambda l, x: f"blk.{l}.{x}.weight"; ex = ThreadPoolExecutor(1); read = lambda l: {x: load(A, nm(l, x)).to(BF) for x in AT + FF}; say(f"{BASE} で、あまり動かない部品を遅れて足すときの見積もり ({' '.join(VARS)})")
    for l in range(LAYERS):
        g, w = norms(A, l), {x: load(A, nm(l, x)).to(BF) for x in AT}
        for s, X in XS.items():
            for d, S in enumerate(X):
                for k in range(len(S)):
                    x = att(S[k].to(DEV).float(), g, w); q = LATE.pop((s, d, k), None); S[k] = (x if q is None else x + q.to(DEV).float()).to(BF).to("cpu")
        w = {x: load(A, nm(l, x)).to(BF) for x in FF}; pn = g["post_ffw_norm"]; od = np.argsort(Z[str(l)][0]) if str(l) in Z else None
        for s, X in XS.items():
            n = int(s.rstrip("x")) if od is not None else 0; m = torch.zeros(NF, dtype=torch.bool, device=DEV)
            if n:
                m[torch.from_numpy(od[:n].copy()).to(DEV)] = True
            for d, S in enumerate(X):
                for k in range(len(S)):
                    x = S[k].to(DEV).float(); a, b = [], []
                    for y in (rms(x) * g["ffn_norm"]).view(-1, E).split(BB):
                        h = mid(y, w); v = lin(h * ~m, w["ffn_down"]) if n else lin(h, w["ffn_down"]); rr = torch.rsqrt((v ** 2).mean(-1, keepdim=True) + 1e-8); a.append(v * rr * pn)
                        if n and s[-1] != "x":
                            b.append((lin(h * m, w["ffn_down"]) * rr * pn).to(BF))
                    x = x + torch.cat(a).view(x.shape)
                    if b:
                        q = torch.cat(b).view(x.shape)
                        if l == LAYERS - 1:
                            x = x + q.float()
                        else:
                            LATE[s, d, k] = q.to("cpu")
                    S[k] = x.to(BF).to("cpu")
        del w; free()
        if l % 13 == 12:
            print(f"  {l + 1}層 {time.time() - t0:.0f}秒 {vram()}", flush=True)
    T, O = torch.load(OUT / "teacher.pt"), head(T8, keep); on, new, R = T8.w("output_norm.weight"), A.w("output_norm.weight"), {}
    for s, (V, W) in XS.items():
        r, v = score(ev, W, T["ev"], on, O, new, pos), score(val, V, T["val"], on, O, new, pos); R[s] = {"選ぶ用": v.tolist(), "文章ごと": r.tolist()}; say(f"  遅れて足す部品 {s}: 選ぶ用のずれ {v[:, 0].mean():.4f}  採点用 {show(r, ev.ja)}")
    R["日本語か"] = ev.ja.tolist(); put(RES, json.dumps(R, ensure_ascii=False))


if __name__ == "__main__":
    main()
