#!/usr/bin/env python3
"""「分け合い」の動作と速さの確かめ用のモデルを作る。TR_BASE の FFN の部品のうち、後ろのほうの 19,968 − TR_N 個を CPU に回すだけ (GPU の重みは、前のほうの行や列をそのまま使う)。
大事な部品を選ばないので、賢さは上がらない。CPU の行は単純な 4bit。入力の int8 の目盛りは TR_FINE (清書のファイル) のものを使う。できるもの: glimmer/v2/<TR_NAME>/"""
import shutil
from glimmer_core import *
from glimmer_remake import Patched, SG
from glimmer_est import near4
import glimmer_lab as lab

BASE, NAME, N, L0 = env("TR_BASE", "V170"), env("TR_NAME", "VC"), int(env("TR_N", "17920")), int(env("TR_L0", "11"))


def main():
    begin(); T8 = Gguf(Q8); A = Patched(OUT / BASE, T8); D = OUT / NAME; D.mkdir(exist_ok=True); gi, ci = torch.arange(N), torch.arange(N, NF)
    for f in A.dir.glob("*.json"):
        shutil.copyfile(f, D / f.name)
    if (A.dir / "norm.pt").exists():
        shutil.copyfile(A.dir / "norm.pt", D / "norm.pt")
    dy = {}
    if env("TR_FINE", ""):
        import glimmer_fine as gf
        dy = {l: t[1] for l, t in gf.Load(env("TR_FINE")).t.items()}
    for nm in sorted(A.take):
        l, x = nm.split(".")[1:3]; l = int(l)
        if l < L0 or x not in FF:
            try:
                os.link(A.dir / nm, D / nm)
            except OSError:
                shutil.copyfile(A.dir / nm, D / nm)
            continue
        q = torch.load(A.dir / nm, map_location="cpu"); assert q.get("rot") and "r" in q and q.get("part") is None, nm
        q["s"] = [(o[:N // 256].clone(), s[:N // 256].clone()) if x == "ffn_down" else (o[:, :N].clone(), s[:, :N].clone()) for o, s in q["s"]]; q["d"] = [N, E] if x == "ffn_down" else [E, N]; q["part"] = gi.int(); save(q, D / nm)
    for l in range(L0, LAYERS):
        w = lambda x: T8.w(f"blk.{l}.{x}.weight").float(); c = {"sel": ci.int(), "dy": dy.get(l, .05)}
        for x, k in (("ffn_gate", "g"), ("ffn_up", "u")):
            c["q" + k], c["s" + k] = (v.cpu() for v in near4(lab.had(w(x)[ci.to(DEV)] * SG[E], 1)))
        d = w("ffn_down")[:, ci.to(DEV)]; sd = (d ** 2).mean(0).sqrt(); q, od = near4(d / sd); c.update(qd=q.cpu(), sd=sd.cpu(), od=od.cpu(), ru=torch.full((len(ci),), 1e6), nd=torch.full((len(ci),), 1e6)); save(c, D / f"cpu.{l}.pt"); del d, q; free()
    say(f"できました: {NAME} ({BASE} の後ろの {NF - N}個を CPU に回したもの)")


if __name__ == "__main__":
    main()
