"""速さの試算。1回の計算の時間 = A + B*下書きの数 (ms)。A, B は実測 (id 122〜124) に当てはめた値。
下書きが k 個で、i 個目まで全部当たる確率が q_i なら、1回で進むトークン数 = 1 + q_1 + ... + q_k"""

def tps(A, B, qs, draft_ms=3.0, extra=1.0):
    """qs = 条件つきの当たる確率 (1個目, 1個目が当たったときの2個目, ...)"""
    n, q = 1.0, 1.0
    for p in qs:
        q *= p
        n += q
    k = len(qs)
    return 1000 * n / (A + (extra if k else 0) + k * (B + draft_ms))

def best(A, B, ps, kmax=6):
    return max((tps(A, B, [p] * k), k) for p in ps for k in range(kmax + 1))

if __name__ == "__main__":
    A20, B20 = 59.1, 8.6
    print("20 tok/s版 下書きなし %.1f" % tps(A20, B20, []))
    GPU, CLK = 33.6, 7001 / 8001
    print("GPUメモリ 7001→8001: 1回 %.1f ms → 伸び ×%.3f" % (A20 - GPU * (1 - CLK), A20 / (A20 - GPU * (1 - CLK))))
    layer = 1.08 + 0.48 - 106 / 168 * 1.0
    for n in (1, 2, 3):
        print("CPUの層を %d つGPUへ: ×%.3f" % (n, A20 / (A20 - n * layer)))
    for nm, A, B in (("20 tok/s版", A20, B20), ("賢い版 そのまま", 200, 17), ("賢い版 0〜10層だけ部品しぼり", 200 - 11 * 4.3, 16.6), ("賢い版 0〜15層だけ部品しぼり", 200 - 16 * 4.3, 16.4)):
        print(nm, "下書きなし %.1f" % tps(A, B, []), " ".join("当たり%.0f%%: %.1f (下書き%d個)" % ((100 * p,) + best(A, B, [p])) for p in (.5, .6, .7)))
