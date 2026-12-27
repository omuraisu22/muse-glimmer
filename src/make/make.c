// Q8_0 の GGUF と校正ファイルから、選んで計算するための重み (up行と down列を4bitで隣どうしに並べたもの) を作る
// 使い方: muse-make Q8_0.gguf calib.bin out.bin
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define SEEK(f, o) _fseeki64(f, o, SEEK_SET)
#define TELL(f) _ftelli64(f)
#else
#define SEEK(f, o) fseeko(f, o, SEEK_SET)
#define TELL(f) ftello(f)
#endif
#define DIE(...) do { fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); exit(1); } while (0)
typedef struct { char magic[8]; uint32_t n_layer, n_embd, n_ff, n_thr; float frac[16]; struct { uint32_t il, rank; uint64_t off; } l[64]; } head_t;
static FILE *G;
static int64_t base;
typedef struct { char name[128]; uint64_t d[4], off; uint32_t t; } ten;
static ten *TS; static uint64_t NT;
static void rd(void *p, size_t n) { if (fread(p, 1, n, G) != n) DIE("GGUFを読めません"); }
static uint64_t u64(void) { uint64_t v; rd(&v, 8); return v; }
static uint32_t u32(void) { uint32_t v; rd(&v, 4); return v; }
static void skip(uint32_t t) {
    static const int sz[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    if (t == 8) { const uint64_t n = u64(); SEEK(G, TELL(G) + (int64_t) n); }
    else if (t == 9) { const uint32_t k = u32(); const uint64_t n = u64(); if (k < 13 && sz[k]) SEEK(G, TELL(G) + (int64_t) (n * sz[k])); else for (uint64_t i = 0; i < n; i++) skip(k); }
    else if (t < 13) SEEK(G, TELL(G) + sz[t]);
    else DIE("GGUFの見出しが読めません");
}
static void open_gguf(const char *p) {
    G = fopen(p, "rb");
    if (!G) DIE("%s を開けません", p);
    if (u32() != 0x46554747) DIE("GGUFではありません");
    u32(); NT = u64();
    const uint64_t nk = u64();
    uint64_t al = 32;
    for (uint64_t i = 0; i < nk; i++) {
        char k[64] = { 0 }; const uint64_t n = u64(); const int64_t at = TELL(G);
        rd(k, n < 63 ? n : 63); SEEK(G, at + (int64_t) n);
        const uint32_t t = u32();
        if (!strcmp(k, "general.alignment") && t == 4) al = u32(); else skip(t);
    }
    TS = calloc(NT, sizeof(ten));
    for (uint64_t i = 0; i < NT; i++) {
        const uint64_t n = u64(); if (n > 127) DIE("名前が長すぎます"); rd(TS[i].name, n);
        const uint32_t nd = u32(); for (uint32_t j = 0; j < nd; j++) TS[i].d[j] = u64();
        TS[i].t = u32(); TS[i].off = u64();
    }
    base = (int64_t) ((TELL(G) + al - 1) / al * al);
}
static void load(int il, const char *k, float *o, uint64_t ne0, uint64_t ne1) {
    char n[128]; snprintf(n, sizeof n, "blk.%d.%s.weight", il, k);
    for (uint64_t i = 0; i < NT; i++) if (!strcmp(TS[i].name, n)) {
        if (TS[i].t != 8 || TS[i].d[0] != ne0 || TS[i].d[1] != ne1) DIE("%s は Q8_0 ではありません", n);
        const size_t nb = ne0 * ne1 / 32; uint8_t *b = malloc(nb * 34);
        SEEK(G, base + (int64_t) TS[i].off); rd(b, nb * 34);
#pragma omp parallel for
        for (int64_t j = 0; j < (int64_t) nb; j++) {
            const uint8_t *s = b + j * 34; uint16_t h; memcpy(&h, s, 2);
            const float d = _cvtsh_ss(h);
            for (int e = 0; e < 32; e++) o[j * 32 + e] = d * (int8_t) s[2 + e];
        }
        free(b); return;
    }
    DIE("%s がありません", n);
}
// 1行を4bitに。倍率を10通り試して誤差が最小のものを選ぶ
static float quant(const float *x, uint8_t *o, int E) {
    float mx = 1e-12f, bt = 0, be = INFINITY, xx = 0;
    int8_t q[8192], bq[8192];
    for (int i = 0; i < E; i++) { mx = fmaxf(mx, fabsf(x[i])); xx += x[i] * x[i]; }
    for (int k = 0; k < 10; k++) {
        const float t = mx * (0.45f + 0.6f * k / 9) / 7, r = 1 / t;
        float a = 0, b = 1e-12f;
        for (int i = 0; i < E; i++) { float v = roundf(x[i] * r); v = v < -8 ? -8 : v > 7 ? 7 : v; q[i] = (int8_t) v; a += v * x[i]; b += v * v; }
        const float e = xx - a * a / b;
        if (e < be) { be = e; bt = a / b; memcpy(bq, q, E); }
    }
    for (int e = 0; e < E; e += 64) for (int i = 0; i < 32; i++) o[e / 2 + i] = (uint8_t) ((bq[e + i] + 8) | ((bq[e + 32 + i] + 8) << 4));
    return bt;
}
int main(int c, char **v) {
    if (c != 4) DIE("使い方: muse-make Q8_0.gguf calib.bin out.bin");
    FILE *K = fopen(v[2], "rb"); head_t h;
    if (!K || fread(&h, sizeof h, 1, K) != 1 || memcmp(h.magic, "MUSECAL3", 8)) DIE("校正ファイルを読めません");
    const int64_t E = h.n_embd, F = h.n_ff; const int nt = (int) h.n_thr;
    open_gguf(v[1]);
    char tmp[1024]; snprintf(tmp, sizeof tmp, "%s.part", v[3]);
    FILE *O = fopen(tmp, "wb"); if (!O) DIE("%s に書けません", tmp);
    memcpy(h.magic, "MUSEFFN3", 8);
    const int64_t R = h.l[0].rank;
    for (uint32_t i = 0; i < h.n_layer; i++) if (h.l[i].rank != (uint32_t) R) DIE("補正の大きさが層で違います");
    // 校正ファイルの層: ae F, sc F, wx E, thr 16, bi F, sd F, [ps R, 割合ごとに (mean F, con E, ms R), int8 P, int8 M x 割合]
    const size_t tail = (R + nt * (F + E + R)) * 4 + (nt + 1) * R * E, crec = (4 * F + E + 16) * 4 + tail;
    const size_t bits = (size_t) F * E / 8, meta = ((4 * E + 6 * F + 16) * 4 + tail + 4095) / 4096 * 4096, body = bits + (size_t) F * E;
    for (uint32_t i = 0; i < h.n_layer; i++) h.l[i].off = 4096 + (uint64_t) i * (meta + body);
    char *pg = calloc(1, 4096); memcpy(pg, &h, sizeof h); fwrite(pg, 1, 4096, O);
    float *U = malloc(F * E * 4), *D = malloc(F * E * 4), *cal = malloc(crec), *m = calloc(1, meta); uint8_t *all = malloc(body), *rows = all + bits;
    if (!U || !D || !all) DIE("メモリが足りません");
    for (uint32_t z = 0; z < h.n_layer; z++) {
        const int il = (int) h.l[z].il;
        if (fread(cal, 1, crec, K) != crec) DIE("校正ファイルが短すぎます");
        const float *ae = cal, *sc = cal + F, *wx = sc + F, *cthr = wx + E, *bi = cthr + 16;
        float *xin = m, *out = m + E, *msc = m + 2 * E, *tu = msc + F, *td = msc + 2 * F;
        load(il, "ffn_up", U, E, F); load(il, "ffn_down", D, F, E);
        double *su = calloc(E, 8); double tot = 0;
        for (int64_t i = 0; i < F; i++) tot += ae[i];
        for (int64_t i = 0; i < F; i++) for (int64_t e = 0; e < E; e++) su[e] += (double) U[i * E + e] * U[i * E + e];
#pragma omp parallel for
        for (int64_t e = 0; e < E; e++) {
            double s = 0; for (int64_t i = 0; i < F; i++) s += (double) D[e * F + i] * D[e * F + i] * ae[i];
            out[e] = (float) sqrt(s / tot); xin[e] = (float) sqrt(su[e] / F);
        }
#pragma omp parallel
        {
            float *x = malloc(E * 4);
#pragma omp for
            for (int64_t i = 0; i < F; i++) {
                for (int64_t e = 0; e < E; e++) x[e] = U[i * E + e] / xin[e];
                tu[i] = quant(x, rows + i * E, (int) E);
                for (int64_t e = 0; e < E; e++) x[e] = D[e * F + i] / out[e];
                uint8_t *r = rows + i * E + E / 2;
                td[i] = quant(x, r, (int) E); msc[i] = sc[i];
            }
            free(x);
        }
        // ゲートの1bit版: (重み - 平均の行) / 列の大きさ の符号と、行ごとの倍率
        float *q = td + F, *mu = q + 16, *cr = mu + E, *ts = cr + E;
        memcpy(q, cthr, 64); memcpy(ts + F, bi, 2 * F * 4); memcpy(ts + 3 * F, bi + 2 * F, tail);
        load(il, "ffn_gate", U, E, F);
        double *s1 = calloc(E, 8), *s2 = calloc(E, 8), sw = 0;
        for (int64_t i = 0; i < F; i++) for (int64_t e = 0; e < E; e++) s1[e] += U[i * E + e];
        for (int64_t e = 0; e < E; e++) mu[e] = (float) (s1[e] / F);
        for (int64_t i = 0; i < F; i++) for (int64_t e = 0; e < E; e++) { const double v = U[i * E + e] - mu[e]; s2[e] += v * v; }
        for (int64_t e = 0; e < E; e++) { cr[e] = (float) sqrt(s2[e] / F); sw += (double) wx[e] * cr[e] * cr[e]; }
        memset(all, 0, bits);
#pragma omp parallel for
        for (int64_t b = 0; b < F / 32; b++) for (int j = 0; j < 32; j++) {
            const float *g = U + (b * 32 + j) * E;
            double t = 0;
            for (int64_t e = 0; e < E; e++) {
                const float v = (g[e] - mu[e]) / cr[e];
                t += fabsf(v) * wx[e] * cr[e] * cr[e];
                if (v >= 0) all[b * E * 4 + e / 8 * 32 + j] |= (uint8_t) (1 << (e % 8));
            }
            ts[b * 32 + j] = (float) (t / sw);
        }
        free(s1); free(s2);
        if (fwrite(m, 1, meta, O) != meta || fwrite(all, 1, body, O) != body) DIE("書き込めません (空き容量を確認)");
        free(su); printf("  %u/%u 層\n", z + 1, h.n_layer); fflush(stdout);
    }
    if (fclose(O)) DIE("書き込めません (空き容量を確認)");
    remove(v[3]);
    if (rename(tmp, v[3])) DIE("名前を変えられません");
    return 0;
}
