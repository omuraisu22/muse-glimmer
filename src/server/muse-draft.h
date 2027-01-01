// 自作の下書き係 (EAGLE-3 の形、1層) を、まとめて速く計算する。llama.cpp の汎用の計算 (1回に3〜4つの計算グラフ) の代わり。
// 重みは下書き係の gguf をそのまま読む。計算は 8bit の整数のかけ算 (AVX-VNNI があれば使う)。
#pragma once
#include "ggml.h"
#include "gguf.h"
#include <immintrin.h>
#include <omp.h>
#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__AVXVNNI__)
#define MD_DP(s, a, b) _mm256_dpbusd_avx_epi32(s, a, b)
#elif defined(__AVX512VNNI__) && defined(__AVX512VL__)
#define MD_DP(s, a, b) _mm256_dpbusd_epi32(s, a, b)
#else
#define MD_DP(s, a, b) _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1)))
#endif

struct muse_draft {
    struct mat { int n = 0, rows = 0; int8_t * q = nullptr; float * s = nullptr; }; // rows 本、1本 n 個。32個ごとに倍率1つ
    struct vec8 { std::vector<int8_t> q; std::vector<float> s; };

    int E3 = 0, H = 0, FF = 0, NH = 0, KV = 0, HD = 0, NV = 0, NT = 0; // 入口、幅、FFN、頭、鍵の頭、頭の幅、下書きの単語数、本体の単語数
    int T = 14, WIN = 1024;
    std::vector<int64_t> d2t;
    std::vector<float> n1, n2, n3, n4;
    mat fc, q, k, v, o, gate, up, down, head, emb;
    std::vector<float> KS, VS;  // 位置ごとの鍵と中身 (位置 x KV x HD)
    std::vector<void *> mem;
    std::string err;

    ~muse_draft() { for (void * p : mem) { free_(p); } }
    static void * alloc_(size_t n) {
#ifdef _WIN32
        return _aligned_malloc(n, 64);
#else
        return aligned_alloc(64, (n + 63) / 64 * 64);
#endif
    }
    static void free_(void * p) {
#ifdef _WIN32
        _aligned_free(p);
#else
        free(p);
#endif
    }

    static void quant(const float * x, int n, int8_t * q, float * s) { // 32個ごと
        const __m256 sg = _mm256_set1_ps(-0.f);
        for (int b = 0; b < n / 32; b++, x += 32, q += 32) {
            __m256 m = _mm256_setzero_ps();
            for (int i = 0; i < 4; i++) { m = _mm256_max_ps(m, _mm256_andnot_ps(sg, _mm256_loadu_ps(x + 8 * i))); }
            float t[8]; _mm256_storeu_ps(t, m);
            const float a = *std::max_element(t, t + 8), d = a / 127.f;
            s[b] = d;
            const __m256 id = _mm256_set1_ps(a > 0 ? 127.f / a : 0.f);
            __m256i r[4];
            for (int i = 0; i < 4; i++) { r[i] = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 8 * i), id)); }
            const __m256i w = _mm256_packs_epi16(_mm256_packs_epi32(r[0], r[1]), _mm256_packs_epi32(r[2], r[3]));
            _mm256_storeu_si256((__m256i *) q, _mm256_permutevar8x32_epi32(w, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
        }
    }

    static inline float hsum(__m256 x) {
        __m128 a = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
        a = _mm_hadd_ps(a, a); a = _mm_hadd_ps(a, a);
        return _mm_cvtss_f32(a);
    }

    // 行 r と、入力 m 本 (X[i].q / .s) の内積を y[i][r] に入れる
    static inline void dot(const mat & w, int r, const vec8 * X, int m, float ** y) {
        const int nb = w.n / 32;
        const int8_t * a = w.q + (size_t) r * w.n; const float * sa = w.s + (size_t) r * nb;
        for (int i = 0; i < m; i++) {
            const int8_t * b = X[i].q.data(); const float * sb = X[i].s.data();
            __m256 acc = _mm256_setzero_ps(), ac2 = _mm256_setzero_ps();
            int z = 0;
            for (; z + 1 < nb; z += 2) {
                const __m256i x0 = _mm256_loadu_si256((const __m256i *) (b + 32 * z)), w0 = _mm256_loadu_si256((const __m256i *) (a + 32 * z));
                const __m256i x1 = _mm256_loadu_si256((const __m256i *) (b + 32 * z + 32)), w1 = _mm256_loadu_si256((const __m256i *) (a + 32 * z + 32));
                const __m256i d0 = MD_DP(_mm256_setzero_si256(), _mm256_sign_epi8(x0, x0), _mm256_sign_epi8(w0, x0));
                const __m256i d1 = MD_DP(_mm256_setzero_si256(), _mm256_sign_epi8(x1, x1), _mm256_sign_epi8(w1, x1));
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(sa[z] * sb[z]), acc);
                ac2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(sa[z + 1] * sb[z + 1]), ac2);
            }
            for (; z < nb; z++) {
                const __m256i x0 = _mm256_loadu_si256((const __m256i *) (b + 32 * z)), w0 = _mm256_loadu_si256((const __m256i *) (a + 32 * z));
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(MD_DP(_mm256_setzero_si256(), _mm256_sign_epi8(x0, x0), _mm256_sign_epi8(w0, x0))), _mm256_set1_ps(sa[z] * sb[z]), acc);
            }
            y[i][r] = hsum(_mm256_add_ps(acc, ac2));
        }
    }

    // ---- 読み込み
    bool load(const char * path, int n_ctx, int threads) {
        T = threads;
        ggml_context * ctx = nullptr;
        gguf_init_params gp = { true, &ctx };
        gguf_context * g = gguf_init_from_file(path, gp);
        if (!g) { err = "gguf を読めません"; return false; }
        FILE * f = ggml_fopen(path, "rb");
        auto get = [&](const char * n, std::vector<uint8_t> & b) -> ggml_tensor * {
            const int64_t i = gguf_find_tensor(g, n);
            ggml_tensor * t = ggml_get_tensor(ctx, n);
            if (i < 0 || !t) { err = std::string("無い: ") + n; return nullptr; }
            b.resize(ggml_nbytes(t));
            const int64_t at = (int64_t) (gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i));
#ifdef _WIN32
            _fseeki64(f, at, SEEK_SET);
#else
            fseeko(f, at, SEEK_SET);
#endif
            if (fread(b.data(), 1, b.size(), f) != b.size()) { err = std::string("読めない: ") + n; return nullptr; }
            return t;
        };
        auto vecf = [&](const char * n, std::vector<float> & o_) {
            std::vector<uint8_t> b; ggml_tensor * t = get(n, b);
            if (!t) { return; }
            if (t->type != GGML_TYPE_F32) { err = "型が違う"; return; }
            o_.resize(t->ne[0]); memcpy(o_.data(), b.data(), b.size());
        };
        auto m8 = [&](const char * n, mat & m) {
            std::vector<uint8_t> b; ggml_tensor * t = get(n, b);
            if (!t) { return; }
            m.n = (int) t->ne[0]; m.rows = (int) t->ne[1];
            if (m.n % 32) { err = "32の倍数でない"; return; }
            const size_t nb = (size_t) m.n / 32 * m.rows;
            m.q = (int8_t *) alloc_(nb * 32); m.s = (float *) alloc_(nb * 4); mem.push_back(m.q); mem.push_back(m.s);
            if (t->type == GGML_TYPE_Q8_0) {
                for (size_t i = 0; i < nb; i++) {
                    uint16_t h; memcpy(&h, b.data() + i * 34, 2); m.s[i] = _cvtsh_ss(h); memcpy(m.q + i * 32, b.data() + i * 34 + 2, 32);
                }
            } else if (t->type == GGML_TYPE_F16) {
                std::vector<float> x(m.n);
                for (int r = 0; r < m.rows; r++) {
                    const uint16_t * h = (const uint16_t *) b.data() + (size_t) r * m.n;
                    for (int i = 0; i < m.n; i += 8) { _mm256_storeu_ps(&x[i], _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (h + i)))); }
                    quant(x.data(), m.n, m.q + (size_t) r * m.n, m.s + (size_t) r * (m.n / 32));
                }
            } else { err = "型が違う"; }
        };
        m8("fc.weight", fc); m8("blk.0.attn_q.weight", q); m8("blk.0.attn_k.weight", k); m8("blk.0.attn_v.weight", v); m8("blk.0.attn_output.weight", o);
        m8("blk.0.ffn_gate.weight", gate); m8("blk.0.ffn_up.weight", up); m8("blk.0.ffn_down.weight", down); m8("output.weight", head); m8("token_embd.weight", emb);
        vecf("blk.0.attn_norm.weight", n1); vecf("blk.0.attn_norm_2.weight", n2); vecf("blk.0.ffn_norm.weight", n3); vecf("output_norm.weight", n4);
        { std::vector<uint8_t> b; if (ggml_tensor * t = get("d2t", b)) { d2t.resize(t->ne[0]); if (t->type == GGML_TYPE_I64) { memcpy(d2t.data(), b.data(), b.size()); } else { err = "d2t"; } } }
        const int64_t hc = gguf_find_key(g, "eagle3.attention.head_count"), hk = gguf_find_key(g, "eagle3.attention.head_count_kv");
        if (hc < 0 || hk < 0) { err = "頭の数が無い"; } else { NH = gguf_get_val_u32(g, hc); KV = gguf_get_val_u32(g, hk); }
        fclose(f); gguf_free(g); ggml_free(ctx);
        if (!err.empty()) { return false; }
        H = fc.rows; E3 = fc.n; FF = gate.rows; HD = H / NH; NV = head.rows; NT = emb.rows;
        if (q.n != 2 * H || k.rows != KV * HD || HD % 8 || (int) d2t.size() != NV) { err = "形が違う"; return false; }
        KS.assign((size_t) n_ctx * KV * HD, 0.f); VS = KS;
        if (const char * w = getenv("MUSE_DRAFT_WIN")) { WIN = atoi(w); }
        if (const char * w = getenv("MUSE_DRAFT_T")) { T = atoi(w); }
        return true;
    }

    static void nrm(const float * x, const float * w, int n, float * y) {
        double s = 0; for (int i = 0; i < n; i++) { s += (double) x[i] * x[i]; }
        const float r = 1.f / sqrtf((float) (s / n) + 1e-5f);
        for (int i = 0; i < n; i++) { y[i] = x[i] * r * w[i]; }
    }
    void rope(float * x, int heads, int pos) const {
        for (int j = 0; j < HD; j += 2) {
            const float t = pos * powf(10000.f, -(float) j / HD), c = cosf(t), s = sinf(t);
            for (int h = 0; h < heads; h++) {
                float * p = x + h * HD + j; const float a = p[0], b = p[1];
                p[0] = a * c - b * s; p[1] = a * s + b * c;
            }
        }
    }
    static __m256 expps(__m256 x) { // exp (相対誤差 1e-6 くらい)
        x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.f)), _mm256_set1_ps(88.f));
        const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(1.42860677e-6f), _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693145752f), x));
        __m256 p = _mm256_set1_ps(1.f / 720);
        for (float c : { 1.f / 120, 1.f / 24, 1.f / 6, .5f, 1.f, 1.f }) { p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c)); }
        return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), _mm256_slli_epi32(_mm256_cvtps_epi32(n), 23)));
    }

    struct row { int pos; int32_t tok; const float * feat; }; // feat: 本体の途中の値 (E3 個)。位置 pos、tok は位置 pos+1 の単語
    struct pick { int32_t id; float p; };

    std::atomic<int> cnt[64];
    std::vector<std::vector<float>> G, B1, B2, B3;
    std::vector<vec8> X1, X2;
    std::vector<float> lg;

    template <typename F> static void chunks(std::atomic<int> & c, int n, int step, F && f) {
        for (;;) { const int a = c.fetch_add(step, std::memory_order_relaxed); if (a >= n) { return; } f(a, std::min(n, a + step)); }
    }

    // たまった行 R を覚えて、最後の行から続けて最大 K 語を予想する (K = 0 なら覚えるだけ)。lo: 見てよい一番前の位置
    void run(const std::vector<row> & R, int lo, int K, float pmin, std::vector<pick> & out) {
        out.clear();
        const int m = (int) R.size();
        if (m == 0) { return; }
        auto fit = [&](std::vector<std::vector<float>> & a, int n, int d) { if ((int) a.size() < n) { a.resize(n); } for (int i = 0; i < n; i++) { if ((int) a[i].size() < d) { a[i].resize(d); } } };
        auto fit8 = [&](std::vector<vec8> & a, int n, int d) { if ((int) a.size() < n) { a.resize(n); } for (int i = 0; i < n; i++) { if ((int) a[i].q.size() < d) { a[i].q.resize(d); a[i].s.resize(d / 32); } } };
        fit(G, m, H); fit8(X1, m, E3); fit8(X2, m, std::max(2 * H, FF)); fit(B1, m, std::max(2 * H, FF)); fit(B2, m, std::max(H, FF)); fit(B3, m, std::max(H, FF));
        lg.resize(NV);
        for (auto & c : cnt) { c.store(0, std::memory_order_relaxed); }
        const int KD = KV * HD;
        bool stop = false; int step = 0;
        std::vector<float> h(H), x(H), qv(H), at(H), e(H), y(std::max(H, FF));
        std::vector<float *> pg(m), pk(m), pv(m); for (int i = 0; i < m; i++) { pg[i] = G[i].data(); pk[i] = &KS[(size_t) R[i].pos * KD]; pv[i] = &VS[(size_t) R[i].pos * KD]; }

        #pragma omp parallel num_threads(T)
        {
            const int me = omp_get_thread_num(), nt = omp_get_num_threads();
            (void) nt;
            chunks(cnt[0], m, 1, [&](int a, int b) { for (int i = a; i < b; i++) { quant(R[i].feat, E3, X1[i].q.data(), X1[i].s.data()); } });
            #pragma omp barrier
            chunks(cnt[1], H, 16, [&](int a, int b) { for (int r = a; r < b; r++) { dot(fc, r, X1.data(), m, pg.data()); } });
            #pragma omp barrier
            auto enter = [&](int i, int32_t tok, const float * g) { // 入口の2つをそろえて並べ、8bit にする
                float * c = B1[i].data(), t[4096];
                const int nb = H / 32; const int8_t * eq = emb.q + (size_t) tok * H; const float * es = emb.s + (size_t) tok * nb;
                for (int b = 0; b < nb; b++) { for (int z = 0; z < 32; z++) { t[b * 32 + z] = eq[b * 32 + z] * es[b]; } }
                nrm(t, n1.data(), H, c); nrm(g, n2.data(), H, c + H);
                quant(c, 2 * H, X2[i].q.data(), X2[i].s.data());
            };
            chunks(cnt[2], m, 1, [&](int a, int b) { for (int i = a; i < b; i++) { enter(i, R[i].tok, pg[i]); } });
            #pragma omp barrier
            chunks(cnt[3], 2 * KD, 16, [&](int a, int b) { for (int r = a; r < b; r++) { if (r < KD) { dot(k, r, X2.data(), m, pk.data()); } else { dot(v, r - KD, X2.data(), m, pv.data()); } } });
            #pragma omp barrier
            chunks(cnt[4], m, 4, [&](int a, int b) { for (int i = a; i < b; i++) { rope(pk[i], KV, R[i].pos); } });
            #pragma omp barrier
            if (K > 0) {
                int s = 0, pos = R[m - 1].pos;
                #pragma omp master
                { memcpy(h.data(), pg[m - 1], sizeof(float) * H); if (m > 1) { std::swap(X2[0], X2[m - 1]); } }
                #pragma omp barrier
                for (;; s++, pos++) {
                    const int C = 8 + (s % 6) * 9; // この語で使う数え係
                    if (s > 0) {
                        #pragma omp master
                        { enter(0, out.back().id, h.data()); for (int z = 0; z < 9; z++) { cnt[8 + ((s + 1) % 6) * 9 + z].store(0, std::memory_order_relaxed); } }
                        #pragma omp barrier
                        float * a_[1] = { &KS[(size_t) pos * KD] }, * b_[1] = { &VS[(size_t) pos * KD] };
                        chunks(cnt[C], 2 * KD, 32, [&](int a, int b) { for (int r = a; r < b; r++) { if (r < KD) { dot(k, r, X2.data(), 1, a_); } else { dot(v, r - KD, X2.data(), 1, b_); } } });
                    }
                    float * q_[1] = { qv.data() };
                    chunks(cnt[C + 1], H, 32, [&](int a, int b) { for (int r = a; r < b; r++) { dot(q, r, X2.data(), 1, q_); } });
                    #pragma omp barrier
                    #pragma omp master
                    { rope(qv.data(), NH, pos); if (s > 0) { rope(&KS[(size_t) pos * KD], KV, pos); } }
                    #pragma omp barrier
                    const int lo_ = std::max(lo, pos + 1 - WIN), L = pos + 1 - lo_;
                    chunks(cnt[C + 2], NH, 1, [&](int a, int b) {
                        static thread_local std::vector<float> w; w.resize(L + 8);
                        for (int z = a; z < b; z++) {
                            const int kh = z / (NH / KV); const float * qp = &qv[z * HD]; const float sc = 1.f / sqrtf((float) HD); float mx = -1e30f;
                            const float * kp = &KS[(size_t) lo_ * KD + kh * HD], * vp = &VS[(size_t) lo_ * KD + kh * HD];
                            for (int i = 0; i < L; i++) { __m256 t = _mm256_setzero_ps(); for (int j = 0; j < HD; j += 8) { t = _mm256_fmadd_ps(_mm256_loadu_ps(qp + j), _mm256_loadu_ps(kp + (size_t) i * KD + j), t); } w[i] = hsum(t) * sc; mx = std::max(mx, w[i]); }
                            float sum = 0; const __m256 vm = _mm256_set1_ps(mx); for (int i = 0; i < 8; i++) { w[L + i] = -1e30f; }
                            for (int i = 0; i < L; i += 8) { _mm256_storeu_ps(&w[i], expps(_mm256_sub_ps(_mm256_loadu_ps(&w[i]), vm))); }
                            for (int i = 0; i < L; i++) { sum += w[i]; }
                            float * ap = &at[z * HD]; std::fill(ap, ap + HD, 0.f); const float is = 1.f / sum;
                            for (int i = 0; i < L; i++) { const __m256 t = _mm256_set1_ps(w[i] * is); for (int j = 0; j < HD; j += 8) { _mm256_storeu_ps(ap + j, _mm256_fmadd_ps(t, _mm256_loadu_ps(vp + (size_t) i * KD + j), _mm256_loadu_ps(ap + j))); } }
                        }
                    });
                    #pragma omp barrier
                    #pragma omp master
                    { quant(at.data(), H, X2[0].q.data(), X2[0].s.data()); }
                    #pragma omp barrier
                    float * o_[1] = { B2[0].data() };
                    chunks(cnt[C + 3], H, 32, [&](int a, int b) { for (int r = a; r < b; r++) { dot(o, r, X2.data(), 1, o_); } });
                    #pragma omp barrier
                    #pragma omp master
                    { for (int i = 0; i < H; i++) { x[i] = h[i] + B2[0][i]; } nrm(x.data(), n3.data(), H, y.data()); quant(y.data(), H, X2[0].q.data(), X2[0].s.data()); }
                    #pragma omp barrier
                    float * g_[1] = { B1[0].data() }, * u_[1] = { B3[0].data() };
                    chunks(cnt[C + 4], FF, 32, [&](int a, int b) { for (int r = a; r < b; r++) { dot(gate, r, X2.data(), 1, g_); dot(up, r, X2.data(), 1, u_); } });
                    #pragma omp barrier
                    #pragma omp master
                    {
                        for (int i = 0; i < FF; i += 8) { const __m256 t = _mm256_loadu_ps(&B1[0][i]), one = _mm256_set1_ps(1.f); const __m256 sg = _mm256_div_ps(t, _mm256_add_ps(one, expps(_mm256_sub_ps(_mm256_setzero_ps(), t)))); _mm256_storeu_ps(&y[i], _mm256_mul_ps(sg, _mm256_loadu_ps(&B3[0][i]))); }
                        quant(y.data(), FF, X2[0].q.data(), X2[0].s.data());
                    }
                    #pragma omp barrier
                    chunks(cnt[C + 5], H, 16, [&](int a, int b) { for (int r = a; r < b; r++) { dot(down, r, X2.data(), 1, o_); } });
                    #pragma omp barrier
                    #pragma omp master
                    { for (int i = 0; i < H; i++) { h[i] = x[i] + B2[0][i]; } nrm(h.data(), n4.data(), H, y.data()); quant(y.data(), H, X2[0].q.data(), X2[0].s.data()); }
                    #pragma omp barrier
                    float * l_[1] = { lg.data() };
                    chunks(cnt[C + 6], NV, 256, [&](int a, int b) { for (int r = a; r < b; r++) { dot(head, r, X2.data(), 1, l_); } });
                    #pragma omp barrier
                    #pragma omp master
                    { // 上位10個の中での割合 (llama.cpp の数え方と同じ)
                        int id[10]; float val[10]; int n = 0;
                        for (int i = 0; i < NV; i++) {
                            if (n == 10 && lg[i] <= val[9]) { continue; }
                            int z = n < 10 ? n++ : 9; while (z > 0 && val[z - 1] < lg[i]) { val[z] = val[z - 1]; id[z] = id[z - 1]; z--; }
                            val[z] = lg[i]; id[z] = i;
                        }
                        float sum = 0; for (int i = 0; i < n; i++) { sum += expf(val[i] - val[0]); }
                        const float p = 1.f / sum;
                        if (p < pmin) { stop = true; } else { out.push_back({ (int32_t) d2t[id[0]], p }); if ((int) out.size() >= K) { stop = true; } }
                        step++;
                    }
                    #pragma omp barrier
                    if (stop) { break; }
                }
            }
            (void) me;
        }
    }
};
