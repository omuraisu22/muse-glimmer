// cudart64_12.dll の代わりに置く、とても薄い DLL。64個の関数はそのまま本物 (cudart64_12r.dll) に渡す。
// 変えるのは「GPU で計算を始める」関数だけ: IQ2_XXS の計算を、自作の形式の計算に入れかえる。
// 環境変数 MUSE_TR に自作の計算のファイル (.cubin) がなければ、何も変えない。
// MUSE_TR_ALL=1: 注意の重みも自作の形式で、入れ物の中身は fast.cuh の並び (IQ1_S = 1.56bit の F15、IQ2_XXS = 2.06bit の F20、IQ3_XXS = 3.06bit の F30) とみなす。
//   GPU の重みは全部、入力側を回転してあるので、入力を int8 にする計算 (quantize_q8_1) も、回転つきのもの (rot_q8) に入れかえる。まとめて計算 (mmq) するときは quantize_mmq_q8_1 → rot_m1 / rot_m2
#include <windows.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#include <immintrin.h>
#include "../fine/fine.h"
#include "../part/part.h"
typedef struct { unsigned x, y, z; } dim3;
typedef struct { unsigned x, y, z; } uint3_;
typedef int (*launch_t)(const void *, dim3, dim3, void **, size_t, void *);
typedef void (*reg_t)(void **, const char *, char *, const char *, int, uint3_ *, uint3_ *, dim3 *, dim3 *, int *);
typedef int (__stdcall *cu_load_t)(void **, const void *);
typedef int (__stdcall *cu_get_t)(void **, void *, const char *);
typedef int (__stdcall *cu_launch_t)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
typedef int (__stdcall *cu_attr_t)(void *, int, int);
#define MAXK 2048
#define HT 8192  // 関数の場所 → K の番号 の早見表 (1語で 1,500回くらい調べるので、順番に探すと遅い)
static struct { const void * host; char * name; void * fn; unsigned smem; long long n; int nc, fused, mmq, type, quant, plain, norm, glu; } K[MAXK];  // nc: 1回に計算する語の数 (mul_mat_vec_q だけ)、plain: 回転していない重みの計算 (下の keep)
typedef struct { const void * x_bias, * gate, * gate_bias, * x_scale, * gate_scale; int glu_op; float glu_limit; const void * shared_up, * shared_gate; void * shared_dst; uint32_t stride; int bias_type; } fusion_t;  // ggml_cuda_mm_fusion_args_device と同じ並び
static void * fast[9], * fastg, * rot[5];
static struct { void * mv[9], * g, * w, * s; } F[3];  // 形式ごとの計算: 1〜8語、ゲート＋up、down の1語、注意の1語
#define S_ROWS 64  // 注意の1語の計算が、1つのまとまりで受け持つ行 (fast.cuh の RBS)
#define W_ROWS 128  // down の1語の計算が受け持つ行 (kernels.cu の RBW)
#define WIDE 4      // down (入力 19,968 個) で、一度に計算できる語の数。スレッドが多いので、レジスタが足りる数まで
 static long long nfast, nslow; static int all, skip;  // skip: 時間の内訳を調べるとき用 (MUSE_TR_SKIP)。1 = 重みの掛け算をしない、2 = 入力の回転もしない、3 = GPU の計算を何もしない
static struct { const void * f; dim3 g, b; size_t sm; const void * x, * ids; void * y; long long n[5]; int m[3]; int ok; } keep;  // 最後に回転した入力の、もとの頼まれ方。32語以上まとめて読むとき、CPU の層 (0〜10層) の FFN は GPU に送って計算される。この重みは回転していないので、掛け算の前に、回転なしの int8 に作り直す
static int nk, state;  // state: 0 まだ、1 入れかえる、-1 そのまま
static launch_t real_launch; static reg_t real_reg; static cu_launch_t cu_launch; static cu_attr_t cu_attr;
static CRITICAL_SECTION cs;
static void note(const char * f, const char * a, int v) {
    char p[1024]; DWORD n = GetEnvironmentVariableA("MUSE_TR_LOG", p, sizeof p); if (!n || n >= sizeof p) return;
    FILE * o = fopen(p, "a"); if (!o) return; fprintf(o, f, a, v); fclose(o);
}
static FARPROC real(const char * n) { HMODULE m = GetModuleHandleA("cudart64_12r.dll"); if (!m) m = LoadLibraryA("cudart64_12r.dll"); return m ? GetProcAddress(m, n) : 0; }
// 自作の形式にしたのは FFN の重みだけ。注意の重みは、もとの IQ2_XXS のまま計算する
static int is_wide(int n) { return n > 8192 && n <= FN_F && !(n & 255); }  // FFN の部品の数 (分け合いのときは、GPU の分だけなので 19,968 より少ない)
static int is_ffn(int nx, int nr) { return (nx == 6656 && is_wide(nr)) || (is_wide(nx) && nr == 6656); }
static int is_ours(int nx, int nr) { return is_ffn(nx, nr) || (all && ((nx == 6656 && nr == 4096) || (nx == 4096 && nr == 6656))); }
static int quant_kind(const char * n) {  // 入力を int8 にする計算。1: 1〜8語、2 と 3: まとめて計算する用 (倍率の置き方が2通り)、4 と 5: 3〜24語の k と v 用、6: 正規化のついでに int8 も書き出す計算 (1〜8語)
#define STARTS(x) !strncmp(n, x, sizeof(x) - 1)
    return STARTS("_Z13quantize_q8_1IfE") ? 1 : STARTS("_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0E") ? 2 : STARTS("_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0E") ? 3
        : STARTS("_Z21quantize_mmq_few_q8_1IfL18mmq_q8_1_ds_layout0ELb0ELb0E") ? 4 : STARTS("_Z21quantize_mmq_few_q8_1IfL18mmq_q8_1_ds_layout1ELb0ELb0E") ? 5 : STARTS("_Z12rms_norm_f32IfL") && strstr(n, "10block_q8_1E") ? 6 : 0;
}
static short ht[HT];  // 0 = なし、i + 1
static inline unsigned hash_(const void * p) { const uint64_t z = (uint64_t) (uintptr_t) p * 0x9E3779B97F4A7C15ull; return (unsigned) (z >> 51); }
static inline int find_(const void * p) { for (unsigned h = hash_(p);; h = (h + 1) & (HT - 1)) { const int i = ht[h]; if (!i) return -1; if (K[i - 1].host == p) return i - 1; } }
// 調べもの用: MUSE_TR_TRACE=ファイル なら、GPU の計算を始めた順番と、はじめの8つの引数を全部書き出す (MUSE_TR_TRACE_N 行まで)
#define MAXT 20000
static struct { const void * host; const char * name; } T_[MAXT]; static int nt_; static FILE * tf; static long tleft;
static void trace(const void * f, dim3 g, dim3 b, void ** a) {
    if (tleft <= 0) return;
    int i = 0; while (i < nt_ && T_[i].host != f) i++;
    fprintf(tf, "%.64s g=%u,%u,%u b=%u", i < nt_ ? T_[i].name : "?", g.x, g.y, g.z, b.x); for (int j = 0; j < 8 && !IsBadReadPtr(a[j], 8); j++) fprintf(tf, " %llx", *(unsigned long long *) a[j]); fputc('\n', tf); if (!--tleft) { fclose(tf); tf = 0; }
}
// 調べもの用: MUSE_TR_PROF=ファイル なら、MUSE_TR_PROF_FROM 回目からの MUSE_TR_PROF_N 回の計算について、GPU の中でかかった時間を、計算の種類ごとに足して書き出す
typedef int (__stdcall *cu_ev_t)();
static struct { void * e; const char * name; unsigned g, b; } * P_; static long pn_, pfrom, pcount; static int pstate; static cu_ev_t ev_new, ev_rec, ev_dt, ev_wait;
static void prof(const char * name, unsigned g, unsigned b, void * st) {
    static long at; if (pstate == 2 || (!pstate && pcount++ < pfrom)) return;
    if (!pstate) { HMODULE m = GetModuleHandleA("nvcuda.dll"); ev_new = (cu_ev_t) GetProcAddress(m, "cuEventCreate"); ev_rec = (cu_ev_t) GetProcAddress(m, "cuEventRecord"); ev_dt = (cu_ev_t) GetProcAddress(m, "cuEventElapsedTime"); ev_wait = (cu_ev_t) GetProcAddress(m, "cuEventSynchronize"); P_ = calloc((size_t) pn_ + 1, sizeof *P_); for (long i = 0; i <= pn_; i++) ev_new(&P_[i].e, 0u); pstate = 1; }
    const long i = at++; P_[i].name = name; P_[i].g = g; P_[i].b = b; ev_rec(P_[i].e, st); if (i < pn_) { return; }
    ev_wait(P_[i].e); pstate = 2; char p[1024]; GetEnvironmentVariableA("MUSE_TR_PROF", p, sizeof p); FILE * o = fopen(p, "w"); if (!o) return;
    for (long k = 0; k < pn_; k++) { float ms = 0; ev_dt(&ms, P_[k].e, P_[k + 1].e); fprintf(o, "%.4f %u %u %.90s\n", ms, P_[k].g, P_[k].b, P_[k].name ? P_[k].name : "?"); } fclose(o);
}
static const char * name_of(const void * f) { for (int i = 0; i < nt_; i++) if (T_[i].host == f) return T_[i].name; return "?"; }
// 「清書」で見張る計算。norm 1: 正規化 × 倍率 (注意や FFN の入力)、2: 正規化 × 倍率 ＋ 足し算 (注意や FFN の出口)。glu: silu(gate) × up
static int is_norm(const char * n) { return !strncmp(n, "_Z12rms_norm_f32IfLi1024ELi4ELb1ELb1ELb0E", 41) ? 1 : !strncmp(n, "_Z12rms_norm_f32IfLi1024ELi4ELb1ELb1ELb1E", 41) ? 2 : 0; }
static int is_glu(const char * n) { return !strncmp(n, "_Z21unary_gated_op_kernel", 25); }
static int is_plain(const char * n) { return !strncmp(n, "_Z9mul_mat_qIL9ggml_type10E", 27) || !strncmp(n, "_Z9mul_mat_qIL9ggml_type11E", 27); }  // q2_K と q3_K: CPU の層の FFN だけが使う型
static int is_kv(const char * n) { return !strncmp(n, "_Z13mul_mat_vec_qIL9ggml_type12E", 32) || !strncmp(n, "_Z13mul_mat_vec_qIL9ggml_type13E", 32); }  // k (Q4_K) と v (Q5_K) の、1〜2語の計算
static void * fkv[2];  // src/gpu/kv.cu
static int wanted(const char * n) {
    if (is_plain(n) || is_norm(n) || is_glu(n)) return 1;
    if (is_kv(n)) return 1;
    if (!strncmp(n, "_Z13mul_mat_vec_qIL9ggml_type1", 30) || !strncmp(n, "_Z17mul_mat_vec_q_moeIL9ggml_type1", 34)) { const char t = strstr(n, "ggml_type1")[10]; return (t == '6' || t == '8' || t == '9') && strstr(n, "ggml_type1")[11] == 'E'; }
    if (!strncmp(n, "_Z9mul_mat_qIL9ggml_type1", 25)) return (n[25] == '6' || n[25] == '8' || n[25] == '9') && n[26] == 'E';
    return !strncmp(n, "_Z24dequantize_block_iq2_xxsI", 29) || quant_kind(n);
}
__declspec(dllexport) void __cudaRegisterFunction(void ** h, const char * host, char * dev, const char * name, int tl, uint3_ * t, uint3_ * b, dim3 * bd, dim3 * gd, int * w) {
    if (!real_reg) real_reg = (reg_t) real("__cudaRegisterFunction");
    { static int on = -1; if (on < 0) { char o[8]; on = GetEnvironmentVariableA("MUSE_TR_TRACE", o, 8) != 0 || GetEnvironmentVariableA("MUSE_TR_PROF", o, 8) != 0; } if (on && nt_ < MAXT) { T_[nt_].host = host; T_[nt_++].name = _strdup(name); } }
    if (wanted(name) && nk >= MAXK) { fprintf(stderr, "MUSE_TR: 関数が多すぎます\n"); fflush(stderr); ExitProcess(78); }
    if (wanted(name) && find_(host) < 0) {
        K[nk].host = host; K[nk].name = _strdup(name);
        const char * t = strstr(name, "ggml_type1"); K[nk].type = t ? 10 + t[10] - '0' : 0; K[nk].quant = quant_kind(name); K[nk].plain = is_plain(name); K[nk].norm = is_norm(name); K[nk].glu = is_glu(name);
        if (!strncmp(name, "_Z13mul_mat_vec_qIL9ggml_type", 29)) { K[nk].nc = name[34] - '0'; K[nk].fused = name[38] == '1'; }
        K[nk].mmq = !strncmp(name, "_Z9mul_mat_qIL9ggml_type", 24);
        { unsigned h = hash_(host); while (ht[h]) h = (h + 1) & (HT - 1); ht[h] = (short) (nk + 1); }
        nk++;
    }
    real_reg(h, host, dev, name, tl, t, b, bd, gd, w);
}
// ---- 「清書」(src/fine/fine.c、src/gpu/fine.cu)。MUSE_FINE=ファイル があるときだけ
//   FFN の入力を CPU に渡す (fn_tap) → gate と up を計算 → 誤差が大きそうな部品を選ぶ (fn_pick) → down を計算 → 出力の大きさを覚える (fn_rms)
//   → そのあいだに CPU が足りない分を計算 → 次の層の FFN の入力を作る直前に足す (fn_add)。最後の2つの層は、次の正規化の直前に足す。MUSE_FINE_NOW=1 なら、どの層も FFN のすぐあと (次の正規化の直前) に足す
//   ggml は、GPU の計算の並びを録画して、次の語からはそのまま再生する。だから、ここで渡す場所や数は、いつ再生しても同じ意味になるものだけにする
static void * FP[3]; static int fine, flast, mm_last, nlw; static void * fk[9]; static unsigned long long d_cst[64], d_inv[64], d_side, d_rr, d_st, ho_d, be_d; static size_t RG; static float gain = 1.0f, glong = 4.0f; static int fnow; static volatile uint32_t * hs_;
static struct { const void * p; int l; } LW[128];
static struct { const float * x; long long s; int nt; unsigned long long mul; } yin;  // mul: 入力の正規化の倍率の場所 (層の見分けに使う)
static struct { unsigned long long p; int l; } NL[128]; static int nnl;
static struct { int on, layer, nt; size_t h; fn_lay L; } cj, made, pend;  // いま作っている仕事、FFN の出口を待っているもの、足すのを待っているもの
typedef int (__stdcall *cu_any_t)();
static int go_(void * k, unsigned gx, unsigned gy, unsigned bx, void * st, void ** p) { if (pn_) { static const char * nm[9] = { "fn_tap", "fn_pick", "fn_rms", "fn_add", "fn_flag", "fn_in", "fn_mid", "pt_mid", "pt_add" }; for (int i = 0; i < 9; i++) if (fk[i] == k) prof(nm[i], gx, gy, st); } const int e = cu_launch(k, gx, gy, 1, bx, 1, 1, 0, st, p, 0); if (e) { note("fine launch failed %s%d\n", "", e); fine = 0; } return e; }
// CPU の手伝い。ふだんは、ggml のスレッドが、次の仕事を待つあいだに計算する (muse_set_idle)。質問をまとめて読むときは、ggml のスレッドは寝ているので、自分のスレッドを起こす
#define NHELP 12
static int fth = 64; static volatile LONG hook_n[16 * 16], hon; static HANDLE hev; static DWORD WINAPI fine_logger(LPVOID a);
static void (* idle_)(int) = fn_idle; static int (* busy_)(void) = fn_busy;
static void hook(int ith) { if (ith >= 0 && ith < 16) hook_n[ith * 16]++; if (ith < fth) idle_(ith); }
static void awake_(void) { struct { ULONG v, c, s; } q = { 1, 1, 0 }; BOOL (WINAPI * f)(HANDLE, int, void *, DWORD) = (void *) GetProcAddress(GetModuleHandleA("kernel32.dll"), "SetThreadInformation"); if (f) f(GetCurrentThread(), 3, &q, sizeof q); }  // このスレッドの省電力をやめる (そのままだと、6倍くらい遅い)
static DWORD WINAPI helper(LPVOID a) { awake_(); const int i = 16 + (int) (intptr_t) a; for (;;) { WaitForSingleObject(hev, INFINITE); while (hon) { for (int k = 0; k < 64; k++) { idle_(i); _mm_pause(); } } } return 0; }
static DWORD WINAPI guard(LPVOID a) {
    (void) a; awake_(); LONG last = 0; int quiet = 0; HMODULE w = LoadLibraryA("winmm.dll"); unsigned (__stdcall *tb)(unsigned) = w ? (void *) GetProcAddress(w, "timeBeginPeriod") : 0; if (tb) tb(1);
    for (;;) {
        Sleep(1); LONG s = 0; for (int i = 0; i < 16; i++) s += hook_n[i * 16]; const int hooked = s != last; last = s;
        if (!hooked && busy_()) { quiet = 0; if (!hon) { hon = 1; SetEvent(hev); } } else if (hon && (hooked || ++quiet > 5)) { hon = 0; ResetEvent(hev); quiet = 0; }
    }
    return 0;
}
static void fine_setup(HMODULE m, void * mod, cu_get_t get) {
    char p[1024], o[32]; const DWORD z = GetEnvironmentVariableA("MUSE_FINE", p, sizeof p); if (!z || z >= sizeof p) return;
    cu_any_t alloc = (cu_any_t) GetProcAddress(m, "cuMemAlloc_v2"), host = (cu_any_t) GetProcAddress(m, "cuMemHostAlloc"), hdp = (cu_any_t) GetProcAddress(m, "cuMemHostGetDevicePointer_v2"), up = (cu_any_t) GetProcAddress(m, "cuMemcpyHtoD_v2"), mset = (cu_any_t) GetProcAddress(m, "cuMemsetD32_v2");
    static const char * fn[7] = { "fn_tap", "fn_pick", "fn_rms", "fn_add", "fn_flag", "fn_in", "fn_mid" }; int bad = !alloc || !host || !hdp || !up || !mset; for (int i = 0; i < 7; i++) bad += !!get(&fk[i], mod, fn[i]);
    bad += !!get(&FP[0], mod, "f15_mv1p") + !!get(&FP[1], mod, "f20_mv1p") + !!get(&FP[2], mod, "f30_mv1p"); if (GetEnvironmentVariableA("MUSE_FINE_SPLIT", o, sizeof o)) fk[5] = fk[6] = FP[0] = FP[1] = FP[2] = 0;  // 調べもの用: 計算をまとめない
    const int n = bad ? 0 : fn_open(p); if (!n) { fprintf(stderr, "MUSE_FINE: %s を読めません\n", p); fflush(stderr); ExitProcess(79); }
    for (int l = 0; l < 64; l++) if (FM.nb[l]) { static float ct[FN_F*2]; static uint16_t iv[FN_F]; memset(ct, 0, sizeof ct); memset(iv, 0, sizeof iv); for (int r = 0; r < FM.nb[l]*256; r++) { const int j = FM.perm[l][r]; if (j >= FN_F) { bad++; break; } iv[j] = (uint16_t) r; ct[2*j] = FM.cst[l][2*r]; ct[2*j + 1] = FM.cst[l][2*r + 1]; } flast = l; bad += !!alloc(&d_cst[l], sizeof ct + sizeof iv); if (!bad) { d_inv[l] = d_cst[l] + sizeof ct; bad += !!up(d_cst[l], ct, sizeof ct) + !!up(d_inv[l], iv, sizeof iv); } }
    void * h = 0, * u = 0; RG = fn_layout(FN_NT).size; bad += !!alloc(&d_side, (size_t) 2 * FN_F * 4) + !!alloc(&d_rr, (size_t) FN_RG * FN_NT * 4) + !!alloc(&d_st, (size_t) 256) + !!host(&h, RG * FN_RG, 2) + !!host(&u, (size_t) 4096, 2); if (!bad) bad += !!hdp(&ho_d, h, 0) + !!hdp(&be_d, u, 0) + !!mset(d_st, 0u, (size_t) 64);
    if (bad) { fprintf(stderr, "MUSE_FINE: GPU のメモリが足りません\n"); fflush(stderr); ExitProcess(79); }
    hs_ = (volatile uint32_t *) u + FN_HS/4; if (GetEnvironmentVariableA("MUSE_FINE_WAIT", o, sizeof o)) fn_hard = !atoi(o); if (GetEnvironmentVariableA("MUSE_FINE_NOW", o, sizeof o)) fnow = atoi(o); if (GetEnvironmentVariableA("MUSE_FINE_AHEAD", o, sizeof o)) fn_ahead = atoi(o); if (GetEnvironmentVariableA("MUSE_FINE_THREADS", o, sizeof o)) fth = atoi(o); memset(h, 0, RG * FN_RG); memset(u, 0, 4096); fn_start((uint8_t *) h, (fn_bell *) u); if (GetEnvironmentVariableA("MUSE_FINE_GAIN", o, sizeof o)) gain = (float) atof(o); if (GetEnvironmentVariableA("MUSE_FINE_LONG", o, sizeof o)) glong = (float) atof(o);
    HMODULE c = GetModuleHandleA("ggml-cpu-alderlake.dll"); void (*set)(void (*)(int), int (*)(void)) = c ? (void *) GetProcAddress(c, "muse_set_idle") : 0; if (set) set(hook, fn_busy);
    hev = CreateEventA(0, TRUE, FALSE, 0); for (int i = 0; i < NHELP; i++) CreateThread(0, 0, helper, (LPVOID) (intptr_t) i, 0, 0); HANDLE g = CreateThread(0, 0, guard, 0, 0, 0); if (g) SetThreadPriority(g, THREAD_PRIORITY_HIGHEST);
    CreateThread(0, 0, fine_logger, 0, 0, 0);
    fine = n; note("fine %s%d\n", set ? "" : "(no idle hook) ", n);
}
static int layer_of(const void * w) { for (int i = 0; i < nlw; i++) if (LW[i].p == w) return LW[i].l; if (nlw >= 128) return -1; int lo = 64; for (int l = 0; l < 64; l++) if (FM.nb[l] && l < lo) lo = l; if (FM.first) lo = FM.first; if (PM.first) lo = PM.first; LW[nlw].p = w; LW[nlw].l = lo + nlw/2; return LW[nlw++].l; }  // はじめて出てきた順に、2枚で1層
static void fine_tap(const void * w, const void * w2, int nt, void * st) {  // FFN の1枚目の掛け算の直前。w: gate、w2: いっしょに計算するときの up
    const int l = layer_of(w); if (w2) layer_of(w2); if (cj.on && l == cj.layer) return;  // 2枚目
    cj.on = 0; if (l >= 0 && l < 64 && !FM.nb[l]) return;  // 清書をしない層
    if (l < 0 || l >= 64 || nt < 1 || nt > FN_NT || yin.nt != nt || !yin.x) { note("fine skipped %s%d\n", "", l*10000 + nt*100 + yin.nt); return; }
    cj.on = 1; cj.layer = l; cj.nt = nt; cj.h = (size_t) (l % FN_RG) * RG; cj.L = fn_layout(nt); if (yin.mul && nnl < 128) { NL[nnl].p = yin.mul; NL[nnl++].l = l; }  // この正規化の次が、この層の FFN
    const void * x = yin.x; unsigned long long hy = ho_d + cj.h + cj.L.y, ht = ho_d + cj.h + cj.L.tag; long long s = yin.s; float idy = 1.0f/FM.dy[l]; uint32_t job = (uint32_t) l | (uint32_t) nt << 8; void * p[8] = { &x, &hy, &ht, &s, &idy, &d_st, &be_d, &job }; go_(fk[0], 26, (unsigned) nt, 256, st, p);
}
static float tau_of(int l, int nt) { return FM.tau[l]*gain*(nt > 8 ? glong : 1.0f); }
static void fine_pick(const void * g, const void * u, void * st) {
    if (!cj.on) return; unsigned long long tb = ho_d + cj.h + cj.L.tab, li = ho_d + cj.h + cj.L.list, c = d_cst[cj.layer], pm = d_inv[cj.layer]; int nt = cj.nt, sd = FN_F, cap = cj.L.cap; float tau = tau_of(cj.layer, nt);
    void * p[11] = { &g, &u, &c, &pm, &li, &tb, &nt, &sd, &cap, &tau, &d_st }; go_(fk[1], FN_F/256, 1, 256, st, p); made = cj; cj.on = 0;
}
static void fine_add(const void * x, int nt, void * st) {
    pend.on = 0; if (pend.nt != nt) { note("fine dropped %s%d\n", "", pend.nt*100 + nt); return; }
    unsigned long long h = ho_d + pend.h + pend.L.out, d = ho_d + pend.h + pend.L.done, rr = d_rr + (size_t) (pend.layer % FN_RG) * FN_NT * 4; long long s = FN_E; uint32_t lim = 3000000; unsigned long long hs = be_d + FN_HS; void * p[8] = { &x, &h, &d, &rr, &s, &d_st, &lim, &hs }; go_(fk[3], 26, (unsigned) nt, 256, st, p);
}
static void fine_flag(void * st) { if (!pend.on || fnow) return; unsigned long long hs = be_d + FN_HS; void * p[2] = { &d_st, &hs }; go_(fk[4], 1, 1, 32, st, p); }  // 次の層の注意の出口の計算の直前 (足すのは、その 60us くらいあと)
// まとめた計算。1〜8語の、注意や FFN の入力の正規化 (int8 つき) のかわりに、足す・正規化・回転・CPU に渡す、を1回で行う
typedef struct { unsigned long long x, dst, mul, q; long long sx; float eps; int add, tap, no; unsigned long long host, done, rr, st, hs; unsigned limit, job; unsigned long long hy, tag, bell; float idy, no2; } fn_in_t;
static int fine_in(void ** a, int nt, void * st) {
    if (!fk[5] || *(int *) a[2] != FN_E || *(int *) a[3] != 1 || *(int *) a[4] != 1 || nt < 1 || nt > 8) return 0;
    fn_in_t q; memset(&q, 0, sizeof q); q.x = *(unsigned long long *) a[0]; q.dst = *(unsigned long long *) a[1]; q.mul = *(unsigned long long *) a[9]; q.q = *(unsigned long long *) a[26]; q.sx = *(long long *) a[5]; q.eps = *(float *) a[8]; q.st = d_st; q.hs = be_d + FN_HS; q.limit = 3000000;
    if (pend.on && (fnow || mm_last == 'O' || pend.layer >= flast - 1)) { pend.on = 0; if (pend.nt == nt) { q.add = 1; q.host = ho_d + pend.h + pend.L.out; q.done = ho_d + pend.h + pend.L.done; q.rr = d_rr + (size_t) (pend.layer % FN_RG) * FN_NT * 4; } else note("fine dropped %s%d\n", "", pend.nt*100 + nt); }
    int l = -1; for (int i = 0; i < nnl; i++) if (NL[i].p == q.mul) { l = NL[i].l; break; }
    yin.x = (const float *) (uintptr_t) q.dst; yin.s = FN_E; yin.nt = nt; yin.mul = l < 0 ? q.mul : 0; cj.on = 0;
    if (l >= 0) { cj.on = 1; cj.layer = l; cj.nt = nt; cj.h = (size_t) (l % FN_RG) * RG; cj.L = fn_layout(nt); q.tap = 1; q.hy = ho_d + cj.h + cj.L.y; q.tag = ho_d + cj.h + cj.L.tag; q.bell = be_d; q.idy = 1.0f/FM.dy[l]; q.job = (unsigned) l | (unsigned) nt << 8; }
    void * p[1] = { &q }; return !go_(fk[5], (unsigned) nt, 1, 832, st, p);
}
static int fine_mid(void ** a, int nt, void * st) {  // FFN の出口の正規化と足し算のかわり
    if (!fk[6] || mm_last != 'D' || !made.on || *(int *) a[2] != FN_E || *(int *) a[3] != 1 || *(int *) a[4] != 1) return 0;
    unsigned long long rr = d_rr + (size_t) (made.layer % FN_RG) * FN_NT * 4; void * p[9] = { a[0], a[1], a[5], a[8], a[9], a[17], a[18], &rr, &d_st }; if (go_(fk[6], (unsigned) nt, 1, 832, st, p)) return 0; pend = made; made.on = 0; return 1;
}
static void fine_norm(int kind, void ** a, int nt, void * st) {  // 正規化の直前
    if (*(int *) a[2] != FN_E) return; const void * x = *(const void **) a[0];
    if (kind == 2 && mm_last == 'D' && made.on) {  // FFN の出口
        unsigned long long rr = d_rr + (size_t) (made.layer % FN_RG) * FN_NT * 4; long long s = FN_E; void * p[4] = { &x, &s, &rr, &d_st }; go_(fk[2], (unsigned) nt, 1, 256, st, p); pend = made; made.on = 0;
    } else if (kind == 1 && pend.on && (fnow || mm_last == 'O' || pend.layer >= flast - 1)) fine_add(x, nt, st);
}
// ---- 「分け合い」(src/part/part.c、src/gpu/fine.cu の pt_mid・pt_add)。MUSE_PART=ファイル があるときだけ。FFN の部品の一部は CPU だけが持つ (GPU の重みは、その分だけ行や列が少ない)
//   FFN の入力を CPU に渡す (fn_in か fn_tap) → GPU は自分の部品を、CPU は残りの部品を計算 → FFN の出口の正規化で、CPU の答えを待って足す (pt_mid か pt_add)
//   「あと足し」: CPU が、そのあと (GPU が次の層の注意を計算しているあいだ) に計算した分を、次の層の FFN の入力を作る直前に足す (fn_in か fn_add)。最後の2つの層の分は、次の正規化の直前に足す
static int part, plast; static size_t PRG; static unsigned long long po_d, pb_d; static struct { int on, layer, nt; size_t h; } late;
static DWORD WINAPI part_logger(LPVOID a) {
    (void) a; static double z[10]; double r[10]; uint32_t w[4] = { 0, 0, 0, 0 };
    for (;;) { Sleep(1000); pt_stat(r); const double n = r[0] - z[0], k = r[6] - z[6]; if (n < 2000) continue; const uint32_t a_ = hs_[0], b_ = hs_[1]; note("part: %s%d jobs", "", (int) r[0]); note(", %s%d us/job (1 word)", "", (int) ((r[7] - z[7])/(k > 0 ? k : 1))); note(", %s%d up", "", (int) ((r[4] - z[4])/n)); note(" %s%d down rows", "", (int) ((r[5] - z[5])/n)); note(", %s%d.x threads", "", (int) ((r[3] - z[3])/n)); note(", GPU waits %s%d us/job", "", (int) ((a_ - w[0])*0.128/n)); note(" in %s%d%% of jobs", "", (int) (100.0*(b_ - w[1])/n)); note("%s, timeouts at %d", "", (int) hs_[2]); { const uint32_t c_ = hs_[8], d_ = hs_[9]; const double m = r[8] - z[8]; if (m > 0) { note("; late %s%d us/job", "", (int) ((r[9] - z[9])/m)); note(", GPU waits %s%d us/job", "", (int) ((c_ - w[2])*0.128/m)); note(" in %s%d%%", "", (int) (100.0*(d_ - w[3])/m)); note("%s, timeouts at %d", "", (int) hs_[10]); } note("%s\n", "", 0); w[2] = c_; w[3] = d_; } w[0] = a_; w[1] = b_; memcpy(z, r, sizeof z); }
    return 0;
}
static void part_setup(HMODULE m, void * mod, cu_get_t get) {
    char p[1024], o[32]; const DWORD z = GetEnvironmentVariableA("MUSE_PART", p, sizeof p); if (!z || z >= sizeof p) return;
    cu_any_t alloc = (cu_any_t) GetProcAddress(m, "cuMemAlloc_v2"), host = (cu_any_t) GetProcAddress(m, "cuMemHostAlloc"), hdp = (cu_any_t) GetProcAddress(m, "cuMemHostGetDevicePointer_v2"), mset = (cu_any_t) GetProcAddress(m, "cuMemsetD32_v2");
    int bad = !alloc || !host || !hdp || !mset || !!get(&fk[0], mod, "fn_tap") || !!get(&fk[5], mod, "fn_in") || !!get(&fk[7], mod, "pt_mid") || !!get(&fk[8], mod, "pt_add") || !!get(&fk[3], mod, "fn_add"); if (GetEnvironmentVariableA("MUSE_PART_SPLIT", o, sizeof o)) fk[5] = fk[7] = 0;
    const int n = bad ? 0 : pt_open(p); if (!n) { fprintf(stderr, "MUSE_PART: %s を読めません\n", p); fflush(stderr); ExitProcess(79); }
    void * h = 0, * u = 0; PRG = pt_layout(PT_NT).size; bad += !!alloc(&d_st, (size_t) 256) + !!alloc(&d_rr, (size_t) PT_NT * 4) + !!host(&h, PRG * PT_RG, 2) + !!host(&u, (size_t) 4096, 2); if (!bad) bad += !!hdp(&po_d, h, 0) + !!hdp(&pb_d, u, 0) + !!mset(d_st, 0u, (size_t) 64) + !!mset(d_rr, 0x3f800000u, (size_t) PT_NT);
    { char r_[16]; const int m = GetEnvironmentVariableA("MUSE_PART_LATE", r_, sizeof r_) ? atoi(r_) & ~7 : PT_E; for (int l = 0; l < 64; l++) { if (PM.nr[l] > m) PM.nr[l] = m; if (PM.nc[l]) plast = l; } }  // 調べもの用: あと足しの数を減らす (大事な順に並んでいる)
    if (bad) { fprintf(stderr, "MUSE_PART: GPU のメモリが足りません\n"); fflush(stderr); ExitProcess(79); }
    memset(h, 0, PRG * PT_RG); memset(u, 0, 4096); hs_ = (volatile uint32_t *) u + FN_HS/4; if (GetEnvironmentVariableA("MUSE_PART_THREADS", o, sizeof o)) fth = atoi(o); if (GetEnvironmentVariableA("MUSE_PART_NAP", o, sizeof o)) pt_nap = atoi(o); pt_start((uint8_t *) h, (pt_bell *) u); idle_ = pt_idle; busy_ = pt_busy;
    HMODULE c = GetModuleHandleA("ggml-cpu-alderlake.dll"); void (*set)(void (*)(int), int (*)(void)) = c ? (void *) GetProcAddress(c, "muse_set_idle") : 0; if (set) set(hook, pt_busy);
    hev = CreateEventA(0, TRUE, FALSE, 0); for (int i = 0; i < NHELP; i++) CreateThread(0, 0, helper, (LPVOID) (intptr_t) i, 0, 0); HANDLE g = CreateThread(0, 0, guard, 0, 0, 0); if (g) SetThreadPriority(g, THREAD_PRIORITY_HIGHEST); CreateThread(0, 0, part_logger, 0, 0, 0);
    part = n; note("part %s%d layers\n", set ? "" : "(no idle hook) ", n);
}
static int part_in(void ** a, int nt, void * st) {  // 1〜8語の、注意や FFN の入力の正規化 ＋ 回転と int8 化 ＋ CPU に渡す
    if (!fk[5] || *(int *) a[2] != FN_E || *(int *) a[3] != 1 || *(int *) a[4] != 1 || nt < 1 || nt > 8) return 0;
    fn_in_t q; memset(&q, 0, sizeof q); q.x = *(unsigned long long *) a[0]; q.dst = *(unsigned long long *) a[1]; q.mul = *(unsigned long long *) a[9]; q.q = *(unsigned long long *) a[26]; q.sx = *(long long *) a[5]; q.eps = *(float *) a[8]; q.st = d_st; q.hs = pb_d + FN_HS; q.limit = 3000000;
    if (late.on && (mm_last == 'O' || late.layer >= plast - 1)) { if (late.nt != nt) { fprintf(stderr, "MUSE_PART: あと足しの語の数が合いません (%d、%d)\n", late.nt, nt); fflush(stderr); ExitProcess(79); } const pt_lay L = pt_layout(nt); late.on = 0; q.add = 2; q.host = po_d + late.h + L.out2; q.done = po_d + late.h + L.done2; q.rr = d_rr; }
    int l = -1; for (int i = 0; i < nnl; i++) if (NL[i].p == q.mul) { l = NL[i].l; break; }
    yin.x = (const float *) (uintptr_t) q.dst; yin.s = FN_E; yin.nt = nt; yin.mul = l < 0 ? q.mul : 0; cj.on = 0;
    if (l >= 0) { const pt_lay L = pt_layout(nt); cj.on = 1; cj.layer = l; cj.nt = nt; cj.h = (size_t) (l % PT_RG) * PRG; made = cj; q.tap = 1; q.hy = po_d + cj.h + L.y; q.tag = po_d + cj.h + L.tag; q.bell = pb_d; q.idy = 1.0f/PM.dy[l]; q.job = (unsigned) l | (unsigned) nt << 8; }
    void * p[1] = { &q }; return !go_(fk[5], (unsigned) nt, 1, 832, st, p);
}
static void part_tap(const void * w, const void * w2, int nt, void * st) {  // FFN の1枚目の掛け算の直前 (まとめた計算でまだ渡していないとき)
    const int l = layer_of(w); if (w2) layer_of(w2); if (cj.on && l == cj.layer) return; cj.on = 0; if (l < 0 || l >= 64 || !PM.nc[l]) return;
    if (nt < 1 || nt > PT_NT || yin.nt != nt || !yin.x) { fprintf(stderr, "MUSE_PART: 入力が見つかりません (%d層 %d語)\n", l, nt); fflush(stderr); ExitProcess(79); }
    const pt_lay L = pt_layout(nt); cj.on = 1; cj.layer = l; cj.nt = nt; cj.h = (size_t) (l % PT_RG) * PRG; made = cj; if (yin.mul && nnl < 128) { NL[nnl].p = yin.mul; NL[nnl++].l = l; }
    const void * x = yin.x; unsigned long long hy = po_d + cj.h + L.y, ht = po_d + cj.h + L.tag; long long s = yin.s; float idy = 1.0f/PM.dy[l]; uint32_t job = (uint32_t) l | (uint32_t) nt << 8; void * p[8] = { &x, &hy, &ht, &s, &idy, &d_st, &pb_d, &job }; go_(fk[0], 26, (unsigned) nt, 256, st, p);
}
static void part_done(void) { late.on = PM.nr[made.layer] > 0; late.layer = made.layer; late.nt = made.nt; late.h = made.h; made.on = cj.on = 0; }  // 部品の分を足し終わった
static int part_mid(void ** a, int nt, void * st) {  // FFN の出口の正規化と足し算のかわり
    if (!fk[7] || mm_last != 'D' || !made.on || made.nt != nt || nt > 8 || *(int *) a[2] != FN_E || *(int *) a[3] != 1 || *(int *) a[4] != 1) return 0;
    const pt_lay L = pt_layout(nt); struct { unsigned long long x, dst, mul, add, host, done, st, hs; long long sx, sa; float eps; uint32_t limit; } q = { *(unsigned long long *) a[0], *(unsigned long long *) a[1], *(unsigned long long *) a[9], *(unsigned long long *) a[17], po_d + made.h + L.out, po_d + made.h + L.done, d_st, pb_d + FN_HS, *(long long *) a[5], *(long long *) a[18], *(float *) a[8], 3000000 };
    void * p[1] = { &q }; if (go_(fk[7], (unsigned) nt, 1, 832, st, p)) return 0; part_done(); return 1;
}
static void part_norm(int kind, void ** a, int nt, void * st) {  // FFN の出口の正規化の直前 (まとめて読むとき)
    if (kind == 1 && late.on && (mm_last == 'O' || late.layer >= plast - 1) && *(int *) a[2] == FN_E) {  // あと足し
        if (late.nt != nt) { fprintf(stderr, "MUSE_PART: あと足しの語の数が合いません (%d、%d)\n", late.nt, nt); fflush(stderr); ExitProcess(79); }
        const void * x = *(const void **) a[0]; const pt_lay L = pt_layout(nt); unsigned long long h = po_d + late.h + L.out2, d = po_d + late.h + L.done2, hs = pb_d + FN_HS + 64; long long s = *(long long *) a[5]; uint32_t lim = 3000000; void * p[8] = { &x, &h, &d, &d_rr, &s, &d_st, &lim, &hs }; late.on = 0; go_(fk[3], 26, (unsigned) nt, 256, st, p); return;
    }
    if (kind != 2 || mm_last != 'D' || !made.on || *(int *) a[2] != FN_E) return; const void * x = *(const void **) a[0]; if (made.nt != nt) { fprintf(stderr, "MUSE_PART: 語の数が合いません (%d、%d)\n", made.nt, nt); fflush(stderr); ExitProcess(79); }
    const pt_lay L = pt_layout(nt); unsigned long long h = po_d + made.h + L.out, d = po_d + made.h + L.done, hs = pb_d + FN_HS; long long s = *(long long *) a[5]; uint32_t lim = 3000000; void * p[7] = { &x, &h, &d, &s, &d_st, &hs, &lim }; go_(fk[8], 26, (unsigned) nt, 256, st, p); part_done();
}
// ---- 単語選びの見渡しを GPU で行う (src/gpu/out.cu)。MUSE_GOUT=1 のときだけ。1bit の重みは、CPU 用のファイル (MUSE_OUT) のものを並べかえて使う (64MB)
#define ON_D 4608
#define ON_N 16
static int gout, outV, ffn_i = -1, ffn_n = 41; static void * ok_[4]; static unsigned long long on_B, on_mu, on_cr, on_ix, on_rs, on_z, on_lg, on_ck;
static void out_setup(HMODULE m, void * mod, cu_get_t get) {
    char o[8], p[1024]; if (!GetEnvironmentVariableA("MUSE_GOUT", o, sizeof o) || o[0] != '1' || !GetEnvironmentVariableA("MUSE_OUT", p, sizeof p)) return; if (GetEnvironmentVariableA("MUSE_GPU_FFN", o, sizeof o)) ffn_n = atoi(o);
    cu_any_t alloc = (cu_any_t) GetProcAddress(m, "cuMemAlloc_v2"), host = (cu_any_t) GetProcAddress(m, "cuMemHostAlloc"), hdp = (cu_any_t) GetProcAddress(m, "cuMemHostGetDevicePointer_v2"), up = (cu_any_t) GetProcAddress(m, "cuMemcpyHtoD_v2");
    static const char * fn[4] = { "fn_oz", "fn_os1", "fn_os2", "fn_os4" }; int bad = 0; for (int i = 0; i < 4; i++) bad += !!get(&ok_[i], mod, fn[i]);
    FILE * f = fopen(p, "rb"); uint32_t h[8]; if (!f || fread(h, 4, 8, f) != 8 || memcmp(h, "MUSEOUT3", 8) || h[3] != FN_E || h[4] != ON_D || h[2] % 32) bad++; HMODULE c = GetModuleHandleA("ggml-cpu-alderlake.dll"); void (*set)(const float *, const float *, int) = c ? (void *) GetProcAddress(c, "muse_set_gout") : 0; if (!set) bad++;
    if (!bad) {
        const size_t V = h[2], nf = (FN_E + 2*ON_D + V)*4, at = 4096 + (nf + 4095)/4096*4096, nb = V*ON_D/8; outV = (int) V; uint8_t * a = malloc(nf), * b = malloc(nb), * d = malloc(nb); void * lg = 0, * ck = 0; _fseeki64(f, 4096, SEEK_SET); bad += fread(a, 1, nf, f) != nf; _fseeki64(f, (long long) at, SEEK_SET); bad += fread(b, 1, nb, f) != nb;
        for (size_t k = 0; k < V/32; k++) for (int g = 0; g < 36; g++) for (int i = 0; i < 16; i++) for (int r = 0; r < 32; r++) d[((k*36 + g)*32 + r)*16 + i] = b[k*576*32 + (size_t) (16*g + i)*32 + r];
        const float * F = (const float *) a; bad += !!alloc(&on_B, nb) + !!alloc(&on_mu, nf) + !!alloc(&on_z, (size_t) 4912*ON_N) + !!host(&lg, V*4*ON_N, 2) + !!host(&ck, (size_t) 64*ON_N, 2); if (!bad) bad += !!up(on_B, d, nb) + !!up(on_mu, F, nf) + !!hdp(&on_lg, lg, 0) + !!hdp(&on_ck, ck, 0);
        on_cr = on_mu + FN_E*4; on_rs = on_cr + ON_D*4; on_ix = on_rs + V*4; free(a); free(b); free(d); if (!bad) { memset(ck, 0, 64*ON_N); set(lg, ck, ON_N); gout = 1; }
    }
    if (f) fclose(f); note("gout %s%d\n", bad ? "failed " : "", bad); if (bad) { fprintf(stderr, "MUSE_GOUT: 用意できませんでした\n"); fflush(stderr); ExitProcess(79); }
}
static void ffn_seen(const void * w, const void * w2) { static const void * P[256]; static int n; int i = 0; while (i < n && P[i] != w) i++; if (i == n && n < 255) { P[n++] = w; if (w2) P[n++] = w2; } ffn_i = i/2; }  // はじめて出てきた順に、2枚で1層
static void out_scan(const void * x, int n, void * st) {  // 最後の正規化のすぐあと
    ffn_i = -1; if (n < 1 || n > ON_N) return; long long s = FN_E; void * p[7] = { &x, &s, &on_mu, &on_cr, &on_ix, &on_z, &on_ck }; if (pn_) prof("fn_oz", 1, 1, st); int e = cu_launch(ok_[0], (unsigned) n, 1, 1, 256, 1, 1, 0, st, p, 0);
    for (int j = 0; j < n && !e; ) { const int k = n - j >= 4 ? 4 : n - j >= 2 ? 2 : 1; unsigned long long z = on_z + (size_t) 4912*j, o = on_lg + (size_t) outV*4*j; void * q[5] = { &on_B, &z, &on_rs, &o, &outV }; if (pn_) prof("fn_os", (unsigned) k, 1, st); e = cu_launch(ok_[k == 4 ? 3 : k], (unsigned) (outV + 255)/256, 1, 1, 256, 1, 1, 0, st, q, 0); j += k; }
    if (e) { note("gout launch failed %s%d\n", "", e); gout = 0; }
}
static void fine_log(void) { static double t; double r[11]; fn_stat(r); if (r[0] - t < 2000) return; static double z[11]; note("fine: %s%d jobs", "", (int) r[0]); note(", %s%d picked/word", "", (int) ((r[1] - z[1])/(r[2] - z[2]))); note(", %s%d us/job", "", (int) ((r[3] - z[3])/(r[0] - z[0]))); { static uint32_t w[2]; const uint32_t a = hs_[0], b = hs_[1]; note(", GPU waits %s%d us/job", "", (int) ((a - w[0])*0.128/(r[0] - z[0]))); note(" in %s%d%% of jobs", "", (int) (100.0*(b - w[1])/(r[0] - z[0]))); w[0] = a; w[1] = b; } note(", %s%d rows ahead", "", (int) ((r[5] - z[5])/(r[0] - z[0]))); note(", %s%d.x threads\n", "", (int) ((r[4] - z[4])/(r[0] - z[0]))); { const double k = r[7] - z[7] > 0 ? r[7] - z[7] : 1; note("    gave up %s%d%%", "", (int) (100*(r[6] - z[6])/(r[1] - z[1] + 1))); note("; single words: %s%d%% of jobs", "", (int) (100*(r[7] - z[7])/(r[0] - z[0]))); note(", %s%d picked", "", (int) ((r[9] - z[9])/k)); note(", gave up %s%d", "", (int) ((r[10] - z[10])/k)); note(", %s%d us\n", "", (int) ((r[8] - z[8])/k)); } memcpy(z, r, sizeof z); t = r[0]; }
static DWORD WINAPI fine_logger(LPVOID a) { (void) a; for (;;) { Sleep(1000); fine_log(); } return 0; }
static void setup(void) {
    char p[1024]; DWORD n = GetEnvironmentVariableA("MUSE_TR", p, sizeof p); int s = -1;
    if (n && n < sizeof p) {
        HMODULE m = GetModuleHandleA("nvcuda.dll"); FILE * f = fopen(p, "rb");
        cu_load_t load = m ? (cu_load_t) GetProcAddress(m, "cuModuleLoadData") : 0; cu_get_t get = m ? (cu_get_t) GetProcAddress(m, "cuModuleGetFunction") : 0;
        cu_launch = m ? (cu_launch_t) GetProcAddress(m, "cuLaunchKernel") : 0; cu_attr = m ? (cu_attr_t) GetProcAddress(m, "cuFuncSetAttribute") : 0;
        if (f && load && get && cu_launch && cu_attr) {
            fseek(f, 0, SEEK_END); long z = ftell(f); fseek(f, 0, SEEK_SET); char * d = (char *) malloc(z + 1); size_t g = fread(d, 1, z, f); d[g] = 0; void * mod = 0;
            int e = load(&mod, d); note("load %s: %d\n", p, e);
            if (!e) { char o[2], q[32]; const int ga = GetEnvironmentVariableA("MUSE_TR_ALL", o, 2); int bad = 0, want = 0;
                for (int i = 0; i < nk; i++) { if (K[i].quant || K[i].plain || K[i].norm || K[i].glu || (ga ? !K[i].mmq : K[i].type > 16)) continue; want++; e = get(&K[i].fn, mod, K[i].name); if (e) { bad++; note("missing %s: %d\n", K[i].name, e); } }
                note("functions %s%d\n", "", want - bad); s = want > bad ? 1 : -2; note("kernels %s%d\n", "", nk);
                if (ga) {
                    int miss = 0; static const char * fn[3] = { "f15", "f20", "f30" };
                    for (int t = 0; t < 3; t++) { for (int i = 1; i <= 8; i++) { sprintf(q, "%s_mv%d", fn[t], i); miss += !!get(&F[t].mv[i], mod, q); }
                        sprintf(q, "%s_mv1g", fn[t]); miss += !!get(&F[t].g, mod, q); sprintf(q, "%s_mv1w", fn[t]); miss += !!get(&F[t].w, mod, q); sprintf(q, "%s_mv1s", fn[t]); miss += !!get(&F[t].s, mod, q); }
                    miss += !!get(&rot[0], mod, "rot_q8") + !!get(&rot[1], mod, "rot_m1") + !!get(&rot[2], mod, "rot_m2") + !!get(&rot[3], mod, "rot_few1") + !!get(&rot[4], mod, "rot_few2"); all = 1; if (!GetEnvironmentVariableA("MUSE_KV_OLD", o, 2) && (get(&fkv[0], mod, "kv_q4") || get(&fkv[1], mod, "kv_q5"))) fkv[0] = fkv[1] = 0; if (!miss) { fine_setup(m, mod, get); if (!fine) part_setup(m, mod, get); out_setup(m, mod, get); }
                    note("all %s%d\n", "missing ", miss); if (miss) s = -2;
                } else if (!GetEnvironmentVariableA("MUSE_TR_SLOW", o, 2)) { for (int i = 1; i <= 8; i++) { sprintf(q, "tr3_mv%d", i); if (get(&fast[i], mod, q)) fast[i] = 0; } if (get(&fastg, mod, "tr3_mv1g")) fastg = 0; note("fast %s%d\n", "", !!fast[1] + !!fast[8] + !!fastg); }
            } else s = -2;
        } else s = -2;
        if (f) fclose(f);
        if (s == -2) { note("setup failed %s%d\n", p, (int) GetLastError()); fprintf(stderr, "MUSE_TR: 自作の計算を読み込めませんでした: %s\n", p); fflush(stderr); ExitProcess(77); }
    }
    { char o[1024], m[16]; const DWORD z = GetEnvironmentVariableA("MUSE_TR_TRACE", o, sizeof o); if (z && z < sizeof o) { tleft = GetEnvironmentVariableA("MUSE_TR_TRACE_N", m, 16) ? atol(m) : 20000; tf = fopen(o, "w"); if (!tf) tleft = 0; } }
    { char o[1024], m[16]; const DWORD z = GetEnvironmentVariableA("MUSE_TR_PROF", o, sizeof o); if (z && z < sizeof o) { pfrom = GetEnvironmentVariableA("MUSE_TR_PROF_FROM", m, 16) ? atol(m) : 300000; pn_ = GetEnvironmentVariableA("MUSE_TR_PROF_N", m, 16) ? atol(m) : 20000; } }
    { char o[16]; if (GetEnvironmentVariableA("MUSE_TR_EAT", o, 16)) {  // 調べもの用: GPU メモリをこれだけ (MiB) むだに取る。nvidia-smi の数字が頭打ちになるところが、使える上限
        HMODULE m = GetModuleHandleA("nvcuda.dll"); int (__stdcall *al)() = (void *) GetProcAddress(m, "cuMemAlloc_v2"), (__stdcall *ms)() = (void *) GetProcAddress(m, "cuMemsetD32_v2"); int got = 0; for (int i = 0; i < atoi(o)/16; i++) { unsigned long long d = 0; if (al(&d, (size_t) 16 << 20)) break; ms(d, 0u, (size_t) 4 << 20); got += 16; } note("eat %s%d MiB\n", "", got); } }
    { char o[4]; if (GetEnvironmentVariableA("MUSE_TR_SKIP", o, 4)) { skip = atoi(o); note("skip %s%d\n", "", skip); } }
    MemoryBarrier(); state = s;
}
__declspec(dllexport) int cudaLaunchKernel(const void * f, dim3 g, dim3 b, void ** a, size_t sm, void * stream) {
    if (!state) { EnterCriticalSection(&cs); if (!real_launch) real_launch = (launch_t) real("cudaLaunchKernel"); if (!state) setup(); LeaveCriticalSection(&cs); }
    if (skip == 3) return 0;
    if (tf) trace(f, g, b, a);
    if (pn_ && pstate < 2) prof(name_of(f), g.x, g.y, stream);
    const int i = state == 1 ? find_(f) : -1;
    if (i >= 0) do {
        if (skip && (skip == 2 || !K[i].quant)) return 0;
        if (K[i].norm) {
            if (fine && g.y == 1 && g.z == 1 && (K[i].quant == 6 ? all && fine_in(a, (int) g.x, stream) : K[i].norm == 2 && !K[i].quant && fine_mid(a, (int) g.x, stream))) return 0;
            if (part && g.y == 1 && g.z == 1 && (K[i].quant == 6 ? all && part_in(a, (int) g.x, stream) : K[i].norm == 2 && !K[i].quant && part_mid(a, (int) g.x, stream))) return 0;
            if (fine) fine_norm(K[i].norm, a, (int) g.x, stream); else if (part) part_norm(K[i].norm, a, (int) g.x, stream);
            if (gout && K[i].norm == 1 && mm_last == 'D' && ffn_i == ffn_n - 1 && *(int *) a[2] == FN_E && !K[i].quant) { const int e = real_launch(f, g, b, a, sm, stream); if (!e) out_scan(*(const void **) a[1], (int) g.x, stream); return e; }
            if (!K[i].quant) break;
        }
        if (K[i].glu) { if (part) cj.on = 0; if (fine && cj.on && *(int *) a[3] == cj.nt * FN_F) fine_pick(*(const void **) a[0], *(const void **) a[1], stream); break; }
        if (K[i].plain) {
            if (!all) break;
            if (!keep.ok || *(const void **) a[2] != (const void *) keep.y) { fprintf(stderr, "MUSE_TR: 回転なしの入力を作れません: %s\n", K[i].name); fflush(stderr); ExitProcess(78); }
            void * p[11] = { &keep.x, &keep.ids, &keep.y, &keep.n[0], &keep.n[1], &keep.n[2], &keep.n[3], &keep.n[4], &keep.m[0], &keep.m[1], &keep.m[2] };
            const int e = real_launch(keep.f, keep.g, keep.b, p, keep.sm, stream); if (e) return e;
            if (!K[i].n++) note("first plain %s %d\n", K[i].name, (int) keep.n[4]);
            break;
        }
        if (K[i].quant) {  // 入力の回転と int8 化
            if (!all) break;
            int e;
            if (K[i].quant == 6) {  // 正規化はそのまま計算して、int8 のほうだけ、回転したもので書き直す
                const int nc = *(int *) a[2]; if (nc != 6656 || g.y != 1 || g.z != 1) break;
                e = real_launch(f, g, b, a, sm, stream); if (e) return e;
                const long long n = nc; const unsigned ne1 = g.x; yin.x = *(const float **) a[1]; yin.s = nc; yin.nt = (int) ne1; yin.mul = *(unsigned long long *) a[9]; const uint3_ one = { 1, 0, 1 }; void * p[9] = { a[1], a[26], (void *) &n, (void *) &n, (void *) &n, (void *) &n, (void *) &n, (void *) &ne1, (void *) &one };
                e = cu_launch(rot[0], (unsigned) (n/256), ne1, 1, 256, 1, 1, 0, stream, p, 0); if (!K[i].n++) note("first norm rotation %s%d\n", "", (int) n);
            } else if (K[i].quant > 3) {
                const long long n = *(long long *) a[2]; if (g.z != 1 || b.x != 128 || (n != 6656 && n != 4096 && !is_wide((int) n))) break;
                void * p[5] = { a[0], a[1], a[2], a[3], a[6] };
                e = cu_launch(rot[K[i].quant - 1], g.x, g.y, 1, 128, 1, 1, 0, stream, p, 0); if (!K[i].n++) note("first few rotation %s%d\n", "", (int) n);
            } else if (K[i].quant > 1) {
                long long n = *(long long *) a[7], ne1 = *(int *) a[8]; if (g.z != 1 || *(void **) a[1] || (n != 6656 && n != 4096 && !is_wide((int) n))) break;
                if (n == FN_E) { yin.x = *(const float **) a[0]; yin.s = *(long long *) a[4]; yin.nt = (int) ne1; yin.mul = 0; }
                void * p[5] = { a[0], a[2], a[4], &n, &ne1 };
                keep.f = f; keep.g = g; keep.b = b; keep.sm = sm; keep.x = *(const void **) a[0]; keep.ids = 0; keep.y = *(void **) a[2]; for (int j = 0; j < 5; j++) keep.n[j] = *(long long *) a[3 + j]; for (int j = 0; j < 3; j++) keep.m[j] = *(int *) a[8 + j]; keep.ok = 1;
                e = cu_launch(rot[K[i].quant - 1], (unsigned) (n/256), (unsigned) ne1, 1, 256, 1, 1, 0, stream, p, 0); if (!K[i].n++) note("first batch rotation %s%d\n", "", (int) n);
            } else {
                const long long n = *(long long *) a[6]; if (g.z != 1 || (n != 6656 && n != 4096 && !is_wide((int) n))) break;
                if (n == FN_E) { yin.x = *(const float **) a[0]; yin.s = *(long long *) a[3]; yin.nt = (int) g.y; yin.mul = 0; }
                e = cu_launch(rot[0], g.x, g.y, 1, 256, 1, 1, 0, stream, a, 0); if (!K[i].n++) note("first rotation %s%d\n", "", (int) n);
            }
            if (e) { note("launch failed %s: %d\n", K[i].name, e); return 999; }
            return 0;
        }
        if (K[i].type == 12 || K[i].type == 13) {
            void * k = fkv[K[i].type - 12]; if (!all || !k || K[i].mmq || !K[i].nc || K[i].nc > 2 || K[i].fused || g.y != 1 || g.z != 1 || *(void **) a[2] || *(int *) a[5] || *(int *) a[6] != 6656 || *(int *) a[7] != 256) break;
            void * p[6] = { a[0], a[1], a[4], a[9], a[10], a[11] }; const int e = cu_launch(k, 16, (unsigned) K[i].nc, 1, 832, 1, 1, 0, stream, p, 0); if (!K[i].n++) note("first kv %s%d\n", "", K[i].type*10 + K[i].nc);
            if (e) { note("launch failed %s: %d\n", K[i].name, e); return 999; }
            return 0;
        }
        if (all && !K[i].mmq) {  // 1〜8語の掛け算
            if (!K[i].nc || !is_ours(*(int *) a[6], *(int *) a[7])) break;
            const fusion_t * u = (const fusion_t *) a[3]; const int fu = K[i].fused, t = K[i].type == 19 ? 0 : K[i].type == 16 ? 1 : 2;
            if (g.y != 1 || g.z != 1 || *(void **) a[2] || *(int *) a[5] || u->x_bias || u->gate_bias || u->x_scale || u->gate_scale || u->shared_up || (fu && (!u->gate || K[i].nc != 1))) { fprintf(stderr, "MUSE_TR: この形の計算はまだありません: %s\n", K[i].name); fflush(stderr); ExitProcess(78); }
            const void * x = *(void **) a[0], * y = *(void **) a[1], * gate = fu ? u->gate : 0; void * dst = *(void **) a[4]; const int nx = *(int *) a[6], nr = *(int *) a[7], n = K[i].nc, wide = nx > 8192, sm_ = n == 1 && !fu && !wide && nr <= 8192;
            int bpr = *(int *) a[9], nch = nx / 32, sy = *(int *) a[10], sd = *(int *) a[11], glu = fu ? u->glu_op : 0, nw = (nch + 31) / 32, e = 0; const int lim = wide ? WIDE : 8; const int isf = fine && nx == FN_E && nr == FN_F; unsigned long long side = isf && fu ? d_side : 0; if (isf) fine_tap(fu ? gate : x, fu ? x : 0, n, stream); if (part && nx == FN_E && nr > 8192) { part_tap(fu ? gate : x, fu ? x : 0, n, stream); if (fu) cj.on = 0; } if (gout && nx == FN_E && nr > 8192) ffn_seen(fu ? gate : x, fu ? x : 0); mm_last = nx == 4096 ? 'O' : nx > 8192 ? 'D' : nr > 8192 ? 'F' : 'Q'; if (fine && mm_last == 'O') fine_flag(stream);
            for (int j = 0; j < n && !e; j += lim) {
                const int nc = n - j < lim ? n - j : lim; const char * yj = (const char *) y + (size_t) j*sy*36; float * dj = (float *) dst + (size_t) j*sd;
                void * p[10] = { &x, &gate, &yj, &dj, &bpr, &nch, &sy, &sd, &glu, &side };
                if (isf && fu && FP[t] && cj.on) {  // 部品選びもいっしょに行う
                    struct { unsigned long long cst, inv, list, tab, st; float tau; int cap; } pk = { d_cst[cj.layer], d_inv[cj.layer], ho_d + cj.h + cj.L.list, ho_d + cj.h + cj.L.tab, d_st, tau_of(cj.layer, 1), cj.L.cap }; p[9] = &pk;
                    e = cu_launch(FP[t], nr / 256, 1, 1, 32, nw, 1, nw * 64 * 4 * 2, stream, p, 0); made = cj; cj.on = 0; continue;
                }
                e = cu_launch(fu ? F[t].g : sm_ ? F[t].s : wide && nc == 1 ? F[t].w : F[t].mv[nc], nr / (sm_ ? S_ROWS : wide && nc == 1 ? W_ROWS : 256), 1, 1, 32, nw, 1, nw * nc * 64 * 4 * (fu ? 2 : 1), stream, p, 0);
            }
            if (isf && fu && !e) fine_pick((const void *) (uintptr_t) d_side, (const void *) (uintptr_t) (d_side + FN_F * 4), stream);
            if (!K[i].n++) note("first launch %s %d\n", K[i].name, nx);
            if (e) { note("launch failed %s: %d\n", K[i].name, e); return 999; }
            return 0;
        }
        if (K[i].type > 16 && !all) break;
        if (K[i].mmq && all && is_ours(*(int *) a[15] * 256, *(int *) a[13])) { const int nx = *(int *) a[15] * 256, nr = *(int *) a[13]; if (fine && nx == FN_E && nr == FN_F) fine_tap(*(const void **) a[0], 0, yin.nt, stream); if (part && nx == FN_E && nr > 8192) part_tap(*(const void **) a[0], 0, yin.nt, stream); if (gout && nx == FN_E && nr > 8192) ffn_seen(*(const void **) a[0], 0); mm_last = nx == 4096 ? 'O' : nx > 8192 ? 'D' : nr > 8192 ? 'F' : 'Q'; if (fine && mm_last == 'O') fine_flag(stream); }
        if (!(K[i].nc ? is_ours(*(int *) a[6], *(int *) a[7]) : K[i].mmq ? is_ours(*(int *) a[15] * 256, *(int *) a[13]) : 0)) break;
        if (K[i].nc && g.y == 1 && g.z == 1 && (K[i].nc <= 4 || *(int *) a[6] <= 8192) && (K[i].fused ? fastg : fast[K[i].nc])) {  // 速い計算が使える形か
            const fusion_t * u = (const fusion_t *) a[3]; const int nx = *(int *) a[6], nr = *(int *) a[7], type = *(int *) a[5], fu = K[i].fused;
            if (!*(void **) a[2] && type == 0 && nr % 256 == 0 && nx <= 32768 && !u->x_bias && !u->gate_bias && !u->x_scale && !u->gate_scale && !u->shared_up && (!fu || u->gate)) {
                const void * x = *(void **) a[0], * y = *(void **) a[1], * gate = fu ? u->gate : 0; void * dst = *(void **) a[4];
                int bpr = *(int *) a[9], nch = nx / 32, sy = *(int *) a[10], sd = *(int *) a[11], glu = fu ? u->glu_op : 0, nw = (nch + 31) / 32;
                void * p[9] = { &x, &gate, &y, &dst, &bpr, &nch, &sy, &sd, &glu };
                int e = cu_launch(fu ? fastg : fast[K[i].nc], nr / 256, 1, 1, 32, nw, 1, nw * K[i].nc * 64 * 4 * (fu ? 2 : 1), stream, p, 0);
                if (e) { note("fast launch failed %s: %d\n", K[i].name, e); return 999; }
                if (!nfast++) note("first fast launch %s nc=%d\n", fu ? "fused" : "single", K[i].nc);
                return 0;
            }
        }
        if (!nslow++) note("first slow launch %s %d\n", K[i].name, (int) sm);
        if (!K[i].fn) { fprintf(stderr, "MUSE_TR: 計算がありません: %s\n", K[i].name); fflush(stderr); ExitProcess(78); }
        if (sm > 48 * 1024 && sm > K[i].smem) { cu_attr(K[i].fn, 8, (int) sm); K[i].smem = (unsigned) sm; }  // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        if (!K[i].n++) note("first use %s (%d)\n", K[i].name, (int) sm);
        int e = cu_launch(K[i].fn, g.x, g.y, g.z, b.x, b.y, b.z, (unsigned) sm, stream, a, 0);
        if (e) { note("launch failed %s: %d\n", K[i].name, e); return 999; }
        return 0;
    } while (0);
    return real_launch(f, g, b, a, sm, stream);
}
BOOL WINAPI DllMain(HINSTANCE h, DWORD r, LPVOID p) { if (r == DLL_PROCESS_ATTACH) InitializeCriticalSection(&cs); return TRUE; }
