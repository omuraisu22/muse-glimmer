// cudart64_12.dll の代わりに置く、とても薄い DLL。64個の関数はそのまま本物 (cudart64_12r.dll) に渡す。
// 変えるのは「GPU で計算を始める」関数だけ: IQ2_XXS の計算を、自作の形式の計算に入れかえる。
// 環境変数 MUSE_TR に自作の計算のファイル (.cubin) がなければ、何も変えない。
// MUSE_TR_ALL=1: 注意の重みも自作の形式で、入れ物の中身は fast.cuh の並び (IQ1_S = 1.56bit の F15、IQ2_XXS = 2.06bit の F20、IQ3_XXS = 3.06bit の F30) とみなす。
//   GPU の重みは全部、入力側を回転してあるので、入力を int8 にする計算 (quantize_q8_1) も、回転つきのもの (rot_q8) に入れかえる。まとめて計算 (mmq) するときは quantize_mmq_q8_1 → rot_m1 / rot_m2
#include <windows.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
typedef struct { unsigned x, y, z; } dim3;
typedef struct { unsigned x, y, z; } uint3_;
typedef int (*launch_t)(const void *, dim3, dim3, void **, size_t, void *);
typedef void (*reg_t)(void **, const char *, char *, const char *, int, uint3_ *, uint3_ *, dim3 *, dim3 *, int *);
typedef int (__stdcall *cu_load_t)(void **, const void *);
typedef int (__stdcall *cu_get_t)(void **, void *, const char *);
typedef int (__stdcall *cu_launch_t)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
typedef int (__stdcall *cu_attr_t)(void *, int, int);
#define MAXK 256
static struct { const void * host; char * name; void * fn; unsigned smem; long long n; int nc, fused, mmq, type, quant; } K[MAXK];  // nc: 1回に計算する語の数 (mul_mat_vec_q だけ)
typedef struct { const void * x_bias, * gate, * gate_bias, * x_scale, * gate_scale; int glu_op; float glu_limit; const void * shared_up, * shared_gate; void * shared_dst; uint32_t stride; int bias_type; } fusion_t;  // ggml_cuda_mm_fusion_args_device と同じ並び
static void * fast[9], * fastg, * rot[3];
static struct { void * mv[9], * g, * w, * s; } F[3];  // 形式ごとの計算: 1〜8語、ゲート＋up、down の1語、注意の1語
#define S_ROWS 64  // 注意の1語の計算が、1つのまとまりで受け持つ行 (fast.cuh の RBS)
#define W_ROWS 128  // down の1語の計算が受け持つ行 (kernels.cu の RBW)
#define WIDE 4      // down (入力 19,968 個) で、一度に計算できる語の数。スレッドが多いので、レジスタが足りる数まで
 static long long nfast, nslow; static int all;
static int nk, state;  // state: 0 まだ、1 入れかえる、-1 そのまま
static launch_t real_launch; static reg_t real_reg; static cu_launch_t cu_launch; static cu_attr_t cu_attr;
static CRITICAL_SECTION cs;
static void note(const char * f, const char * a, int v) {
    char p[1024]; DWORD n = GetEnvironmentVariableA("MUSE_TR_LOG", p, sizeof p); if (!n || n >= sizeof p) return;
    FILE * o = fopen(p, "a"); if (!o) return; fprintf(o, f, a, v); fclose(o);
}
static FARPROC real(const char * n) { HMODULE m = GetModuleHandleA("cudart64_12r.dll"); if (!m) m = LoadLibraryA("cudart64_12r.dll"); return m ? GetProcAddress(m, n) : 0; }
// 自作の形式にしたのは FFN の重みだけ。注意の重みは、もとの IQ2_XXS のまま計算する
static int is_ffn(int nx, int nr) { return (nx == 6656 && nr == 19968) || (nx == 19968 && nr == 6656); }
static int is_ours(int nx, int nr) { return is_ffn(nx, nr) || (all && ((nx == 6656 && nr == 4096) || (nx == 4096 && nr == 6656))); }
static int quant_kind(const char * n) {  // 入力を int8 にする計算。1: 1〜8語、2 と 3: まとめて計算する用 (倍率の置き方が2通り)
#define STARTS(x) !strncmp(n, x, sizeof(x) - 1)
    return STARTS("_Z13quantize_q8_1IfE") ? 1 : STARTS("_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0E") ? 2 : STARTS("_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0E") ? 3 : 0;
}
static int wanted(const char * n) {
    if (!strncmp(n, "_Z13mul_mat_vec_qIL9ggml_type1", 30) || !strncmp(n, "_Z17mul_mat_vec_q_moeIL9ggml_type1", 34)) { const char t = strstr(n, "ggml_type1")[10]; return (t == '6' || t == '8' || t == '9') && strstr(n, "ggml_type1")[11] == 'E'; }
    if (!strncmp(n, "_Z9mul_mat_qIL9ggml_type1", 25)) return (n[25] == '6' || n[25] == '8' || n[25] == '9') && n[26] == 'E';
    return !strncmp(n, "_Z24dequantize_block_iq2_xxsI", 29) || quant_kind(n);
}
__declspec(dllexport) void __cudaRegisterFunction(void ** h, const char * host, char * dev, const char * name, int tl, uint3_ * t, uint3_ * b, dim3 * bd, dim3 * gd, int * w) {
    if (!real_reg) real_reg = (reg_t) real("__cudaRegisterFunction");
    if (wanted(name) && nk < MAXK) {
        K[nk].host = host; K[nk].name = _strdup(name);
        const char * t = strstr(name, "ggml_type1"); K[nk].type = t ? 10 + t[10] - '0' : 0; K[nk].quant = quant_kind(name);
        if (!strncmp(name, "_Z13mul_mat_vec_qIL9ggml_type", 29)) { K[nk].nc = name[34] - '0'; K[nk].fused = name[38] == '1'; }
        K[nk].mmq = !strncmp(name, "_Z9mul_mat_qIL9ggml_type", 24);
        nk++;
    }
    real_reg(h, host, dev, name, tl, t, b, bd, gd, w);
}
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
                for (int i = 0; i < nk; i++) { if (K[i].quant || (ga ? !K[i].mmq : K[i].type > 16)) continue; want++; e = get(&K[i].fn, mod, K[i].name); if (e) { bad++; note("missing %s: %d\n", K[i].name, e); } }
                note("functions %s%d\n", "", want - bad); s = want > bad ? 1 : -2;
                if (ga) {
                    int miss = 0; static const char * fn[3] = { "f15", "f20", "f30" };
                    for (int t = 0; t < 3; t++) { for (int i = 1; i <= 8; i++) { sprintf(q, "%s_mv%d", fn[t], i); miss += !!get(&F[t].mv[i], mod, q); }
                        sprintf(q, "%s_mv1g", fn[t]); miss += !!get(&F[t].g, mod, q); sprintf(q, "%s_mv1w", fn[t]); miss += !!get(&F[t].w, mod, q); sprintf(q, "%s_mv1s", fn[t]); miss += !!get(&F[t].s, mod, q); }
                    miss += !!get(&rot[0], mod, "rot_q8") + !!get(&rot[1], mod, "rot_m1") + !!get(&rot[2], mod, "rot_m2"); all = 1;
                    note("all %s%d\n", "missing ", miss); if (miss) s = -2;
                } else if (!GetEnvironmentVariableA("MUSE_TR_SLOW", o, 2)) { for (int i = 1; i <= 8; i++) { sprintf(q, "tr3_mv%d", i); if (get(&fast[i], mod, q)) fast[i] = 0; } if (get(&fastg, mod, "tr3_mv1g")) fastg = 0; note("fast %s%d\n", "", !!fast[1] + !!fast[8] + !!fastg); }
            } else s = -2;
        } else s = -2;
        if (f) fclose(f);
        if (s == -2) { note("setup failed %s%d\n", p, (int) GetLastError()); fprintf(stderr, "MUSE_TR: 自作の計算を読み込めませんでした: %s\n", p); fflush(stderr); ExitProcess(77); }
    }
    MemoryBarrier(); state = s;
}
__declspec(dllexport) int cudaLaunchKernel(const void * f, dim3 g, dim3 b, void ** a, size_t sm, void * stream) {
    if (!state) { EnterCriticalSection(&cs); if (!real_launch) real_launch = (launch_t) real("cudaLaunchKernel"); if (!state) setup(); LeaveCriticalSection(&cs); }
    if (state == 1) for (int i = 0; i < nk; i++) if (K[i].host == f) {
        if (K[i].quant) {  // 入力の回転と int8 化
            if (!all) break;
            int e;
            if (K[i].quant > 1) {
                long long n = *(long long *) a[7], ne1 = *(int *) a[8]; if (g.z != 1 || *(void **) a[1] || (n != 6656 && n != 4096 && n != 19968)) break;
                void * p[5] = { a[0], a[2], a[4], &n, &ne1 };
                e = cu_launch(rot[K[i].quant - 1], (unsigned) (n/256), (unsigned) ne1, 1, 256, 1, 1, 0, stream, p, 0); if (!K[i].n++) note("first batch rotation %s%d\n", "", (int) n);
            } else {
                const long long n = *(long long *) a[6]; if (g.z != 1 || (n != 6656 && n != 4096 && n != 19968)) break;
                e = cu_launch(rot[0], g.x, g.y, 1, 256, 1, 1, 0, stream, a, 0); if (!K[i].n++) note("first rotation %s%d\n", "", (int) n);
            }
            if (e) { note("launch failed %s: %d\n", K[i].name, e); return 999; }
            return 0;
        }
        if (all && !K[i].mmq) {  // 1〜8語の掛け算
            if (!K[i].nc || !is_ours(*(int *) a[6], *(int *) a[7])) break;
            const fusion_t * u = (const fusion_t *) a[3]; const int fu = K[i].fused, t = K[i].type == 19 ? 0 : K[i].type == 16 ? 1 : 2;
            if (g.y != 1 || g.z != 1 || *(void **) a[2] || *(int *) a[5] || u->x_bias || u->gate_bias || u->x_scale || u->gate_scale || u->shared_up || (fu && (!u->gate || K[i].nc != 1))) { fprintf(stderr, "MUSE_TR: この形の計算はまだありません: %s\n", K[i].name); fflush(stderr); ExitProcess(78); }
            const void * x = *(void **) a[0], * y = *(void **) a[1], * gate = fu ? u->gate : 0; void * dst = *(void **) a[4]; const int nx = *(int *) a[6], nr = *(int *) a[7], n = K[i].nc, wide = nx > 8192, sm_ = n == 1 && !fu && !wide && nr <= 8192;
            int bpr = *(int *) a[9], nch = nx / 32, sy = *(int *) a[10], sd = *(int *) a[11], glu = fu ? u->glu_op : 0, nw = (nch + 31) / 32, e = 0; const int lim = wide ? WIDE : 8;
            for (int j = 0; j < n && !e; j += lim) {
                const int nc = n - j < lim ? n - j : lim; const char * yj = (const char *) y + (size_t) j*sy*36; float * dj = (float *) dst + (size_t) j*sd;
                void * p[9] = { &x, &gate, &yj, &dj, &bpr, &nch, &sy, &sd, &glu };
                e = cu_launch(fu ? F[t].g : sm_ ? F[t].s : wide && nc == 1 ? F[t].w : F[t].mv[nc], nr / (sm_ ? S_ROWS : wide && nc == 1 ? W_ROWS : 256), 1, 1, 32, nw, 1, nw * nc * 64 * 4 * (fu ? 2 : 1), stream, p, 0);
            }
            if (!K[i].n++) note("first launch %s %d\n", K[i].name, nx);
            if (e) { note("launch failed %s: %d\n", K[i].name, e); return 999; }
            return 0;
        }
        if (K[i].type > 16 && !all) break;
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
    }
    return real_launch(f, g, b, a, sm, stream);
}
BOOL WINAPI DllMain(HINSTANCE h, DWORD r, LPVOID p) { if (r == DLL_PROCESS_ATTACH) InitializeCriticalSection(&cs); return TRUE; }
