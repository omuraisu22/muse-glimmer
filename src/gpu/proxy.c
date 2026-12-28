// cudart64_12.dll の代わりに置く、とても薄い DLL。64個の関数はそのまま本物 (cudart64_12r.dll) に渡す。
// 変えるのは「GPU で計算を始める」関数だけ: IQ2_XXS の計算を、自作の形式の計算に入れかえる。
// 環境変数 MUSE_TR に自作の計算のファイル (.cubin) がなければ、何も変えない。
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
static struct { const void * host; char * name; void * fn; unsigned smem; long long n; int nc, fused, mmq; } K[MAXK];  // nc: 1回に計算する語の数 (mul_mat_vec_q だけ)
typedef struct { const void * x_bias, * gate, * gate_bias, * x_scale, * gate_scale; int glu_op; float glu_limit; const void * shared_up, * shared_gate; void * shared_dst; uint32_t stride; int bias_type; } fusion_t;  // ggml_cuda_mm_fusion_args_device と同じ並び
static void * fast[9], * fastg; static long long nfast, nslow;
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
static int wanted(const char * n) {
    return !strncmp(n, "_Z13mul_mat_vec_qIL9ggml_type16E", 32) || !strncmp(n, "_Z9mul_mat_qIL9ggml_type16E", 27) || !strncmp(n, "_Z24dequantize_block_iq2_xxsI", 29) || !strncmp(n, "_Z17mul_mat_vec_q_moeIL9ggml_type16E", 36);
}
__declspec(dllexport) void __cudaRegisterFunction(void ** h, const char * host, char * dev, const char * name, int tl, uint3_ * t, uint3_ * b, dim3 * bd, dim3 * gd, int * w) {
    if (!real_reg) real_reg = (reg_t) real("__cudaRegisterFunction");
    if (wanted(name) && nk < MAXK) {
        K[nk].host = host; K[nk].name = _strdup(name);
        if (!strncmp(name, "_Z13mul_mat_vec_qIL9ggml_type16ELi", 34)) { K[nk].nc = name[34] - '0'; K[nk].fused = name[38] == '1'; }
        K[nk].mmq = !strncmp(name, "_Z9mul_mat_qIL9ggml_type16E", 27);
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
            if (!e) { int bad = 0; for (int i = 0; i < nk; i++) { e = get(&K[i].fn, mod, K[i].name); if (e) { bad++; note("missing %s: %d\n", K[i].name, e); } } note("functions %s%d\n", "", nk - bad); s = nk > bad ? 1 : -2;
                char o[2]; if (!GetEnvironmentVariableA("MUSE_TR_SLOW", o, 2)) { char q[32]; for (int i = 1; i <= 8; i++) { sprintf(q, "tr3_mv%d", i); if (get(&fast[i], mod, q)) fast[i] = 0; } if (get(&fastg, mod, "tr3_mv1g")) fastg = 0; note("fast %s%d\n", "", !!fast[1] + !!fast[8] + !!fastg); } } else s = -2;
        } else s = -2;
        if (f) fclose(f);
        if (s == -2) { note("setup failed %s%d\n", p, (int) GetLastError()); fprintf(stderr, "MUSE_TR: 自作の計算を読み込めませんでした: %s\n", p); fflush(stderr); ExitProcess(77); }
    }
    MemoryBarrier(); state = s;
}
__declspec(dllexport) int cudaLaunchKernel(const void * f, dim3 g, dim3 b, void ** a, size_t sm, void * stream) {
    if (!state) { EnterCriticalSection(&cs); if (!real_launch) real_launch = (launch_t) real("cudaLaunchKernel"); if (!state) setup(); LeaveCriticalSection(&cs); }
    if (state == 1) for (int i = 0; i < nk; i++) if (K[i].host == f) {
        if (!(K[i].nc ? is_ffn(*(int *) a[6], *(int *) a[7]) : K[i].mmq ? is_ffn(*(int *) a[15] * 256, *(int *) a[13]) : 0)) break;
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
