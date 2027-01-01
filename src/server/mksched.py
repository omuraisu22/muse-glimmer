# ggml-backend.cpp の段取り係 (scheduler) だけを取り出して、時間の記録を足す。ほかの部分は公式の ggml-base.dll を使う
import re
s=open('/home/claude/lc/ggml/src/ggml-backend.cpp').read(); L=s.split('\n')
a=next(i for i,x in enumerate(L) if x=='// scheduler'); b=next(i for i,x in enumerate(L) if x=='// utils')
head=[]
for x in L:
    if x.startswith('#include'): head.append(x)
def fn(name):
    i=next(i for i,x in enumerate(L) if name in x and x.startswith('static')); j=i
    while L[j]!='}': j+=1
    return '\n'.join(L[i:j+1])
body='\n'.join(L[a:b])
pre=[fn('void ggml_backend_graph_optimize('),fn('ggml_dup_tensor_layout('),fn('ggml_is_view_op(')]
def r(x,y):
    global body
    assert body.count(x)==1,(body.count(x),x); body=body.replace(x,y)
r('''    int prev_backend_id = -1;

    for (int split_id = 0;''','''    int prev_backend_id = -1;
    ms_rec * ms = ms_get(sched, sched->n_splits, splits[0].graph.n_nodes ? splits[0].graph.nodes[0]->ne[1] : 0);

    for (int split_id = 0;''')
r('''        ggml_backend_t split_backend = sched->backends[split_backend_id];

        // ensure the previous''','''        ggml_backend_t split_backend = sched->backends[split_backend_id];
        const double ms0 = ms ? ms_now() : 0;

        // ensure the previous''')
r('''        if (!sched->callback_eval) {
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
''','''        const double ms1 = ms ? ms_now() : 0;
        if (!sched->callback_eval) {
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
            if (ms) { const double t = ms_now(); auto & z = ms->v[split_id]; z.wait += ms1 - ms0; z.run += t - ms1; z.gpu = ggml_backend_dev_type(ggml_backend_get_device(split_backend)) != GGML_BACKEND_DEVICE_TYPE_CPU; z.nodes = split->graph.n_nodes; z.first = split->graph.nodes[0]->name; ms_end = t; }
''')
r('''void ggml_backend_sched_synchronize(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
    }
''','''void ggml_backend_sched_synchronize(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
    }
    ms_done();
''')
r('''        // record the event of this split
        if (sched->events[split_backend_id]''','''        ms_warm(sched, split_id);

        // record the event of this split
        if (sched->events[split_backend_id]''')
warm='''
// ---- MUSE: GPU に計算を頼んだあと、CPU が待っている間に、次に CPU が使う重みをキャッシュへ読み込んでおく (MUSE_WARM=0 で切る、数字はスレッド数)
static void ms_warm(ggml_backend_sched_t sched, int i) {
    static const int th = []() { const char * e = getenv("MUSE_WARM"); return e ? atoi(e) : 14; }();
    static void (*fn)(int, int, int) = nullptr; static bool look = false;
    if (th <= 0 || i + 1 >= sched->n_splits || sched->n_splits < 8) { return; }
    struct ggml_backend_sched_split * a = &sched->splits[i], * b = &sched->splits[i + 1];
    ggml_backend_dev_t da = ggml_backend_get_device(sched->backends[a->backend_id]), db = ggml_backend_get_device(sched->backends[b->backend_id]);
    if (ggml_backend_dev_type(da) == GGML_BACKEND_DEVICE_TYPE_CPU || ggml_backend_dev_type(db) != GGML_BACKEND_DEVICE_TYPE_CPU) { return; }
    if (!look) { look = true; fn = (void (*)(int, int, int)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(db), "muse_warm"); }
    const struct ggml_tensor * t = b->graph.nodes[0];
    if (!fn || t->ne[1] > 8) { return; }
    int il = -1;
    if (sscanf(t->name, "ffn_gate-%d", &il) == 1) { fn(il, th, 0); } else if (i + 2 == sched->n_splits) { fn(-1, th, 0); }
}
'''
body=body.replace('static enum ggml_status ggml_backend_sched_compute_splits(',warm+'\nstatic enum ggml_status ggml_backend_sched_compute_splits(',1)
prof='''
// ---- MUSE: 区切りごとの時間の記録 (MUSE_SPLIT_LOG にファイル名を入れたときだけ)
#include <map>
#include <string>
struct ms_split { double wait = 0, run = 0; bool gpu = false; int nodes = 0; std::string first; };
struct ms_rec { long long n = 0, tok = 0; double tail = 0, all = 0; std::vector<ms_split> v; };
static std::map<std::pair<const void *, long long>, ms_rec> ms_all;
static ms_rec * ms_cur = nullptr; static double ms_end = 0, ms_beg = 0; static long long ms_total = 0;
static double ms_now() { return ggml_time_us() / 1000.0; }
static ms_rec * ms_get(const void * sched, int n_splits, long long tok) {
    static const char * log = getenv("MUSE_SPLIT_LOG");
    if (!log || n_splits < 8) { return nullptr; }
    auto & r = ms_all[{ sched, tok * 1000 + n_splits }];
    if ((int) r.v.size() != n_splits) { r = ms_rec(); r.v.resize(n_splits); }
    r.tok = tok; r.n++; ms_cur = &r; ms_beg = ms_now();
    return &r;
}
static void ms_done() {
    if (!ms_cur) { return; }
    const double t = ms_now(); ms_cur->tail += t - ms_end; ms_cur->all += t - ms_beg; ms_cur = nullptr;
    if (++ms_total % 50) { return; }
    FILE * f = fopen(getenv("MUSE_SPLIT_LOG"), "w"); if (!f) { return; }
    for (auto & [k, r] : ms_all) {
        fprintf(f, "== 語 %lld 回数 %lld 全部 %.2f 最後の待ち %.2f\\n", r.tok, r.n, r.all / r.n, r.tail / r.n);
        int i = 0; for (auto & z : r.v) { fprintf(f, "%2d %s 待ち %.3f 計算 %.3f 個数 %d %s\\n", i++, z.gpu ? "GPU" : "CPU", z.wait / r.n, z.run / r.n, z.nodes, z.first.c_str()); }
    }
    fclose(f);
}
'''
head=[h for h in head if 'windows.h' not in h and 'sysctl' not in h]
open('/home/claude/lc/src/muse-sched.cpp','w').write('// 自動で作ったファイル (mksched.py)\n'+'\n'.join(head)+'\n'+prof+'\n\n'.join(pre)+'\n\n'+body+'\n')
c=open('/home/claude/lc/ggml/src/ggml.c').read().split('\n')
def cf(key):
    i=next(i for i,x in enumerate(c) if key in x and not x.startswith((' ','\t','//')) and not x.endswith(';')); j=i
    while c[j]!='}': j+=1
    return '\n'.join(c[i:j+1])
o='// 自動で作ったファイル (mksched.py)。公式の ggml-base.dll が外に出していない関数の写し\n#include "ggml-alloc.h"\n#include "ggml-impl.h"\n#include <string.h>\n#include <stdlib.h>\n#include <stdatomic.h>\n#define GGML_MALLOC malloc\n#define GGML_CALLOC calloc\n#define GGML_FREE free\n\n'
o+='uint64_t ggml_graph_next_uid(void) {\n    static atomic_ullong n = (1ull << 40);  // DLL の中の番号と重ならないように\n    return atomic_fetch_add(&n, 1) + 1;\n}\n\n'
o+='\n\n'.join(cf(k) for k in ('ggml_hash_size(size_t','ggml_hash_set_new(','ggml_hash_set_reset(','ggml_hash_set_free(','struct ggml_cgraph ggml_graph_view('))+'\n\n#include "ggml-alloc.c"\n'
open('/home/claude/lc/src/muse-sched-c.c','w').write(o)
