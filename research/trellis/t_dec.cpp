#include <stdint.h>
#include <stddef.h>
#include <string.h>
#define TR3_MAG_LO MLO
#define TR3_MAG_HI MHI
static uint32_t MLO, MHI;
#include "tr3.cuh"
// 行×(1行のバイト数) の入れ物を、int8 の値 (倍率なし) に戻す
extern "C" void dec(const uint8_t * x, int R, int bpr, const uint8_t * mag, int8_t * o, int8_t * o2) {
    memcpy(&MLO, mag, 4); memcpy(&MHI, mag + 4, 4);
    for (int r = 0; r < R; r++) for (int c = 0; c < 8*bpr; c++) { float d; tr3_nib n = tr3_read(x, r, bpr, c, &d);
        for (int k = 0; k < 4; k++) for (int h = 0; h < 2; h++) { const uint32_t v = n.n[k] >> 16*h; uint32_t a = tr3_val(v), p = tr3_pos(v), q = tr3_neg(v);
            for (int i = 0; i < 4; i++) { const size_t at = (size_t) r*bpr*256 + 32*c + 4*(2*k + h) + i; o[at] = (int8_t) (a >> 8*i); o2[at] = (int8_t) ((p >> 8*i & 255) - (q >> 8*i & 255)); } } }
}
