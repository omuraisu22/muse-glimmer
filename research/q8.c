#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>
// Q8_0 → bf16、転置なし
void q8bf(const uint8_t*s,uint16_t*d,size_t nb){for(size_t i=0;i<nb;i++,s+=34,d+=32){
 __m512 k=_mm512_set1_ps(_cvtsh_ss(*(const uint16_t*)s));
 __m512 a=_mm512_mul_ps(k,_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((void*)(s+2)))));
 __m512 b=_mm512_mul_ps(k,_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((void*)(s+18)))));
 _mm512_storeu_si512(d,(__m512i)_mm512_cvtne2ps_pbh(b,a));}}
