/* Fused planar-to-token-major QuickGELU. Evaluate in FP32; transpose in 4x4
 * register tiles while writing the layout required by the next projection.
 * In-place planar output is optional for consumers that accept F-contiguous.
 */
#include <arm_neon.h>
#include <math.h>

enum { T = 730, C = 5120 };

static inline float32x4_t quick(float32x4_t v) {
    /* Logistic via exp2, splitting 2^x into an exact exponent and fractional
     * polynomial. FP32 reciprocal estimate + two refinements replaces divide. */
    float32x4_t x = vmaxq_f32(vmulq_n_f32(vabsq_f32(v), -2.455467f), vdupq_n_f32(-126.f));
    int32x4_t n = vcvtnq_s32_f32(x);
    float32x4_t r = vsubq_f32(x, vcvtq_f32_s32(n));
    float32x4_t p = vdupq_n_f32(.0001540353f);
    p = vfmaq_f32(vdupq_n_f32(.0013333558f),p,r);
    p = vfmaq_f32(vdupq_n_f32(.0096181291f),p,r);
    p = vfmaq_f32(vdupq_n_f32(.0555041087f),p,r);
    p = vfmaq_f32(vdupq_n_f32(.240226507f),p,r);
    p = vfmaq_f32(vdupq_n_f32(.693147181f),p,r);
    p = vfmaq_f32(vdupq_n_f32(1),p,r);
    float32x4_t e = vmulq_f32(p, vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n,vdupq_n_s32(127)),23)));
    float32x4_t den = vaddq_f32(vdupq_n_f32(1),e);
    float32x4_t inv = vrecpeq_f32(den);
    inv = vmulq_f32(inv, vrecpsq_f32(den, inv));
    inv = vmulq_f32(inv, vrecpsq_f32(den, inv));
    return vmulq_f32(vbslq_f32(vcltq_f32(v,vdupq_n_f32(0)), vmulq_f32(v,e), v),inv);
}

void clip_gelu2_linear(float *data, int threads) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int i = 0; i < C*T; i+=4)
        vst1q_f32(data+i,quick(vld1q_f32(data+i)));
}

void clip_gelu2_planar(const float *data, float *out, int threads) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int rb = 0; rb < T-2; rb += 32) {
        int end = rb+32 < T-2 ? rb+32 : T-2;
        for (int cb = 0; cb < C; cb+=32)
          for (int row = rb; row < end; row+=4)
            for (int c = cb; c < cb+32; c+=4) {
            float32x4_t a = quick(vld1q_f32(data+(c+0)*T+row));
            float32x4_t b = quick(vld1q_f32(data+(c+1)*T+row));
            float32x4_t d = quick(vld1q_f32(data+(c+2)*T+row));
            float32x4_t e = quick(vld1q_f32(data+(c+3)*T+row));
            float32x4x2_t ab = vtrnq_f32(a,b), de = vtrnq_f32(d,e);
            vst1q_f32(out+(row+0)*C+c,vcombine_f32(vget_low_f32(ab.val[0]),vget_low_f32(de.val[0])));
            vst1q_f32(out+(row+1)*C+c,vcombine_f32(vget_low_f32(ab.val[1]),vget_low_f32(de.val[1])));
            vst1q_f32(out+(row+2)*C+c,vcombine_f32(vget_high_f32(ab.val[0]),vget_high_f32(de.val[0])));
            vst1q_f32(out+(row+3)*C+c,vcombine_f32(vget_high_f32(ab.val[1]),vget_high_f32(de.val[1])));
        }
    }
    for (int c = 0; c < C; c++) {
        float32x2_t v = vld1_f32(data+c*T+T-2);
        v = vget_low_f32(quick(vcombine_f32(v,v)));
        out[(T-2)*C+c] = vget_lane_f32(v,0);
        out[(T-1)*C+c] = vget_lane_f32(v,1);
    }
}
