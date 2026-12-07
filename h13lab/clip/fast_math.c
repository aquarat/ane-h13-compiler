/* Resident batch-one FP32 kernels for the fixed ViT-H/14-378 host operations.
 * Build: cc -O3 -fPIC -shared -march=armv8-a+simd -fopenmp fast_math.c -lm -o fast_math.so
 * No fast-math: nonfinite values must still propagate into the admission gates.
 */
#include <arm_neon.h>
#include <math.h>
#include <stddef.h>
#include <string.h>

enum { WIDTH = 1280, TOKENS = 730, D = 80, HEADS = 16, PAD = 736 };

/* exp on [-inf,0]. Round x/log(2) to the nearest integer, then approximate
 * exp(r) on |r|<=log(2)/2. Tails below ~1e-38 don't affect FP32 softmax or
 * the downstream half-precision QuickGELU input. */
static inline float32x4_t exp_negative(float32x4_t x) {
    float32x4_t z = vmaxq_f32(x, vdupq_n_f32(-87.f));
    int32x4_t n = vcvtnq_s32_f32(vmulq_n_f32(z, 1.44269504089f));
    float32x4_t nf = vcvtq_f32_s32(n);
    float32x4_t r = vfmsq_n_f32(z, nf, 0.693145751953125f);
    r = vfmsq_n_f32(r, nf, 1.42860677e-6f);
    float32x4_t p = vdupq_n_f32(1.f / 720.f);
    p = vfmaq_f32(vdupq_n_f32(1.f/120.f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.f/24.f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.f/6.f), p, r);
    p = vfmaq_f32(vdupq_n_f32(.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.f), p, r);
    int32x4_t exponent = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
    return vbslq_f32(vcltq_f32(x, vdupq_n_f32(-87.f)), vdupq_n_f32(0),
                     vmulq_f32(p, vreinterpretq_f32_s32(exponent)));
}

void clip_gelu(float *x, int threads) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int i = 0; i < TOKENS * WIDTH * 4; i += 4) {
        float32x4_t v = vld1q_f32(x+i);
        float32x4_t e = exp_negative(vmulq_n_f32(vabsq_f32(v), -1.702f));
        float32x4_t numerator = vbslq_f32(vcltq_f32(v, vdupq_n_f32(0)),
                                          vmulq_f32(v,e), v);
        vst1q_f32(x+i, vdivq_f32(numerator, vaddq_f32(vdupq_n_f32(1), e)));
    }
}

/* If delta is present, keep the updated residual stream in x. Two-pass
 * centered variance avoids cancellation for nearly constant rows. */
void clip_norm(float *x, const float *delta, const float *weight, const float *bias,
               float *out, int rows, int threads) {
    #pragma omp parallel for num_threads(threads) if(rows > 1) schedule(static)
    for (int row = 0; row < rows; ++row) {
        size_t start = row * WIDTH;
        float32x4_t sum = vdupq_n_f32(0);
        for (int c = 0; c < WIDTH; c += 4) {
            float32x4_t a = vld1q_f32(x+start+c);
            if (delta) {
                a = vaddq_f32(a, vld1q_f32(delta+start+c));
                vst1q_f32(x+start+c, a);
            }
            sum = vaddq_f32(sum, a);
        }
        float32x4_t mean = vdupq_n_f32(vaddvq_f32(sum) / WIDTH);
        float32x4_t squares = vdupq_n_f32(0);
        for (int c = 0; c < WIDTH; c += 4) {
            float32x4_t a = vsubq_f32(vld1q_f32(x+start+c), mean);
            squares = vfmaq_f32(squares, a, a);
        }
        float inv = 1.f / sqrtf(vaddvq_f32(squares)/WIDTH + 1e-5f);
        for (int c = 0; c < WIDTH; c += 4) {
            float32x4_t a = vmulq_n_f32(vsubq_f32(vld1q_f32(x+start+c), mean), inv);
            vst1q_f32(out+start+c, vfmaq_f32(vld1q_f32(bias+c), a, vld1q_f32(weight+c)));
        }
    }
}

/* Five query rows (730 is divisible by five), sixteen output lanes. Packed
 * B panels are contiguous along the reduction dimension; all 20 accumulators
 * stay live for the full panel. Used by both Q.K^T and probability.V. */
static inline void panel(const float *a, int astride, const float *b, int depth,
                         float *out, int ostride) {
    float32x4_t acc[5][4] = {0};
    for (int j = 0; j < depth; ++j) {
        float32x4x4_t col = vld1q_f32_x4(b+j*16);
        #pragma GCC unroll 5
        for (int r = 0; r < 5; ++r) {
            float s = a[r*astride+j];
            #pragma GCC unroll 4
            for (int i = 0; i < 4; ++i)
                acc[r][i] = vfmaq_n_f32(acc[r][i], col.val[i], s);
        }
    }
    for (int r = 0; r < 5; ++r)
        for (int i = 0; i < 4; ++i)
            vst1q_f32(out+r*ostride+i*4, acc[r][i]);
}

static void probabilities(float *row) {
    const float32x4_t scale = vdupq_n_f32(1.f / sqrtf((float)D));
    for (int t = TOKENS; t < PAD; ++t)
        row[t] = -INFINITY;
    float32x4_t peak = vdupq_n_f32(-INFINITY);
    for (int t = 0; t < PAD; t += 4)
        peak = vmaxq_f32(peak, vld1q_f32(row+t));
    peak = vdupq_n_f32(vmaxvq_f32(peak));
    float32x4_t sum = vdupq_n_f32(0);
    for (int t = 0; t < PAD; t += 4) {
        float32x4_t z = vmulq_f32(vsubq_f32(vld1q_f32(row+t), peak), scale);
        float32x4_t e = exp_negative(z);
        sum = vaddq_f32(sum, e);
        vst1q_f32(row+t, e);
    }
    float inv = 1.f / vaddvq_f32(sum);
    for (int t = 0; t < PAD; t += 4)
        vst1q_f32(row+t, vmulq_n_f32(vld1q_f32(row+t), inv));
}

/* Workspace per head: two packed operand panels and five score rows. Read
 * Q directly from [token][Q,K,V][head][channel]; write merged output directly. */
size_t clip_workspace_floats(void) {
    return HEADS * (2*PAD*D + 5*PAD);
}

void clip_attention(const float *qkv, float *out, float *workspace, int threads) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int h = 0; h < HEADS; ++h) {
        const float *q = qkv + h*D;
        float *k = workspace + h*(2*PAD*D+5*PAD);
        float *v = k + PAD*D;
        float *scores = v + PAD*D;
        for (int t = 0; t < PAD; ++t) {
            for (int c = 0; c < D; ++c)
                k[(t/16*D+c)*16+t%16] = t < TOKENS ? q[t*3*WIDTH+WIDTH+c] : 0.f;
        }
        for (int c = 0; c < D; c += 16)
            for (int t = 0; t < TOKENS; ++t)
                memcpy(v+(c/16*TOKENS+t)*16, q+t*3*WIDTH+2*WIDTH+c, 16*sizeof(float));
        for (int t = 0; t < TOKENS; t += 5) {
            for (int p = 0; p < PAD; p += 16)
                panel(q+t*3*WIDTH, 3*WIDTH, k+p*D, D, scores+p, PAD);
            for (int r = 0; r < 5; ++r)
                probabilities(scores+r*PAD);
            for (int c = 0; c < D; c += 16)
                panel(scores, PAD, v+c*TOKENS, TOKENS, out+t*WIDTH+h*D+c, WIDTH);
        }
    }
}
