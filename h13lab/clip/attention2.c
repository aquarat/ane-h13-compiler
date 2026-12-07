/* Mixed-precision noncausal ViT attention on channel-major projection output.
 * IEEE half operands, short FP16 dot segments widened and reduced in FP32;
 * FP32 stable softmax, half probabilities, FP32 final sum. head-local panels
 * are reused across all query tiles; no score matrix allocation.
 */
#include <arm_neon.h>
#include <math.h>
#include <stddef.h>

enum { T = 730, P = 736, D = 80, H = 16, R = 8, N = 16 };
enum { QSZ = P*D, KSZ = P*D, VSZ = P*D, SSZ = R*P };

size_t clip_attention2_scratch_bytes(void) {
    return H*((QSZ+KSZ+VSZ+SSZ)*sizeof(float16_t)+SSZ*sizeof(float));
}

static inline float32x4_t expneg(float32x4_t x) {
    float32x4_t z = vmaxq_f32(vmulq_n_f32(x,1.44269504f),vdupq_n_f32(-126));
    int32x4_t n = vcvtnq_s32_f32(z);
    float32x4_t r = vsubq_f32(z,vcvtq_f32_s32(n));
    float32x4_t p = vdupq_n_f32(.00133336f);
    p = vfmaq_f32(vdupq_n_f32(.00961813f),p,r);
    p = vfmaq_f32(vdupq_n_f32(.05550411f),p,r);
    p = vfmaq_f32(vdupq_n_f32(.24022651f),p,r);
    p = vfmaq_f32(vdupq_n_f32(.69314718f),p,r);
    p = vfmaq_f32(vdupq_n_f32(1.f),p,r);
    return vmulq_f32(p,vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n,vdupq_n_s32(127)),23)));
}

/* A is depth-major with eight queries interleaved, B has 16 columns.
 * Each step uses 16 vector FMLA instructions for 128 MACs. */
#define UPDATE(r) \
    __asm__("fmla %0.8h,%2.8h,%4.h[" #r "]\n\t" \
            "fmla %1.8h,%3.8h,%4.h[" #r "]" \
            : "+&w"(lo##r), "+&w"(hi##r) : "w"(bl),"w"(bh),"x"(av));
#define DECL(r) float16x8_t lo##r = vdupq_n_f16(0), hi##r = vdupq_n_f16(0);
#define WRITE(r) \
    store_sum(out+(r)*stride,lo##r,accumulate); \
    store_sum(out+(r)*stride+8,hi##r,accumulate);

static inline void store_sum(float *dst, float16x8_t value, int accumulate) {
    float32x4_t lo = vcvt_f32_f16(vget_low_f16(value));
    float32x4_t hi = vcvt_high_f32_f16(value);
    if (accumulate) {
        lo = vaddq_f32(lo,vld1q_f32(dst));
        hi = vaddq_f32(hi,vld1q_f32(dst+4));
    }
    vst1q_f32(dst,lo);
    vst1q_f32(dst+4,hi);
}

static inline void mul(const float16_t *a, const float16_t *b, int depth,
                       float *out, int stride, int chunk) {
    for (int start=0; start<depth; start+=chunk) {
        int end = start+chunk < depth ? start+chunk : depth;
        DECL(0) DECL(1) DECL(2) DECL(3) DECL(4) DECL(5) DECL(6) DECL(7)
        for (int j=start; j<end; ++j) {
            float16x8_t av = vld1q_f16(a+j*R);
            float16x8_t bl = vld1q_f16(b+j*N);
            float16x8_t bh = vld1q_f16(b+j*N+8);
            UPDATE(0) UPDATE(1) UPDATE(2) UPDATE(3)
            UPDATE(4) UPDATE(5) UPDATE(6) UPDATE(7)
        }
        int accumulate = start != 0;
        WRITE(0) WRITE(1) WRITE(2) WRITE(3) WRITE(4) WRITE(5) WRITE(6) WRITE(7)
    }
}

static void pack_qk(const float *src, float16_t *dst, int panel, float factor) {
    for (int t=0; t<P; t+=panel) {
        for (int c=0; c<D; ++c) {
            float16_t *row = dst+(t*D+c*panel);
            int j=0;
            for (; j+4<=panel && t+j+4<=T; j+=4)
                vst1_f16(row+j,vcvt_f16_f32(vmulq_n_f32(vld1q_f32(src+c*T+t+j),factor)));
            for (; j<panel; ++j)
                row[j]=t+j<T ? (float16_t)(src[c*T+t+j]*factor) : 0;
        }
    }
}

static void pack_v(const float *src, float16_t *v) {
    for (int c=0; c<D; c+=N) {
        for (int t=0;t<T;++t)
            for (int j=0;j<N;++j)
                v[(c/N*T+t)*N+j] = (float16_t)src[(c+j)*T+t];
    }
}

static void softmax(float *scores, float16_t *prob) {
    float inv[R];
    for(int r=0;r<R;++r) {
        float *s=scores+r*P;
        for (int t=T;t<P;++t) s[t]=-INFINITY;
        float32x4_t maxval=vdupq_n_f32(-INFINITY);
        for(int t=0;t<P;t+=4) maxval=vmaxq_f32(maxval,vld1q_f32(s+t));
        maxval=vdupq_n_f32(vmaxvq_f32(maxval));
        float32x4_t sum=vdupq_n_f32(0.f);
        for(int t=0;t<P;t+=4) {
            float32x4_t e=expneg(vmulq_n_f32(vsubq_f32(vld1q_f32(s+t),maxval),8.f/sqrtf(D)));
            sum=vaddq_f32(sum,e);
            vst1q_f32(s+t,e);
        }
        inv[r]=1.f/vaddvq_f32(sum);
    }
    for (int r=0;r<R;r+=4)
        for (int t=0;t<P;t+=4) {
            float32x4x2_t ab=vtrnq_f32(vmulq_n_f32(vld1q_f32(scores+(r+0)*P+t),inv[r+0]),
                                       vmulq_n_f32(vld1q_f32(scores+(r+1)*P+t),inv[r+1]));
            float32x4x2_t cd=vtrnq_f32(vmulq_n_f32(vld1q_f32(scores+(r+2)*P+t),inv[r+2]),
                                       vmulq_n_f32(vld1q_f32(scores+(r+3)*P+t),inv[r+3]));
            vst1_f16(prob+(t+0)*R+r,vcvt_f16_f32(vcombine_f32(vget_low_f32(ab.val[0]),vget_low_f32(cd.val[0]))));
            vst1_f16(prob+(t+1)*R+r,vcvt_f16_f32(vcombine_f32(vget_low_f32(ab.val[1]),vget_low_f32(cd.val[1]))));
            vst1_f16(prob+(t+2)*R+r,vcvt_f16_f32(vcombine_f32(vget_high_f32(ab.val[0]),vget_high_f32(cd.val[0]))));
            vst1_f16(prob+(t+3)*R+r,vcvt_f16_f32(vcombine_f32(vget_high_f32(ab.val[1]),vget_high_f32(cd.val[1]))));
        }
}

int clip_attention2_planar(const float *qkv, float *out, void *workspace, int threads) {
    int failed=0;
    #pragma omp parallel for num_threads(threads) schedule(static) reduction(|:failed)
    for(int h=0;h<H;++h) {
        const float *src=qkv+h*D*T;
        float16_t *q=(float16_t*)((char*)workspace+h*(clip_attention2_scratch_bytes()/H));
        float16_t *k=q+QSZ, *v=k+KSZ, *prob=v+VSZ;
        float *scores=(float*)(prob+SSZ);
        /* Scaling Q by 2^-3 is exact for normal halfs and bounds score
         * products; apply the remaining factor once before softmax. */
        pack_qk(src,q,R,.125f);
        pack_qk(src+H*D*T,k,N,1.f);
        pack_v(src+2*H*D*T,v);
        for(int t=0;t<T;t+=R) {
            for(int p=0;p<P;p+=N)
                mul(q+t*D,k+p*D,D,scores+p,P,40);
            softmax(scores,prob);
            /* Reuse score storage for the 8x80 PV tile. */
            for(int c=0;c<D;c+=N)
                mul(prob,v+c*T,T,scores+c,D,48);
            for(int j=0;j<R && t+j<T;++j)
                for(int c=0;c<D;++c) {
                    float y=scores[j*D+c];
                    failed|=!isfinite(y);
                    out[(t+j)*H*D+h*D+c]=y;
                }
        }
    }
    return failed;
}
