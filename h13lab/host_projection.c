// Recognizer host projection: the folded BN-Gemm-BN after the last block, on the CPU.
// Build: cc -O3 -march=armv8.4-a+fp16+fp16fml -fPIC -shared host_projection.c -lpthread
// Wrapper: host_projection.py.
//
// y[r] = scale[r] * sum_k W[r][k] * x[k] + bias[r], rows x cols, x gathered from the
// device output surface (planes x rows x row_halfwords FP16, first `w` columns valid)
// into a contiguous FP16 vector in (c, h, w) order, as numpy's reshape(-1) does.
//
// Variants: f32 (FP32 weights, FP32 FMA), f16 (FP16 weights, FMLAL: exact FP16
// products accumulated in FP32), i8 (INT8 weights, converted to FP16 in registers,
// then FMLAL). All accumulate in FP32 in a fixed order, so results are deterministic.
// Optional persistent worker threads split the rows.
#include <arm_neon.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int kind;  // 0 f32, 1 f16, 2 i8
    const void *w;
    const float *scale, *bias;
    const __fp16 *x;
    const float *xf;
    float *y;
    int rows, cols;
} job_t;

#define RB 4  // rows per block

static inline float hsum(float32x4_t a) { return vaddvq_f32(a); }

static void run_f16(const job_t *j, int r0, int r1) {
    const __fp16 *W = j->w;
    const int n = j->cols;
    int r = r0;
    for (; r + RB <= r1; r += RB) {
        const __fp16 *w0 = W + (size_t)r * n, *w1 = w0 + n, *w2 = w1 + n, *w3 = w2 + n;
        float32x4_t a0 = vdupq_n_f32(0), b0 = a0, a1 = a0, b1 = a0, a2 = a0, b2 = a0, a3 = a0, b3 = a0;
        int k = 0;
        for (; k + 8 <= n; k += 8) {
            float16x8_t xv = vld1q_f16(j->x + k);
            float16x8_t v0 = vld1q_f16(w0 + k), v1 = vld1q_f16(w1 + k);
            float16x8_t v2 = vld1q_f16(w2 + k), v3 = vld1q_f16(w3 + k);
            a0 = vfmlalq_low_f16(a0, v0, xv); b0 = vfmlalq_high_f16(b0, v0, xv);
            a1 = vfmlalq_low_f16(a1, v1, xv); b1 = vfmlalq_high_f16(b1, v1, xv);
            a2 = vfmlalq_low_f16(a2, v2, xv); b2 = vfmlalq_high_f16(b2, v2, xv);
            a3 = vfmlalq_low_f16(a3, v3, xv); b3 = vfmlalq_high_f16(b3, v3, xv);
        }
        float s0 = hsum(vaddq_f32(a0, b0)), s1 = hsum(vaddq_f32(a1, b1));
        float s2 = hsum(vaddq_f32(a2, b2)), s3 = hsum(vaddq_f32(a3, b3));
        for (; k < n; k++) {
            float xk = j->x[k];
            s0 += (float)w0[k] * xk; s1 += (float)w1[k] * xk;
            s2 += (float)w2[k] * xk; s3 += (float)w3[k] * xk;
        }
        j->y[r] = j->scale[r] * s0 + j->bias[r];
        j->y[r + 1] = j->scale[r + 1] * s1 + j->bias[r + 1];
        j->y[r + 2] = j->scale[r + 2] * s2 + j->bias[r + 2];
        j->y[r + 3] = j->scale[r + 3] * s3 + j->bias[r + 3];
    }
    for (; r < r1; r++) {
        const __fp16 *w0 = W + (size_t)r * n;
        float s = 0;
        for (int k = 0; k < n; k++) s += (float)w0[k] * (float)j->x[k];
        j->y[r] = j->scale[r] * s + j->bias[r];
    }
}

static inline float16x8_t cvt_lo(int8x16_t v) { return vcvtq_f16_s16(vmovl_s8(vget_low_s8(v))); }
static inline float16x8_t cvt_hi(int8x16_t v) { return vcvtq_f16_s16(vmovl_high_s8(v)); }

static void run_i8(const job_t *j, int r0, int r1) {
    const int8_t *W = j->w;
    const int n = j->cols;  // multiple of 16 required (checked at setup)
    int r = r0;
    for (; r + RB <= r1; r += RB) {
        const int8_t *w0 = W + (size_t)r * n, *w1 = w0 + n, *w2 = w1 + n, *w3 = w2 + n;
        float32x4_t a0 = vdupq_n_f32(0), b0 = a0, a1 = a0, b1 = a0, a2 = a0, b2 = a0, a3 = a0, b3 = a0;
        for (int k = 0; k < n; k += 16) {
            float16x8_t xl = vld1q_f16(j->x + k), xh = vld1q_f16(j->x + k + 8);
            int8x16_t v0 = vld1q_s8(w0 + k), v1 = vld1q_s8(w1 + k), v2 = vld1q_s8(w2 + k), v3 = vld1q_s8(w3 + k);
            float16x8_t l, h;
            l = cvt_lo(v0); h = cvt_hi(v0);
            a0 = vfmlalq_low_f16(a0, l, xl); b0 = vfmlalq_high_f16(b0, l, xl);
            a0 = vfmlalq_low_f16(a0, h, xh); b0 = vfmlalq_high_f16(b0, h, xh);
            l = cvt_lo(v1); h = cvt_hi(v1);
            a1 = vfmlalq_low_f16(a1, l, xl); b1 = vfmlalq_high_f16(b1, l, xl);
            a1 = vfmlalq_low_f16(a1, h, xh); b1 = vfmlalq_high_f16(b1, h, xh);
            l = cvt_lo(v2); h = cvt_hi(v2);
            a2 = vfmlalq_low_f16(a2, l, xl); b2 = vfmlalq_high_f16(b2, l, xl);
            a2 = vfmlalq_low_f16(a2, h, xh); b2 = vfmlalq_high_f16(b2, h, xh);
            l = cvt_lo(v3); h = cvt_hi(v3);
            a3 = vfmlalq_low_f16(a3, l, xl); b3 = vfmlalq_high_f16(b3, l, xl);
            a3 = vfmlalq_low_f16(a3, h, xh); b3 = vfmlalq_high_f16(b3, h, xh);
        }
        j->y[r] = j->scale[r] * hsum(vaddq_f32(a0, b0)) + j->bias[r];
        j->y[r + 1] = j->scale[r + 1] * hsum(vaddq_f32(a1, b1)) + j->bias[r + 1];
        j->y[r + 2] = j->scale[r + 2] * hsum(vaddq_f32(a2, b2)) + j->bias[r + 2];
        j->y[r + 3] = j->scale[r + 3] * hsum(vaddq_f32(a3, b3)) + j->bias[r + 3];
    }
    for (; r < r1; r++) {
        const int8_t *w0 = W + (size_t)r * n;
        float s = 0;
        for (int k = 0; k < n; k++) s += (float)w0[k] * (float)j->x[k];
        j->y[r] = j->scale[r] * s + j->bias[r];
    }
}

static void run_f32(const job_t *j, int r0, int r1) {
    const float *W = j->w;
    const int n = j->cols;
    int r = r0;
    for (; r + RB <= r1; r += RB) {
        const float *w0 = W + (size_t)r * n, *w1 = w0 + n, *w2 = w1 + n, *w3 = w2 + n;
        float32x4_t a0 = vdupq_n_f32(0), b0 = a0, a1 = a0, b1 = a0, a2 = a0, b2 = a0, a3 = a0, b3 = a0;
        int k = 0;
        for (; k + 8 <= n; k += 8) {
            float32x4_t xl = vld1q_f32(j->xf + k), xh = vld1q_f32(j->xf + k + 4);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + k), xl); b0 = vfmaq_f32(b0, vld1q_f32(w0 + k + 4), xh);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + k), xl); b1 = vfmaq_f32(b1, vld1q_f32(w1 + k + 4), xh);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + k), xl); b2 = vfmaq_f32(b2, vld1q_f32(w2 + k + 4), xh);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + k), xl); b3 = vfmaq_f32(b3, vld1q_f32(w3 + k + 4), xh);
        }
        float s0 = hsum(vaddq_f32(a0, b0)), s1 = hsum(vaddq_f32(a1, b1));
        float s2 = hsum(vaddq_f32(a2, b2)), s3 = hsum(vaddq_f32(a3, b3));
        for (; k < n; k++) {
            s0 += w0[k] * j->xf[k]; s1 += w1[k] * j->xf[k];
            s2 += w2[k] * j->xf[k]; s3 += w3[k] * j->xf[k];
        }
        j->y[r] = j->scale[r] * s0 + j->bias[r];
        j->y[r + 1] = j->scale[r + 1] * s1 + j->bias[r + 1];
        j->y[r + 2] = j->scale[r + 2] * s2 + j->bias[r + 2];
        j->y[r + 3] = j->scale[r + 3] * s3 + j->bias[r + 3];
    }
    for (; r < r1; r++) {
        const float *w0 = W + (size_t)r * n;
        float s = 0;
        for (int k = 0; k < n; k++) s += w0[k] * j->xf[k];
        j->y[r] = j->scale[r] * s + j->bias[r];
    }
}

static void run_range(const job_t *j, int r0, int r1) {
    if (j->kind == 0) run_f32(j, r0, r1);
    else if (j->kind == 1) run_f16(j, r0, r1);
    else run_i8(j, r0, r1);
}

// The gather from the device surface and the optional worker pool.
//
// Pool: rows are cut into chunks of CH rows; the caller and the workers claim chunks
// from a generation-tagged atomic counter. The caller never waits for a worker to
// wake: it works through chunks itself and waits only for chunks already claimed,
// so a late wake costs parallelism, never latency beyond the one-thread time.
#include <stdatomic.h>

#define MAXT 8
#define CH 16
static struct {
    int n;  // total threads including the caller
    pthread_t t[MAXT];
    pthread_mutex_t mu;
    pthread_cond_t go;
    unsigned gen, quit;
    job_t job;
    _Atomic uint64_t claim;  // gen << 32 | next chunk
    _Atomic int done;        // chunks finished in this generation
} P = {.n = 1, .mu = PTHREAD_MUTEX_INITIALIZER, .go = PTHREAD_COND_INITIALIZER};

static int nchunks(const job_t *j) { return (j->rows + CH - 1) / CH; }

static void work(const job_t *j, unsigned gen) {
    int n = nchunks(j);
    for (;;) {
        uint64_t c = atomic_load(&P.claim);
        if ((unsigned)(c >> 32) != gen || (int)(c & 0xffffffffu) >= n) return;
        if (!atomic_compare_exchange_weak(&P.claim, &c, c + 1)) continue;
        int k = (int)(c & 0xffffffffu);
        int r1 = (k + 1) * CH;
        run_range(j, k * CH, r1 < j->rows ? r1 : j->rows);
        atomic_fetch_add(&P.done, 1);
    }
}

static void *worker(void *arg) {
    unsigned seen = (unsigned)(uintptr_t)arg;
    for (;;) {
        pthread_mutex_lock(&P.mu);
        while (P.gen == seen && !P.quit) pthread_cond_wait(&P.go, &P.mu);
        if (P.quit) { pthread_mutex_unlock(&P.mu); return NULL; }
        seen = P.gen;
        job_t j = P.job;
        pthread_mutex_unlock(&P.mu);
        work(&j, seen);
    }
}

void proj_stop(void);

int proj_threads(int n) {
    if (n < 1 || n > MAXT || P.n != 1) return -1;
    for (int i = 1; i < n; i++) {
        if (pthread_create(&P.t[i], NULL, worker, (void *)(uintptr_t)P.gen)) {
            proj_stop();
            return -2;
        }
        P.n++;
    }
    return 0;
}

void proj_stop(void) {
    pthread_mutex_lock(&P.mu);
    P.quit = 1;
    pthread_cond_broadcast(&P.go);
    pthread_mutex_unlock(&P.mu);
    for (int i = 1; i < P.n; i++) pthread_join(P.t[i], NULL);
    P.n = 1;
    P.quit = 0;
}

// Gather the device output surface into a contiguous (c, h, w) FP16 vector; for the
// f32 variant also widen to FP32.
static __fp16 xbuf[1 << 16] __attribute__((aligned(64)));
static float xfbuf[1 << 16] __attribute__((aligned(64)));

int proj_run(int kind, const void *w, const float *scale, const float *bias, int rows, int cols,
             const __fp16 *surf, int planes, int h, int wcols, int row_halfwords, float *y) {
    if (planes * h * wcols != cols || cols > (1 << 16)) return -1;
    if (kind == 2 && cols % 16) return -2;
    __fp16 *o = xbuf;
    for (int c = 0; c < planes; c++)
        for (int r = 0; r < h; r++) {
            memcpy(o, surf + ((size_t)c * h + r) * row_halfwords, wcols * sizeof(__fp16));
            o += wcols;
        }
    if (kind == 0)
        for (int k = 0; k < cols; k++) xfbuf[k] = xbuf[k];
    job_t j = {kind, w, scale, bias, xbuf, xfbuf, y, rows, cols};
    if (P.n == 1) {
        run_range(&j, 0, rows);
        return 0;
    }
    pthread_mutex_lock(&P.mu);
    unsigned gen = ++P.gen;
    P.job = j;
    atomic_store(&P.done, 0);
    atomic_store(&P.claim, (uint64_t)gen << 32);
    pthread_cond_broadcast(&P.go);
    pthread_mutex_unlock(&P.mu);
    work(&j, gen);
    int n = nchunks(&j);
    while (atomic_load(&P.done) < n) __asm__ volatile("yield");
    return 0;
}
