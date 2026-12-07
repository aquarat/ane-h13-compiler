/* AArch64 CPU-only staging helper. No libane, ioctl, mmap or submit API.
 * Build: cc -O3 -Wall -Wextra -Werror -fPIC -shared fast_io.c -o libclip-fast-io.so
 * Keep IEEE conversion semantics; never compile this file with -ffast-math.
 */
#include <arm_neon.h>
#include <errno.h>
#include <stdint.h>
#include <string.h>

static int geometry(int tokens, int channels, int *width, int *rows)
{
    if (channels != 588 && channels != 1024 && channels != 1280 &&
        channels != 3840 && channels != 5120)
        return -EINVAL;
    switch (tokens) {
    case 1: *width = 1; *rows = 1; break;
    case 729: *width = 27; *rows = 27; break;
    case 730: *width = 32; *rows = 23; break;
    default: return -EINVAL;
    }
    return 0;
}

static inline uint16x4_t half4(const float *s)
{
    return vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(s)));
}

static inline void tile_store(uint16_t *p, int stride, uint16x4_t a,
                              uint16x4_t b, uint16x4_t c, uint16x4_t d)
{
    uint16x4x2_t ab = vtrn_u16(a, b), cd = vtrn_u16(c, d);
    uint32x2x2_t even = vtrn_u32(vreinterpret_u32_u16(ab.val[0]), vreinterpret_u32_u16(cd.val[0]));
    uint32x2x2_t odd = vtrn_u32(vreinterpret_u32_u16(ab.val[1]), vreinterpret_u32_u16(cd.val[1]));
    vst1_u16(p,            vreinterpret_u16_u32(even.val[0]));
    vst1_u16(p + stride,   vreinterpret_u16_u32(odd.val[0]));
    vst1_u16(p + 2*stride, vreinterpret_u16_u32(even.val[1]));
    vst1_u16(p + 3*stride, vreinterpret_u16_u32(odd.val[1]));
}

/* Source is C-contiguous float32[tokens,channels]. Destination is the full
 * physical FP16 surface [channels,rows,32], excluding any page-end slack. */
int clip_pack_v1(const float *src, uint16_t *dst, int tokens, int channels,
                 uint64_t dst_bytes, float *peak)
{
    int width, rows;
    if (!src || !dst || !peak || geometry(tokens, channels, &width, &rows) ||
        dst_bytes != (uint64_t)channels*rows*64)
        return -EINVAL;
    /* Reject non-default rounding / flush modes instead of silently losing
     * FP16 subnormals, signed zeros, or ties-to-even at a conversion boundary. */
    uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    if (fpcr & ((3UL << 22) | (1UL << 24) | (1UL << 19) | (1UL << 26)))
        return -EDOM;
    const int plane = rows*32;
    uint16x4_t high = vdup_n_u16(0), mask = vdup_n_u16(0x7fff);
    for (int r = 0; r < rows; r++) {
        int live = tokens - r*width;
        if (live > width) live = width;
        for (int c = 0; c < channels; c += 4) {
            uint16_t *p = dst + c*plane + r*32;
            const float *s = src + r*width*channels + c;
            int j = 0;
            for (; j + 4 <= live; j += 4) {
                const float *x = s + j*channels;
                uint16x4_t a = half4(x), b = half4(x+channels);
                uint16x4_t e = half4(x+2*channels), d = half4(x+3*channels);
                uint16x4_t top = vmax_u16(vand_u16(a,mask), vand_u16(b,mask));
                top = vmax_u16(top, vmax_u16(vand_u16(e,mask), vand_u16(d,mask)));
                high = vmax_u16(high, top);
                tile_store(p+j, plane, a,b,e,d);
            }
            for (; j < live; j++) {
                uint16x4_t a = half4(s + j*channels);
                uint16_t lanes[4];
                vst1_u16(lanes, a);
                high = vmax_u16(high, vand_u16(a, mask));
                for (int i = 0; i < 4; i++) p[i*plane+j] = lanes[i];
            }
            if (live < 32)
                for (int i = 0; i < 4; i++) memset(p+i*plane+live, 0, (32-live)*2);
        }
    }
    uint16_t bits = vmaxv_u16(high);
    if (bits >= 0x7c00)
        return -ERANGE;
    *peak = vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(bits))), 0);
    return 0;
}

/* Return channel-major FP32 so the Python transpose is a zero-copy [T,C]
 * view. Do not include the six inactive positions of a 730-token surface
 * in numeric checking: device bias there is legal, just as in dense-v3. */
int clip_unpack_v1(const uint16_t *src, uint64_t size, float *dest,
                   int tokens, int channels, int unit)
{
    int w, rows;
    if (!src || !dest || geometry(tokens, channels, &w, &rows) ||
        unit < 1 || unit > 128 || (unit & (unit-1)))
        return -EINVAL;
    const uint64_t extent = (uint64_t)channels*rows*64;
    if (size != ((extent+16383)/16384)*16384) return -EINVAL;
    const float32x4_t factor = vdupq_n_f32(1.0f/unit);
    uint16x4_t high = vdup_n_u16(0);
    uint16_t padding = 0;
    for (int c = 0; c < channels; c++) {
        for (int r = 0; r < rows; r++) {
            int live = tokens-r*w;
            if (live > w) live = w;
            const uint16_t *p = src + (c*rows+r)*32;
            float *d = dest + c*tokens + r*w;
            int j = 0;
            for (; j+4 <= live; j+=4) {
                uint16x4_t a = vld1_u16(p+j);
                high = vmax_u16(high, vand_u16(a,vdup_n_u16(0x7fff)));
                vst1q_f32(d+j, vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(a)), factor));
            }
            for (; j < live; j++) {
                uint16x4_t a = vdup_n_u16(p[j]);
                high = vmax_u16(high, vand_u16(a,vdup_n_u16(0x7fff)));
                d[j] = vgetq_lane_f32(vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(a)), factor), 0);
            }
            for (j=w; j<32; j++) padding |= p[j];
        }
    }
    for (uint64_t j=extent/2; j<size/2; j++) padding |= src[j];
    if (padding) return -EBADMSG;
    return vmaxv_u16(high) >= 0x7c00 ? -ERANGE : 0;
}
