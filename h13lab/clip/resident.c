/* cc -O2 -fPIC -shared -I/path/to/libane resident.c /path/to/libane.a -o clip-resident.so */
#include <errno.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include "ane.h"

void *clip_open_shared(const char *path, struct ane_nn *owner,
                       uint64_t src_bytes, uint64_t dst_bytes)
{
    if (sysconf(_SC_PAGESIZE) != 16384)
        return NULL;
    struct ane_nn *nn = owner ? ane_h13_init_shared(path, owner) :
                                __ane_init_shift(path, 0, 14);
    if (!nn)
        return NULL;
    if (nn->m2 || nn->tile_shift != 14 || ane_src_count(nn) != 1 || ane_dst_count(nn) != 1 ||
        nn->bind.src[0] != 5 || nn->bind.dst[0] != 4 ||
        ane_src_size(nn, 0) != src_bytes || ane_dst_size(nn, 0) != dst_bytes) {
        ane_free(nn);
        return NULL;
    }
    return nn;
}

int clip_run(struct ane_nn *nn, const void *input, uint64_t input_bytes,
             void *output, uint64_t output_bytes)
{
    if (!nn || !input || !output || input_bytes > ane_src_size(nn, 0) ||
        output_bytes != ane_dst_size(nn, 0))
        return -EINVAL;
    void *src = nn->chans[5].map;
    void *dst = nn->chans[4].map;
    memcpy(src, input, input_bytes);
    memset((char *)src + input_bytes, 0, ane_src_size(nn, 0) - input_bytes);
    memset(dst, 0, output_bytes);
    int ret = ane_exec(nn);
    if (ret)
        return ret;
    memcpy(output, dst, output_bytes);
    return 0;
}

void clip_close(struct ane_nn *nn)
{
    if (nn)
        ane_free(nn);
}
