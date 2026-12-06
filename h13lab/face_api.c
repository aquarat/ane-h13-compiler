/* Single-input/single-output H13 programs. A second program can share the
 * first program's DRM file; it must be closed before the first program. */
#include "ane.h"
#include <string.h>

struct ane_nn *face_open(const char *path, const struct ane_nn *owner,
                         size_t input_bytes, size_t output_bytes, unsigned tasks)
{
    struct ane_nn *nn = owner ? ane_h13_init_shared(path, owner) : __ane_init(path, 0);
    if (nn && !nn->m2 && nn->anec.td_count == tasks &&
        nn->anec.src_count == 1 && nn->anec.dst_count == 1 &&
        nn->bind.src[0] == 5 && nn->bind.dst[0] == 4 &&
        nn->chans[5].size == input_bytes && nn->chans[4].size == output_bytes)
        return nn;
    if (nn)
        __ane_free(nn);
    return NULL;
}

int face_call(struct ane_nn *nn, const void *input, void *output)
{
    memcpy(nn->chans[5].map, input, nn->chans[5].size);
    if (ane_exec(nn))
        return -1;
    memcpy(output, nn->chans[4].map, nn->chans[4].size);
    return 0;
}

void face_close(struct ane_nn *nn)
{
    __ane_free(nn);
}
