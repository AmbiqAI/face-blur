#include "crc32.h"

#include <string.h>

/* Slice-by-8 (Intel), reflected CRC-32/ISO-HDLC; the bitwise loop costs ~40 cycles/byte on the M55. */
static uint32_t s_table[8][256];
static int s_ready;

static void crc32_init(void) {
    for (uint32_t i = 0u; i < 256u; ++i) {
        uint32_t c = i;
        for (uint32_t bit = 0u; bit < 8u; ++bit) {
            c = (c >> 1u) ^ (0xEDB88320u & (0u - (c & 1u)));
        }
        s_table[0][i] = c;
    }
    for (uint32_t i = 0u; i < 256u; ++i) {
        for (uint32_t t = 1u; t < 8u; ++t) {
            s_table[t][i] = (s_table[t - 1u][i] >> 8u) ^ s_table[0][s_table[t - 1u][i] & 0xFFu];
        }
    }
    s_ready = 1;
}

uint32_t nsxv_crc32_begin(void) { return 0xFFFFFFFFu; }

uint32_t nsxv_crc32_update(uint32_t crc, const void *data, size_t length) {
    if (data == NULL || length == 0u) {
        return crc;
    }
    if (!s_ready) {
        crc32_init();
    }
    const uint8_t *bytes = (const uint8_t *)data;
    while (length > 0u && ((uintptr_t)bytes & 3u) != 0u) {
        crc = (crc >> 8u) ^ s_table[0][(crc ^ *bytes++) & 0xFFu];
        --length;
    }
    while (length >= 8u) {
        uint32_t lo;
        uint32_t hi;
        memcpy(&lo, bytes, 4u);
        memcpy(&hi, bytes + 4u, 4u);
        lo ^= crc;
        crc = s_table[7][lo & 0xFFu] ^ s_table[6][(lo >> 8u) & 0xFFu] ^ s_table[5][(lo >> 16u) & 0xFFu] ^
              s_table[4][lo >> 24u] ^ s_table[3][hi & 0xFFu] ^ s_table[2][(hi >> 8u) & 0xFFu] ^
              s_table[1][(hi >> 16u) & 0xFFu] ^ s_table[0][hi >> 24u];
        bytes += 8u;
        length -= 8u;
    }
    while (length-- > 0u) {
        crc = (crc >> 8u) ^ s_table[0][(crc ^ *bytes++) & 0xFFu];
    }
    return crc;
}

uint32_t nsxv_crc32_end(uint32_t crc) { return crc ^ 0xFFFFFFFFu; }

uint32_t nsxv_crc32(const void *data, size_t length) {
    return nsxv_crc32_end(nsxv_crc32_update(nsxv_crc32_begin(), data, length));
}
