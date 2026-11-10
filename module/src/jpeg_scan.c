#include "jpeg_scan.h"

#include <stddef.h>

bool jpeg_scan_next(const uint8_t *data, uint32_t len, uint32_t pos,
                    uint32_t *start, uint32_t *length) {
    if (data == NULL || start == NULL || length == NULL || pos >= len) {
        return false;
    }
    uint32_t i = pos;
    while (i + 1u < len && !(data[i] == 0xFFu && data[i + 1u] == 0xD8u)) {
        ++i;
    }
    if (i + 1u >= len) {
        return false;
    }
    const uint32_t soi = i;
    i += 2u;
    for (;;) {
        if (i + 4u > len || data[i] != 0xFFu) {
            return false;
        }
        const uint8_t marker = data[i + 1u];
        const uint32_t segment = ((uint32_t)data[i + 2u] << 8) | data[i + 3u];
        if (segment < 2u || segment > len - i - 2u) {
            return false;
        }
        i += 2u + segment;
        if (marker == 0xDAu) {
            break;
        }
    }
    /* Inside the scan every FF is followed by 00 (stuffing) or an RST. */
    for (; i + 1u < len; ++i) {
        if (data[i] != 0xFFu) {
            continue;
        }
        const uint8_t next = data[i + 1u];
        if (next == 0x00u || (next >= 0xD0u && next <= 0xD7u)) {
            ++i;
            continue;
        }
        if (next != 0xD9u) {
            return false;
        }
        *start = soi;
        *length = i + 2u - soi;
        return true;
    }
    return false;
}
