#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Find the next complete baseline JPEG in data[pos, len): skips padding up
 * to SOI, walks header segments to SOS, then scans the entropy data for EOI.
 * On success *start is the SOI offset and *length spans SOI..EOI inclusive.
 * Returns false on invalid arguments, a truncated frame, a malformed header
 * segment, or an unexpected marker inside the scan.
 */
bool jpeg_scan_next(const uint8_t *data, uint32_t len, uint32_t pos,
                    uint32_t *start, uint32_t *length);

#ifdef __cplusplus
}
#endif
