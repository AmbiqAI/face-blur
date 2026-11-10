/* Host unit tests for the batch JPEG frame splitter (src/jpeg_scan.c). */
#include <stdio.h>
#include <string.h>

#include "jpeg_scan.h"

static int g_failures;

#define CHECK(cond)                                                   \
    do {                                                              \
        if (!(cond)) {                                                \
            fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                             \
        }                                                             \
    } while (0)

/* SOI, APP0 (len 4), SOS (len 4), entropy with stuffing and RST, EOI. */
static const uint8_t kFrame[] = {
    0xFF, 0xD8,
    0xFF, 0xE0, 0x00, 0x04, 0x4A, 0x46,
    0xFF, 0xDA, 0x00, 0x04, 0x01, 0x00,
    0x12, 0xFF, 0x00, 0x34, 0xFF, 0xD0, 0x56, 0xFF, 0xD7, 0x78,
    0xFF, 0xD9,
};

static uint32_t build(uint8_t *out, const uint8_t *prefix, uint32_t prefix_len,
                      uint32_t frames, uint32_t padding) {
    uint32_t n = 0u;
    memcpy(out, prefix, prefix_len);
    n += prefix_len;
    for (uint32_t f = 0u; f < frames; ++f) {
        memcpy(out + n, kFrame, sizeof(kFrame));
        n += sizeof(kFrame);
        memset(out + n, 0, padding);
        n += padding;
    }
    return n;
}

static void test_single_frame(void) {
    uint32_t start = 99u, length = 99u;
    CHECK(jpeg_scan_next(kFrame, sizeof(kFrame), 0u, &start, &length));
    CHECK(start == 0u);
    CHECK(length == sizeof(kFrame));
}

static void test_padding_and_consecutive_frames(void) {
    uint8_t buffer[256];
    const uint8_t prefix[] = {0x00, 0x00, 0x7A, 0x00};
    const uint32_t len = build(buffer, prefix, sizeof(prefix), 3u, 5u);
    uint32_t pos = 0u;
    for (uint32_t f = 0u; f < 3u; ++f) {
        uint32_t start = 0u, length = 0u;
        CHECK(jpeg_scan_next(buffer, len, pos, &start, &length));
        CHECK(start == sizeof(prefix) + f * (sizeof(kFrame) + 5u));
        CHECK(length == sizeof(kFrame));
        pos = start + length;
    }
    uint32_t start = 0u, length = 0u;
    CHECK(!jpeg_scan_next(buffer, len, pos, &start, &length));
}

static void test_truncated_frame(void) {
    uint32_t start = 0u, length = 0u;
    for (uint32_t cut = 0u; cut < sizeof(kFrame); ++cut) {
        CHECK(!jpeg_scan_next(kFrame, cut, 0u, &start, &length));
    }
}

static void test_unexpected_marker_in_scan(void) {
    uint8_t frame[sizeof(kFrame)];
    memcpy(frame, kFrame, sizeof(frame));
    frame[16] = 0xC4; /* FF 00 stuffing becomes FF C4 */
    uint32_t start = 0u, length = 0u;
    CHECK(!jpeg_scan_next(frame, sizeof(frame), 0u, &start, &length));
}

static void test_bad_segment_lengths(void) {
    uint8_t frame[sizeof(kFrame)];
    uint32_t start = 0u, length = 0u;
    memcpy(frame, kFrame, sizeof(frame));
    frame[5] = 0x01; /* APP0 length < 2 */
    CHECK(!jpeg_scan_next(frame, sizeof(frame), 0u, &start, &length));
    memcpy(frame, kFrame, sizeof(frame));
    frame[4] = 0x7F; /* APP0 length runs past the buffer */
    CHECK(!jpeg_scan_next(frame, sizeof(frame), 0u, &start, &length));
    memcpy(frame, kFrame, sizeof(frame));
    frame[8] = 0x12; /* header walk lands on a non-marker byte */
    CHECK(!jpeg_scan_next(frame, sizeof(frame), 0u, &start, &length));
}

static void test_no_soi(void) {
    const uint8_t zeros[64] = {0};
    const uint8_t split[] = {0x00, 0x00, 0xFF};
    uint32_t start = 0u, length = 0u;
    CHECK(!jpeg_scan_next(zeros, sizeof(zeros), 0u, &start, &length));
    CHECK(!jpeg_scan_next(split, sizeof(split), 0u, &start, &length));
}

static void test_invalid_arguments(void) {
    uint32_t start = 0u, length = 0u;
    CHECK(!jpeg_scan_next(NULL, sizeof(kFrame), 0u, &start, &length));
    CHECK(!jpeg_scan_next(kFrame, sizeof(kFrame), 0u, NULL, &length));
    CHECK(!jpeg_scan_next(kFrame, sizeof(kFrame), 0u, &start, NULL));
    CHECK(!jpeg_scan_next(kFrame, 0u, 0u, &start, &length));
    CHECK(!jpeg_scan_next(kFrame, sizeof(kFrame), sizeof(kFrame), &start, &length));
    CHECK(!jpeg_scan_next(kFrame, sizeof(kFrame), 0xFFFFFFFFu, &start, &length));
}

int main(void) {
    test_single_frame();
    test_padding_and_consecutive_frames();
    test_truncated_frame();
    test_unexpected_marker_in_scan();
    test_bad_segment_lengths();
    test_no_soi();
    test_invalid_arguments();
    if (g_failures != 0) {
        fprintf(stderr, "jpeg_scan: %d check(s) failed\n", g_failures);
        return 1;
    }
    printf("jpeg_scan: all checks passed\n");
    return 0;
}
