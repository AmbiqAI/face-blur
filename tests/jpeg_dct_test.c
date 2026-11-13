/* jpeg_dct: byte-exact round trip on camera frames, blur, model input, and every rejection path. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "jpeg_dct.h"

static int g_checks, g_failures;
#define CHECK(cond)                                                       \
    do {                                                                  \
        ++g_checks;                                                       \
        if (!(cond)) {                                                    \
            ++g_failures;                                                 \
            fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
        }                                                                 \
    } while (0)

#define MAX_BLOCKS (40u * 30u)
static int16_t g_y[MAX_BLOCKS * 64u], g_cb[MAX_BLOCKS * 32u], g_cr[MAX_BLOCKS * 32u];
static uint32_t g_mcu_bits[MAX_BLOCKS / 2u + 1u];
static const jpeg_dct_planes_t g_planes = {g_y, g_cb, g_cr, MAX_BLOCKS, MAX_BLOCKS / 2u, g_mcu_bits,
                                           MAX_BLOCKS / 2u + 1u, NULL, 0u};
static jpeg_dct_decoder_t g_dec;
static jpeg_dct_encoder_t g_enc;
static uint8_t g_out[64 * 1024];

static uint8_t *load(const char *path, uint32_t *len) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = malloc((size_t)n);
    if (buf == NULL || fread(buf, 1, (size_t)n, f) != (size_t)n) {
        exit(2);
    }
    fclose(f);
    *len = (uint32_t)n;
    return buf;
}

static jpeg_dct_status_t decode_bytes(const uint8_t *jpeg, uint32_t len, jpeg_dct_info_t *info) {
    const jpeg_dct_status_t st = jpeg_dct_parse(jpeg, len, info);
    return st != JPEG_DCT_OK ? st : jpeg_dct_decode(info, &g_dec, &g_planes);
}

static void test_round_trip(const uint8_t *jpeg, uint32_t len) {
    jpeg_dct_info_t info;
    CHECK(decode_bytes(jpeg, len, &info) == JPEG_DCT_OK);
    CHECK(info.width == 320u && info.height == 240u && info.blocks_w == 40u && info.blocks_h == 30u);
    uint32_t out_len = 0u;
    CHECK(jpeg_dct_encode(&info, &g_enc, &g_planes, NULL, g_out, sizeof(g_out), &out_len) == JPEG_DCT_OK);
    CHECK(out_len == len && memcmp(g_out, jpeg, len) == 0);

    /* Every capacity below the exact size fails cleanly; the exact size succeeds. */
    for (uint32_t cap = 0u; cap < len; cap += (cap < 64u || cap > len - 64u) ? 1u : 97u) {
        uint32_t n = 123u;
        CHECK(jpeg_dct_encode(&info, &g_enc, &g_planes, NULL, g_out, cap, &n) == JPEG_DCT_ERR_SPACE && n == 0u);
    }
    CHECK(jpeg_dct_encode(&info, &g_enc, &g_planes, NULL, g_out, len, &out_len) == JPEG_DCT_OK && out_len == len);
}

static void test_blur(const uint8_t *jpeg, uint32_t len) {
    jpeg_dct_info_t info;
    CHECK(decode_bytes(jpeg, len, &info) == JPEG_DCT_OK);
    static int16_t y0[MAX_BLOCKS * 64u], cb0[MAX_BLOCKS * 32u];
    memcpy(y0, g_y, sizeof(y0));
    memcpy(cb0, g_cb, sizeof(cb0));
    static uint8_t w[MAX_BLOCKS];
    static int32_t scratch[41u * 31u];
    const uint32_t scratch_len = 41u * 31u;
    memset(w, 0, sizeof(w));
    CHECK(jpeg_dct_blur(&info, &g_planes, w, NULL, 2u, scratch, scratch_len) == JPEG_DCT_OK);
    CHECK(memcmp(y0, g_y, sizeof(y0)) == 0 && memcmp(cb0, g_cb, sizeof(cb0)) == 0);

    /* Full weight on one block (row 10, col 21): AC gone, DC = 5x5 mean of the original DCs. */
    const uint32_t bi = 10u * 40u + 21u;
    w[bi] = 255u;
    CHECK(jpeg_dct_blur(&info, &g_planes, w, NULL, 2u, scratch, scratch_len) == JPEG_DCT_OK);
    int32_t sum = 0;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            sum += y0[64u * (uint32_t)((10 + dy) * 40 + 21 + dx)];
        }
    }
    const int32_t mean = sum >= 0 ? (sum + 12) / 25 : -((-sum + 12) / 25);
    CHECK(g_y[64u * bi] == mean);
    int nonzero_ac = 0;
    for (uint32_t k = 1u; k < 64u; ++k) {
        nonzero_ac |= g_y[64u * bi + k] != 0;
    }
    CHECK(nonzero_ac == 0);
    /* Its neighbours are untouched; the chroma block covering it (row 10, col 10) is blurred too. */
    CHECK(memcmp(g_y + 64u * (bi + 1u), y0 + 64u * (bi + 1u), 64u * sizeof(int16_t)) == 0);
    for (uint32_t k = 1u; k < 64u; ++k) {
        CHECK(g_cb[64u * (10u * 20u + 10u) + k] == 0);
    }
    /* The blurred stream still encodes and decodes to the same coefficients. */
    uint32_t out_len = 0u;
    CHECK(jpeg_dct_encode(&info, &g_enc, &g_planes, NULL, g_out, sizeof(g_out), &out_len) == JPEG_DCT_OK);
    static int16_t y1[MAX_BLOCKS * 64u];
    memcpy(y1, g_y, sizeof(y1));
    jpeg_dct_info_t info2;
    CHECK(decode_bytes(g_out, out_len, &info2) == JPEG_DCT_OK);
    CHECK(memcmp(y1, g_y, sizeof(y1)) == 0);

    /* Partial weight scales AC toward zero without changing sign. */
    CHECK(decode_bytes(jpeg, len, &info) == JPEG_DCT_OK);
    memset(w, 128u, sizeof(w));
    CHECK(jpeg_dct_blur(&info, &g_planes, w, NULL, 0u, scratch, scratch_len) == JPEG_DCT_OK);
    int ok = 1;
    for (uint32_t i = 0u; i < MAX_BLOCKS; ++i) {
        CHECK(g_y[64u * i] == y0[64u * i]); /* radius 0: the mean is the block's own DC */
        for (uint32_t k = 1u; k < 64u; ++k) {
            const int32_t a = y0[64u * i + k], b = g_y[64u * i + k];
            ok &= (b == a * 127 / 255);
        }
    }
    CHECK(ok);

    /* Corner block with full weight: the window is clipped to 3x3 at radius 2. */
    CHECK(decode_bytes(jpeg, len, &info) == JPEG_DCT_OK);
    memset(w, 0, sizeof(w));
    w[0] = 255u;
    CHECK(jpeg_dct_blur(&info, &g_planes, w, NULL, 2u, scratch, scratch_len) == JPEG_DCT_OK);
    sum = 0;
    for (uint32_t yy = 0u; yy < 3u; ++yy) {
        for (uint32_t xx = 0u; xx < 3u; ++xx) {
            sum += y0[64u * (yy * 40u + xx)];
        }
    }
    CHECK(g_y[0] == (sum >= 0 ? (sum + 4) / 9 : -((-sum + 4) / 9)));

    CHECK(jpeg_dct_blur(&info, &g_planes, w, NULL, 17u, scratch, scratch_len) == JPEG_DCT_ERR_ARG);

    /* Per-block radii: block (5,5) at radius 1 (3x3 mean), block (20,30) at radius 3 (7x7 mean). */
    CHECK(decode_bytes(jpeg, len, &info) == JPEG_DCT_OK);
    static uint8_t radii[MAX_BLOCKS];
    memset(w, 0, sizeof(w));
    memset(radii, 0, sizeof(radii));
    w[5u * 40u + 5u] = 255u;
    radii[5u * 40u + 5u] = 1u;
    w[20u * 40u + 30u] = 255u;
    radii[20u * 40u + 30u] = 3u;
    CHECK(jpeg_dct_blur(&info, &g_planes, w, radii, 9u, scratch, scratch_len) == JPEG_DCT_OK);
    const struct { uint32_t y, x, r; } cases[2] = {{5u, 5u, 1u}, {20u, 30u, 3u}};
    for (int c = 0; c < 2; ++c) {
        int32_t s = 0, n = 0;
        for (uint32_t yy = cases[c].y - cases[c].r; yy <= cases[c].y + cases[c].r; ++yy) {
            for (uint32_t xx = cases[c].x - cases[c].r; xx <= cases[c].x + cases[c].r; ++xx) {
                s += y0[64u * (yy * 40u + xx)];
                ++n;
            }
        }
        CHECK(g_y[64u * (cases[c].y * 40u + cases[c].x)] == (s >= 0 ? (s + n / 2) / n : -((-s + n / 2) / n)));
    }
    radii[0] = 17u;
    CHECK(jpeg_dct_blur(&info, &g_planes, w, radii, 2u, scratch, scratch_len) == JPEG_DCT_ERR_ARG);
    /* Radius 16 (the maximum) clips to the frame without reading outside the table. */
    memset(radii, 16u, sizeof(radii));
    memset(w, 255u, sizeof(w));
    CHECK(jpeg_dct_blur(&info, &g_planes, w, radii, 16u, scratch, scratch_len) == JPEG_DCT_OK);
    CHECK(jpeg_dct_blur(&info, &g_planes, w, NULL, 2u, scratch, scratch_len - 1u) == JPEG_DCT_ERR_SPACE);
    CHECK(jpeg_dct_blur(&info, &g_planes, NULL, NULL, 2u, scratch, scratch_len) == JPEG_DCT_ERR_ARG);
    CHECK(jpeg_dct_blur(NULL, &g_planes, w, NULL, 2u, scratch, scratch_len) == JPEG_DCT_ERR_ARG);
}

static void test_input(const uint8_t *jpeg, uint32_t len) {
    jpeg_dct_info_t info;
    CHECK(decode_bytes(jpeg, len, &info) == JPEG_DCT_OK);
    int8_t lut[256];
    for (int i = 0; i < 256; ++i) {
        lut[i] = (int8_t)(i - 128);
    }
    static int8_t in[MAX_BLOCKS * JPEG_DCT_INPUT_CHANNELS];
    CHECK(jpeg_dct_to_input_i8(&info, &g_planes, lut, in, sizeof(in)) == JPEG_DCT_OK);
    int ok = 1;
    for (uint32_t by = 0u; by < 30u; ++by) {
        for (uint32_t bx = 0u; bx < 40u; ++bx) {
            const int8_t *o = in + JPEG_DCT_INPUT_CHANNELS * (by * 40u + bx);
            for (uint32_t k = 0u; k < 64u; ++k) {
                int32_t v = g_y[64u * (by * 40u + bx) + k];
                v = v < -128 ? -128 : (v > 127 ? 127 : v);
                ok &= o[k] == v;
            }
            int32_t cb = g_cb[64u * (by * 20u + bx / 2u)];
            cb = cb < -128 ? -128 : (cb > 127 ? 127 : cb);
            ok &= o[64] == cb;
        }
    }
    CHECK(ok);
    /* Clamp boundaries. */
    g_y[0] = 2047;
    g_y[1] = -2047;
    g_y[2] = 127;
    g_y[3] = -128;
    CHECK(jpeg_dct_to_input_i8(&info, &g_planes, lut, in, sizeof(in)) == JPEG_DCT_OK);
    CHECK(in[0] == 127 && in[1] == -128 && in[2] == 127 && in[3] == -128);
    CHECK(jpeg_dct_to_input_i8(&info, &g_planes, lut, in, sizeof(in) - 1u) == JPEG_DCT_ERR_SPACE);
    CHECK(jpeg_dct_to_input_i8(&info, &g_planes, NULL, in, sizeof(in)) == JPEG_DCT_ERR_ARG);

    /* Decoding straight into the input gives the same bytes as the separate pass, and the same planes. */
    CHECK(decode_bytes(jpeg, len, &info) == JPEG_DCT_OK);
    CHECK(jpeg_dct_to_input_i8(&info, &g_planes, lut, in, sizeof(in)) == JPEG_DCT_OK);
    static int8_t fused[MAX_BLOCKS * JPEG_DCT_INPUT_CHANNELS];
    static int16_t y_ref[MAX_BLOCKS * 64u];
    memcpy(y_ref, g_y, sizeof(y_ref));
    memset(fused, 0x5A, sizeof(fused));
    jpeg_dct_planes_t with_input = g_planes;
    with_input.input = fused;
    with_input.input_len = sizeof(fused);
    CHECK(jpeg_dct_parse(jpeg, len, &info) == JPEG_DCT_OK && jpeg_dct_decode(&info, &g_dec, &with_input) == JPEG_DCT_OK);
    CHECK(memcmp(fused, in, sizeof(in)) == 0);
    CHECK(memcmp(y_ref, g_y, sizeof(y_ref)) == 0);
    with_input.input_len = sizeof(fused) - 1u;
    CHECK(jpeg_dct_decode(&info, &g_dec, &with_input) == JPEG_DCT_ERR_SPACE);
}

/* Offset of the first byte after the segment with this marker, or 0. */
static uint32_t find_marker(const uint8_t *j, uint32_t len, uint8_t marker) {
    for (uint32_t i = 2u; i + 4u <= len;) {
        if (j[i + 1] == marker) {
            return i;
        }
        if (j[i + 1] == 0xDAu) {
            return 0u;
        }
        i += 2u + (((uint32_t)j[i + 2] << 8) | j[i + 3]);
    }
    return 0u;
}

static void test_rejections(const uint8_t *jpeg, uint32_t len) {
    jpeg_dct_info_t info;
    uint8_t *m = malloc(len + 16u);

    CHECK(jpeg_dct_parse(NULL, len, &info) == JPEG_DCT_ERR_ARG);
    CHECK(jpeg_dct_parse(jpeg, 3u, &info) == JPEG_DCT_ERR_ARG);
    CHECK(jpeg_dct_parse(jpeg, len, NULL) == JPEG_DCT_ERR_ARG);
    CHECK(jpeg_dct_decode(NULL, &g_dec, &g_planes) == JPEG_DCT_ERR_ARG);

    memcpy(m, jpeg, len);
    m[1] = 0xD9u;
    CHECK(jpeg_dct_parse(m, len, &info) == JPEG_DCT_ERR_MARKER);

    /* Missing EOI, and truncation anywhere in the header or the scan. */
    CHECK(jpeg_dct_parse(jpeg, len - 2u, &info) == JPEG_DCT_ERR_MARKER);
    for (uint32_t cut = 4u; cut < len - 2u; cut += 37u) {
        memcpy(m, jpeg, cut);
        m[cut] = 0xFFu;
        m[cut + 1] = 0xD9u;
        const jpeg_dct_status_t st = decode_bytes(m, cut + 2u, &info);
        CHECK(st != JPEG_DCT_OK);
    }

    /* Progressive SOF2 and a non-zero restart interval are unsupported. */
    const uint32_t sof = find_marker(jpeg, len, 0xC0u);
    CHECK(sof != 0u);
    memcpy(m, jpeg, len);
    m[sof + 1] = 0xC2u;
    CHECK(jpeg_dct_parse(m, len, &info) == JPEG_DCT_ERR_UNSUPPORTED);
    memcpy(m, jpeg, len);
    m[sof + 4 + 7] = 0x22u; /* Y sampling 2x2 */
    CHECK(jpeg_dct_parse(m, len, &info) == JPEG_DCT_ERR_UNSUPPORTED);
    memcpy(m, jpeg, len);
    m[sof + 4 + 3] = 0x01u; /* width 0x0148 = 328, not a multiple of 16 */
    m[sof + 4 + 4] = 0x48u;
    CHECK(jpeg_dct_parse(m, len, &info) == JPEG_DCT_ERR_UNSUPPORTED);

    static const uint8_t dri[6] = {0xFF, 0xDD, 0x00, 0x04, 0x00, 0x10};
    memcpy(m, jpeg, 2u);
    memcpy(m + 2, dri, sizeof(dri));
    memcpy(m + 8, jpeg + 2, len - 2u);
    CHECK(jpeg_dct_parse(m, len + 6u, &info) == JPEG_DCT_ERR_UNSUPPORTED);
    m[6] = 0x00u;
    m[7] = 0x00u;
    CHECK(decode_bytes(m, len + 6u, &info) == JPEG_DCT_OK); /* interval 0 means none */

    /* A zero quantizer and a missing Huffman table. */
    const uint32_t dqt = find_marker(jpeg, len, 0xDBu);
    CHECK(dqt != 0u);
    memcpy(m, jpeg, len);
    m[dqt + 5] = 0u;
    CHECK(jpeg_dct_parse(m, len, &info) == JPEG_DCT_ERR_TABLE);
    const uint32_t dht = find_marker(jpeg, len, 0xC4u);
    CHECK(dht != 0u);
    memcpy(m, jpeg, len);
    m[dht + 1] = 0xFEu; /* COM: the first Huffman table disappears */
    CHECK(jpeg_dct_parse(m, len, &info) == JPEG_DCT_ERR_TABLE);
    memcpy(m, jpeg, len);
    for (uint32_t l = 1u; l <= 16u; ++l) {
        m[dht + 4 + l] = 0u; /* a table with no codes */
    }
    CHECK(jpeg_dct_parse(m, len, &info) == JPEG_DCT_ERR_TABLE);

    /* A restart marker inside the scan ends it without EOI. */
    CHECK(jpeg_dct_parse(jpeg, len, &info) == JPEG_DCT_OK);
    memcpy(m, jpeg, len);
    const uint32_t mid = info.header_len + info.scan_len / 2u;
    m[mid] = 0xFFu;
    m[mid + 1] = 0xD0u;
    CHECK(jpeg_dct_parse(m, len, &info) == JPEG_DCT_ERR_MARKER);

    /* Planes too small. */
    CHECK(jpeg_dct_parse(jpeg, len, &info) == JPEG_DCT_OK);
    jpeg_dct_planes_t small = g_planes;
    small.y_capacity = MAX_BLOCKS - 1u;
    CHECK(jpeg_dct_decode(&info, &g_dec, &small) == JPEG_DCT_ERR_SPACE);
    small = g_planes;
    small.cr = NULL;
    CHECK(jpeg_dct_decode(&info, &g_dec, &small) == JPEG_DCT_ERR_SPACE);

    /* Out-of-range coefficients are refused by the encoder rather than wrapped. */
    CHECK(decode_bytes(jpeg, len, &info) == JPEG_DCT_OK);
    g_y[5] = 1024;
    uint32_t n = 0u;
    CHECK(jpeg_dct_encode(&info, &g_enc, &g_planes, NULL, g_out, sizeof(g_out), &n) == JPEG_DCT_ERR_RANGE);
    g_y[5] = 0;
    g_y[0] = 2048;
    CHECK(jpeg_dct_encode(&info, &g_enc, &g_planes, NULL, g_out, sizeof(g_out), &n) == JPEG_DCT_ERR_RANGE);
    free(m);
}

/* Copying unchanged MCUs gives exactly the full re-encode, for any blur pattern. */
static void test_splice(const uint8_t *jpeg, uint32_t len) {
    jpeg_dct_info_t info;
    static uint8_t full[64 * 1024], spliced[64 * 1024];
    static uint8_t dirty[MAX_BLOCKS / 2u], w[MAX_BLOCKS], radii[MAX_BLOCKS];
    static int32_t scratch[41u * 31u];
    uint32_t n_full = 0u, n_spliced = 0u;

    CHECK(decode_bytes(jpeg, len, &info) == JPEG_DCT_OK);
    uint32_t stuffed = 0u; /* 0xFF 0x00 pairs: one data byte each */
    for (uint32_t i = 0u; i + 1u < info.scan_len; ++i) {
        stuffed += info.scan[i] == 0xFFu && info.scan[i + 1u] == 0x00u;
    }
    const uint32_t data_bits = 8u * (info.scan_len - stuffed);
    CHECK(g_mcu_bits[0] == 0u && g_mcu_bits[600] <= data_bits && g_mcu_bits[600] + 8u > data_bits);
    memset(dirty, 0, sizeof(dirty));
    CHECK(jpeg_dct_encode(&info, &g_enc, &g_planes, dirty, spliced, sizeof(spliced), &n_spliced) == JPEG_DCT_OK);
    CHECK(n_spliced == len && memcmp(spliced, jpeg, len) == 0); /* all copied */
    memset(dirty, 1, sizeof(dirty));
    CHECK(jpeg_dct_encode(&info, &g_enc, &g_planes, dirty, spliced, sizeof(spliced), &n_spliced) == JPEG_DCT_OK);
    CHECK(n_spliced == len && memcmp(spliced, jpeg, len) == 0); /* all re-encoded */

    uint32_t seed = 7u;
    int same = 1;
    for (int iter = 0; iter < 200; ++iter) {
        CHECK(decode_bytes(jpeg, len, &info) == JPEG_DCT_OK);
        memset(w, 0, sizeof(w));
        memset(radii, 0, sizeof(radii));
        const int rects = 1 + iter % 3;
        for (int r = 0; r < rects; ++r) {
            seed = seed * 1664525u + 1013904223u;
            const uint32_t x0 = (seed >> 8) % 40u, y0 = (seed >> 16) % 30u;
            const uint32_t ww = 1u + (seed >> 4) % 12u, hh = 1u + (seed >> 12) % 10u;
            for (uint32_t y = y0; y < y0 + hh && y < 30u; ++y) {
                for (uint32_t x = x0; x < x0 + ww && x < 40u; ++x) {
                    w[y * 40u + x] = (uint8_t)(64u + (seed >> 20) % 192u);
                    radii[y * 40u + x] = (uint8_t)(1u + (seed >> 24) % 6u);
                }
            }
        }
        CHECK(jpeg_dct_blur(&info, &g_planes, w, radii, 2u, scratch, 41u * 31u) == JPEG_DCT_OK);
        for (uint32_t m = 0u; m < 600u; ++m) {
            const uint32_t y = m / 20u, x = m % 20u;
            dirty[m] = (uint8_t)(w[y * 40u + 2u * x] != 0u || w[y * 40u + 2u * x + 1u] != 0u);
        }
        CHECK(jpeg_dct_encode(&info, &g_enc, &g_planes, NULL, full, sizeof(full), &n_full) == JPEG_DCT_OK);
        CHECK(jpeg_dct_encode(&info, &g_enc, &g_planes, dirty, spliced, sizeof(spliced), &n_spliced) == JPEG_DCT_OK);
        same &= n_full == n_spliced && memcmp(full, spliced, n_full) == 0;
    }
    CHECK(same);

    /* Rejections: no offsets, corrupt offsets, output over the source, too little room. */
    CHECK(decode_bytes(jpeg, len, &info) == JPEG_DCT_OK);
    memset(dirty, 0, sizeof(dirty));
    jpeg_dct_planes_t no_bits = g_planes;
    no_bits.mcu_bits = NULL;
    CHECK(jpeg_dct_encode(&info, &g_enc, &no_bits, dirty, spliced, sizeof(spliced), &n_spliced) == JPEG_DCT_ERR_ARG);
    CHECK(jpeg_dct_encode(&info, &g_enc, &no_bits, NULL, spliced, sizeof(spliced), &n_spliced) == JPEG_DCT_OK);
    no_bits = g_planes;
    no_bits.mcu_capacity = 600u;
    CHECK(jpeg_dct_encode(&info, &g_enc, &no_bits, dirty, spliced, sizeof(spliced), &n_spliced) == JPEG_DCT_ERR_ARG);
    CHECK(jpeg_dct_decode(&info, &g_dec, &no_bits) == JPEG_DCT_ERR_SPACE);
    CHECK(decode_bytes(jpeg, len, &info) == JPEG_DCT_OK);
    const uint32_t saved = g_mcu_bits[300];
    g_mcu_bits[300] = g_mcu_bits[301] + 1u;
    CHECK(jpeg_dct_encode(&info, &g_enc, &g_planes, dirty, spliced, sizeof(spliced), &n_spliced) == JPEG_DCT_ERR_ARG);
    g_mcu_bits[300] = saved;
    const uint32_t saved_end = g_mcu_bits[600];
    g_mcu_bits[600] = 8u * info.scan_len + 1u;
    g_mcu_bits[599] = g_mcu_bits[599] < g_mcu_bits[600] ? g_mcu_bits[599] : g_mcu_bits[600];
    CHECK(jpeg_dct_encode(&info, &g_enc, &g_planes, dirty, spliced, sizeof(spliced), &n_spliced) == JPEG_DCT_ERR_ARG);
    g_mcu_bits[600] = saved_end;
    uint8_t *copy = malloc(len + 64u);
    memcpy(copy, jpeg, len);
    CHECK(decode_bytes(copy, len, &info) == JPEG_DCT_OK);
    CHECK(jpeg_dct_encode(&info, &g_enc, &g_planes, dirty, copy, len + 64u, &n_spliced) == JPEG_DCT_ERR_ARG);
    free(copy);
    CHECK(decode_bytes(jpeg, len, &info) == JPEG_DCT_OK);
    for (uint32_t cap = 0u; cap < len; cap += (cap < 64u || cap > len - 64u) ? 1u : 131u) {
        uint32_t n = 99u;
        CHECK(jpeg_dct_encode(&info, &g_enc, &g_planes, dirty, spliced, cap, &n) == JPEG_DCT_ERR_SPACE && n == 0u);
    }
}

/* Random corruption of the scan: never crashes, never reads past the input, any status is allowed. */
static void test_fuzz(const uint8_t *jpeg, uint32_t len) {
    jpeg_dct_info_t info;
    CHECK(jpeg_dct_parse(jpeg, len, &info) == JPEG_DCT_OK);
    const uint32_t hdr = info.header_len;
    uint8_t *m = malloc(len);
    uint32_t seed = 12345u, failures = 0u;
    for (int iter = 0; iter < 3000; ++iter) {
        memcpy(m, jpeg, len);
        const int flips = 1 + iter % 8;
        for (int f = 0; f < flips; ++f) {
            seed = seed * 1664525u + 1013904223u;
            const uint32_t pos = hdr + (seed >> 8) % (len - hdr - 2u);
            m[pos] ^= (uint8_t)(1u << ((seed >> 4) & 7u));
        }
        failures += decode_bytes(m, len, &info) != JPEG_DCT_OK;
    }
    CHECK(failures > 0u);
    free(m);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <camera.jpg>...\n", argv[0]);
        return 2;
    }
    for (int i = 1; i < argc; ++i) {
        uint32_t len = 0u;
        uint8_t *jpeg = load(argv[i], &len);
        test_round_trip(jpeg, len);
        test_blur(jpeg, len);
        test_input(jpeg, len);
        test_rejections(jpeg, len);
        test_splice(jpeg, len);
        test_fuzz(jpeg, len);
        free(jpeg);
    }
    printf("jpeg_dct_test: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
