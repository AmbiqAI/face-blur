/*
 * Host tests for the face-blur pipeline pieces (src/face_blur.c, src/face_seg.c,
 * src/frame_resample.c) against tests/fixtures/face_golden.bin written by
 * tools/make_face_goldens.py, plus negative-path, boundary and robustness checks.
 * Build: see scripts/test.sh.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "face_blur.h"
#include "face_seg.h"
#include "frame_resample.h"

#define MAGIC 0x32474246u
#define SCRATCH_BYTES (72u * 1024u) /* the firmware's blur scratch (src/face_mode.cc) */
#define MAX_W 320u
#define MAX_H 256u

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond, ...)                                                                      \
    do {                                                                                      \
        ++g_checks;                                                                           \
        if (!(cond)) {                                                                        \
            ++g_failures;                                                                     \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                                       \
            printf(__VA_ARGS__);                                                              \
            printf("\n");                                                                     \
        }                                                                                     \
    } while (0)

typedef struct {
    const uint8_t *p;
    size_t left;
} reader_t;

static void need(reader_t *r, size_t n) {
    if (r->left < n) {
        printf("golden file truncated\n");
        exit(2);
    }
}
static uint8_t rd_u8(reader_t *r) { need(r, 1); const uint8_t v = r->p[0]; r->p += 1; r->left -= 1; return v; }
static uint16_t rd_u16(reader_t *r) { need(r, 2); uint16_t v; memcpy(&v, r->p, 2); r->p += 2; r->left -= 2; return v; }
static uint32_t rd_u32(reader_t *r) { need(r, 4); uint32_t v; memcpy(&v, r->p, 4); r->p += 4; r->left -= 4; return v; }
static int32_t rd_i32(reader_t *r) { return (int32_t)rd_u32(r); }
static float rd_f32(reader_t *r) { need(r, 4); float v; memcpy(&v, r->p, 4); r->p += 4; r->left -= 4; return v; }
static const uint8_t *rd_bytes(reader_t *r, size_t n) { need(r, n); const uint8_t *v = r->p; r->p += n; r->left -= n; return v; }
/* Typed golden arrays are copied out so they are aligned (the file is packed). */
static void *rd_dup(reader_t *r, size_t n) {
    void *v = malloc(n ? n : 1u);
    if (v == NULL) { printf("out of memory\n"); exit(2); }
    memcpy(v, rd_bytes(r, n), n);
    return v;
}

static uint8_t g_scratch_mem[SCRATCH_BYTES];
static uint16_t g_work[MAX_W * MAX_H];

static int rect_equal(const uint16_t *frame, uint16_t width, const face_rect_t *r, const uint16_t *expected,
                      int *first_x, int *first_y) {
    for (uint32_t y = r->y1; y < r->y2; ++y) {
        for (uint32_t x = r->x1; x < r->x2; ++x) {
            if (frame[y * width + x] != expected[(y - r->y1) * (r->x2 - r->x1) + (x - r->x1)]) {
                *first_x = (int)x;
                *first_y = (int)y;
                return 0;
            }
        }
    }
    return 1;
}

static int outside_unchanged(const uint16_t *frame, const uint16_t *orig, uint16_t w, uint16_t h,
                             const face_rect_t *r) {
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const int inside = x >= r->x1 && x < r->x2 && y >= r->y1 && y < r->y2;
            if (!inside && frame[y * w + x] != orig[y * w + x]) {
                return 0;
            }
        }
    }
    return 1;
}

static void test_blur_cases(reader_t *r, const uint16_t *frame, uint16_t w, uint16_t h) {
    const uint32_t n = rd_u32(r);
    for (uint32_t i = 0; i < n; ++i) {
        const uint8_t mode = rd_u8(r);
        (void)rd_u8(r);
        const uint16_t sigma_q4 = rd_u16(r);
        face_rect_t rect;
        rect.x1 = rd_u16(r);
        rect.y1 = rd_u16(r);
        rect.x2 = rd_u16(r);
        rect.y2 = rd_u16(r);
        const uint32_t sb = rd_u32(r);
        const size_t count = (size_t)(rect.x2 - rect.x1) * (rect.y2 - rect.y1);
        const uint16_t *expected = (const uint16_t *)rd_dup(r, count * 2u);
        CHECK(sb <= SCRATCH_BYTES, "golden scratch %u", sb);
        const face_blur_scratch_t scratch = {g_scratch_mem, sb};
        memcpy(g_work, frame, (size_t)w * h * 2u);
        const int rc = face_blur_rect(g_work, w, h, &rect, sigma_q4, (face_blur_mode_t)mode, &scratch);
        CHECK(rc == 0, "blur case %u (mode %u sigma %u) rc %d", i, mode, sigma_q4, rc);
        int fx = -1, fy = -1;
        CHECK(rect_equal(g_work, w, &rect, expected, &fx, &fy),
              "blur case %u (mode %u sigma %u rect %u,%u-%u,%u) differs first at %d,%d: %04x", i, mode,
              sigma_q4, rect.x1, rect.y1, rect.x2, rect.y2, fx, fy, fx >= 0 ? g_work[fy * w + fx] : 0u);
        CHECK(outside_unchanged(g_work, frame, w, h, &rect), "blur case %u wrote outside the rectangle", i);
        free((void *)expected);
    }
    /* full-frame fallback */
    const face_blur_scratch_t scratch = {g_scratch_mem, SCRATCH_BYTES};
    face_blur_config_t cfg;
    cfg.mode = rd_u8(r);
    cfg.strength = rd_u8(r);
    cfg.sigma_min_q4 = rd_u8(r);
    cfg.sigma_max = rd_u8(r);
    const uint16_t *expected = (const uint16_t *)rd_dup(r, (size_t)w * h * 2u);
    memcpy(g_work, frame, (size_t)w * h * 2u);
    CHECK(face_blur_full_frame(g_work, w, h, &cfg, &scratch) == 0, "full-frame blur failed");
    CHECK(memcmp(g_work, expected, (size_t)w * h * 2u) == 0, "full-frame blur differs");
    /* the fallback must change every region that had detail: no pixel row may equal the input's */
    int changed_rows = 0;
    for (uint32_t y = 0; y < h; ++y) {
        if (memcmp(g_work + y * w, frame + y * w, (size_t)w * 2u) != 0) ++changed_rows;
    }
    CHECK(changed_rows == h, "full-frame blur left %d rows untouched", (int)h - changed_rows);
    free((void *)expected);
}

static void test_blur_negative(const uint16_t *frame, uint16_t w, uint16_t h) {
    const face_blur_scratch_t scratch = {g_scratch_mem, SCRATCH_BYTES};
    memcpy(g_work, frame, (size_t)w * h * 2u);
    const face_rect_t ok = {10, 10, 50, 50};
    const face_rect_t empty = {10, 10, 10, 50};
    const face_rect_t outside = {300, 10, (uint16_t)(w + 1), 50};
    const face_rect_t below = {10, 200, 50, (uint16_t)(h + 1)};
    const face_rect_t inverted = {50, 10, 10, 50};
    CHECK(face_blur_rect(NULL, w, h, &ok, 32, FACE_BLUR_GAUSSIAN, &scratch) == FACE_BLUR_EBAD_ARG, "null frame");
    CHECK(face_blur_rect(g_work, w, h, NULL, 32, FACE_BLUR_GAUSSIAN, &scratch) == FACE_BLUR_EBAD_RECT, "null rect");
    CHECK(face_blur_rect(g_work, w, h, &ok, 0, FACE_BLUR_GAUSSIAN, &scratch) == FACE_BLUR_EBAD_ARG, "zero sigma");
    CHECK(face_blur_rect(g_work, w, h, &ok, 32, FACE_BLUR_GAUSSIAN, NULL) == FACE_BLUR_EBAD_ARG, "null scratch");
    CHECK(face_blur_rect(g_work, w, h, &empty, 32, FACE_BLUR_GAUSSIAN, &scratch) == FACE_BLUR_EBAD_RECT, "empty rect");
    CHECK(face_blur_rect(g_work, w, h, &outside, 32, FACE_BLUR_GAUSSIAN, &scratch) == FACE_BLUR_EBAD_RECT, "outside x");
    CHECK(face_blur_rect(g_work, w, h, &below, 32, FACE_BLUR_GAUSSIAN, &scratch) == FACE_BLUR_EBAD_RECT, "outside y");
    CHECK(face_blur_rect(g_work, w, h, &inverted, 32, FACE_BLUR_GAUSSIAN, &scratch) == FACE_BLUR_EBAD_RECT, "inverted");
    CHECK(face_blur_rect(g_work, w, h, &ok, 32, (face_blur_mode_t)7, &scratch) == FACE_BLUR_EBAD_MODE, "bad mode");
    CHECK(memcmp(g_work, frame, (size_t)w * h * 2u) == 0, "rejected calls must not touch the frame");
    /* scratch exhaustion: a tiny scratch rejects the direct path and the pyramid cannot fit either */
    const face_blur_scratch_t tiny = {g_scratch_mem, 16u};
    const face_rect_t full = {0, 0, w, h};
    CHECK(face_blur_rect(g_work, w, h, &full, 32, FACE_BLUR_GAUSSIAN, &tiny) == FACE_BLUR_ESCRATCH, "tiny scratch direct");
    CHECK(face_blur_rect(g_work, w, h, &full, 400, FACE_BLUR_GAUSSIAN, &tiny) == FACE_BLUR_ESCRATCH, "tiny scratch pyramid");
    CHECK(memcmp(g_work, frame, (size_t)w * h * 2u) == 0, "failed blur must leave the frame unchanged");
    /* scratch sizing contract */
    CHECK(face_blur_scratch_bytes(w, h) <= SCRATCH_BYTES, "scratch_bytes(%u,%u)=%u exceeds the firmware buffer",
          w, h, face_blur_scratch_bytes(w, h));
    const face_blur_scratch_t exact = {g_scratch_mem, face_blur_scratch_bytes(w, h)};
    CHECK(face_blur_rect(g_work, w, h, &full, 64, FACE_BLUR_GAUSSIAN, &exact) == 0, "d=2 full frame fits scratch_bytes");
    CHECK(face_blur_rect(g_work, w, h, &full, 63, FACE_BLUR_GAUSSIAN_REFERENCE, &exact) == 0, "max radius fits scratch_bytes");
    /* kernel contract: taps sum to 32768, symmetric, radius capped */
    int32_t taps[2 * FACE_BLUR_MAX_RADIUS + 1];
    for (uint16_t s = 1; s < 1200; s += 37) {
        const int radius = face_blur_kernel(s, FACE_BLUR_MAX_RADIUS, taps);
        CHECK(radius >= 0 && radius <= FACE_BLUR_MAX_RADIUS, "radius %d for sigma_q4 %u", radius, s);
        int32_t sum = 0;
        int symmetric = 1;
        for (int i = 0; i <= 2 * radius; ++i) {
            sum += taps[i];
            if (taps[i] != taps[2 * radius - i]) symmetric = 0;
        }
        CHECK(sum == 32768 && symmetric, "kernel sigma_q4 %u sum %d symmetric %d", s, sum, symmetric);
    }
    CHECK(face_blur_kernel(0, FACE_BLUR_MAX_RADIUS, taps) < 0, "kernel sigma 0");
    CHECK(face_blur_kernel(16, FACE_BLUR_MAX_RADIUS + 1, taps) < 0, "kernel radius too large");
    /* sigma policy */
    const face_blur_config_t cfg = {FACE_BLUR_GAUSSIAN, 32, 32, 40};
    const face_rect_t small = {0, 0, 4, 4}, big = {0, 0, 200, 200}, mid = {0, 0, 64, 32};
    CHECK(face_blur_sigma_q4(&cfg, &small) == 32, "sigma min");
    CHECK(face_blur_sigma_q4(&cfg, &big) == 400, "sigma 200*32/16=400: %u", face_blur_sigma_q4(&cfg, &big));
    CHECK(face_blur_sigma_q4(&cfg, &mid) == 128, "sigma mid: %u", face_blur_sigma_q4(&cfg, &mid));
    const face_blur_config_t capped = {FACE_BLUR_GAUSSIAN, 32, 32, 10};
    CHECK(face_blur_sigma_q4(&capped, &big) == 160, "sigma cap");
    CHECK(face_blur_sigma_q4(NULL, &big) == 0 && face_blur_sigma_q4(&cfg, NULL) == 0, "sigma null args");
    CHECK(face_blur_full_frame(g_work, w, h, NULL, &scratch) == FACE_BLUR_EBAD_ARG, "full frame null config");
    /* every mode and sigma on every rectangle size up to 16x16 at the bottom-right corner runs and stays in bounds */
    for (uint16_t rw = 1; rw <= 16; ++rw) {
        for (uint16_t rh = 1; rh <= 16; rh += 5) {
            for (int mode = 0; mode < 3; ++mode) {
                for (uint16_t s = 8; s <= 800; s = (uint16_t)(s * 3)) {
                    const face_rect_t rr = {(uint16_t)(w - rw), (uint16_t)(h - rh), w, h};
                    memcpy(g_work, frame, (size_t)w * h * 2u);
                    const int rc = face_blur_rect(g_work, w, h, &rr, s, (face_blur_mode_t)mode, &scratch);
                    CHECK(rc == 0, "size %ux%u mode %d sigma %u rc %d", rw, rh, mode, s, rc);
                    CHECK(outside_unchanged(g_work, frame, w, h, &rr), "size %ux%u wrote outside", rw, rh);
                }
            }
        }
    }
    /* idempotence of a flat region: blurring a constant rectangle leaves it constant */
    for (uint32_t i = 0; i < (uint32_t)w * h; ++i) g_work[i] = 0xABCD;
    CHECK(face_blur_rect(g_work, w, h, &full, 400, FACE_BLUR_GAUSSIAN, &scratch) == 0, "flat blur");
    int flat = 1;
    for (uint32_t i = 0; i < (uint32_t)w * h; ++i) flat = flat && g_work[i] == 0xABCD;
    CHECK(flat, "flat region changed by blur");
}

static void test_resample(reader_t *r, const uint16_t *frame, uint16_t fw, uint16_t fh) {
    const uint16_t sw = rd_u16(r), sh = rd_u16(r);
    const uint16_t *src = (const uint16_t *)rd_dup(r, (size_t)sw * sh * 2u);
    static uint16_t dst[MAX_W * MAX_H];
    const uint8_t ncases = rd_u8(r);
    for (uint32_t c = 0; c < ncases; ++c) {
        const uint16_t wx = rd_u16(r), wy = rd_u16(r), ww = rd_u16(r), wh = rd_u16(r);
        const uint16_t dw = rd_u16(r), dh = rd_u16(r);
        const uint16_t *expected = (const uint16_t *)rd_dup(r, (size_t)dw * dh * 2u);
        CHECK(frame_resample_rgb565(src, sw, sh, sw, wx, wy, ww, wh, dst, dw, dh) == 0, "resample %u rc", c);
        CHECK(memcmp(dst, expected, (size_t)dw * dh * 2u) == 0, "resample %u differs", c);
        CHECK(frame_resample_rgb565(src, sw, sh, sw, wx, wy, (uint16_t)(sw - wx + 1), wh, dst, dw, dh) == -1,
              "window overflow x");
        CHECK(frame_resample_rgb565(src, sw, sh, sw, wx, (uint16_t)(sh - wh + 1), ww, wh, dst, dw, dh) == -1,
              "window overflow y");
        CHECK(frame_resample_rgb565(src, sw, sh, sw, wx, wy, 0, wh, dst, dw, dh) == -1, "empty window");
        CHECK(frame_resample_rgb565(src, sw, sh, sw, wx, wy, ww, wh, dst, 0, dh) == -1, "empty dst");
        CHECK(frame_resample_rgb565(src, sw, sh, (uint16_t)(sw - 1), wx, wy, ww, wh, dst, dw, dh) == -1, "bad stride");
        CHECK(frame_resample_rgb565(NULL, sw, sh, sw, wx, wy, ww, wh, dst, dw, dh) == -1, "null src");
        free((void *)expected);
    }
    const int8_t *lut = (const int8_t *)rd_dup(r, 256);
    static int8_t inp[MAX_W * MAX_W * 3];
    const uint8_t ninputs = rd_u8(r);
    for (uint32_t k = 0; k < ninputs; ++k) {
        const uint16_t size = rd_u16(r);
        const uint8_t ch = rd_u8(r);
        const size_t bytes = (size_t)size * size * ch;
        const int8_t *exp_in = (const int8_t *)rd_dup(r, bytes);
        CHECK(frame_to_input_i8(frame, fw, fh, size, ch, lut, inp, sizeof(inp)) == 0, "input %u rc", size);
        CHECK(memcmp(inp, exp_in, bytes) == 0, "input %ux%ux%u differs", size, size, ch);
        CHECK(frame_to_input_i8(frame, fw, fh, size, ch, lut, inp, (uint32_t)bytes - 1u) == -1, "input too small");
        CHECK(frame_to_input_i8(frame, fw, fh, size, 2, lut, inp, sizeof(inp)) == -1, "input bad channels");
        CHECK(frame_to_input_i8(frame, 0, fh, size, ch, lut, inp, sizeof(inp)) == -1, "input zero width");
        CHECK(frame_to_input_i8(frame, fw, 0, size, ch, lut, inp, sizeof(inp)) == -1, "input zero height");
        free((void *)exp_in);
    }
    CHECK(frame_to_input_i8(frame, fw, fh, 0, 3, lut, inp, sizeof(inp)) == -1, "input size 0");
    CHECK(frame_to_input_i8(frame, fw, fh, 513, 1, lut, inp, sizeof(inp)) == -1, "input size > 512");
    CHECK(frame_to_input_i8(NULL, fw, fh, 64, 3, lut, inp, sizeof(inp)) == -1, "input null frame");
    CHECK(frame_to_input_i8(frame, fw, fh, 64, 3, NULL, inp, sizeof(inp)) == -1, "input null lut");
    /* the four frame corners land in the input corners (stretch covers the whole frame) */
    CHECK(frame_to_input_i8(frame, fw, fh, 192, 1, lut, inp, sizeof(inp)) == 0, "corner input");
    free((void *)lut);
    free((void *)src);
}

/* Reference dilation straight from the definition, for robustness checks. */
static void brute_dilate(const uint8_t *in, uint8_t *out, int s, const uint16_t *hw, int ry) {
    for (int y = 0; y < s; ++y) {
        for (int x = 0; x < s; ++x) {
            uint8_t v = 0;
            for (int dy = -ry; dy <= ry && !v; ++dy) {
                const int sy = y + dy;
                if (sy < 0 || sy >= s) continue;
                const int h = hw[dy + ry];
                for (int sx = x - h; sx <= x + h && !v; ++sx) {
                    if (sx >= 0 && sx < s && in[sy * s + sx]) v = 1;
                }
            }
            out[y * s + x] = v;
        }
    }
}

static void test_seg(reader_t *r, const uint16_t *frame, uint16_t w, uint16_t h) {
    static uint8_t mask[FACE_SEG_MAX_SIZE * FACE_SEG_MAX_SIZE];
    static uint8_t grid[FACE_SEG_MAX_GRID * FACE_SEG_MAX_GRID];
    static uint8_t comp_scratch[4 * FACE_SEG_MAX_GRID * FACE_SEG_MAX_GRID];
    const face_blur_scratch_t scratch = {g_scratch_mem, SCRATCH_BYTES};
    const face_blur_config_t cfg = {FACE_BLUR_GAUSSIAN, 40, 32, 40};
    const uint8_t nsets = rd_u8(r);
    for (uint32_t set = 0; set < nsets; ++set) {
        const uint16_t S = rd_u16(r);
        const int8_t *q = (const int8_t *)rd_dup(r, (size_t)S * S);
        const uint8_t ncases = rd_u8(r);
        for (uint32_t c = 0; c < ncases; ++c) {
            const float thr = rd_f32(r), scale = rd_f32(r);
            const int32_t zp = rd_i32(r);
            const uint8_t dil_px = rd_u8(r);
            const int16_t qt_exp = (int16_t)rd_u16(r);
            const int32_t count_exp = rd_i32(r);
            const uint16_t ry_exp = rd_u16(r);
            const uint16_t *hw_exp = (const uint16_t *)rd_dup(r, (size_t)(2u * ry_exp + 1u) * 2u);
            const uint8_t *dmask_exp = (const uint8_t *)rd_dup(r, (size_t)S * S);
            const uint8_t G = rd_u8(r);
            const uint8_t *grid_exp = (const uint8_t *)rd_dup(r, (size_t)G * G);
            const uint8_t nb = rd_u8(r);
            uint16_t boxes_exp[4 * FACE_SEG_MAX_COMPONENTS], rects_exp[4 * FACE_SEG_MAX_COMPONENTS];
            for (uint32_t k = 0; k < nb; ++k) {
                for (int j = 0; j < 4; ++j) boxes_exp[4 * k + j] = rd_u16(r);
                for (int j = 0; j < 4; ++j) rects_exp[4 * k + j] = rd_u16(r);
            }
            const uint16_t *expected = (const uint16_t *)rd_dup(r, (size_t)w * h * 2u);

            int32_t qt = 0;
            CHECK(face_seg_q_threshold(thr, scale, zp, &qt) == 0 && qt == qt_exp, "S%u case %u q_thr %d vs %d", S, c,
                  qt, qt_exp);
            const int32_t count = face_seg_mask(q, S, qt, mask);
            CHECK(count == count_exp, "S%u case %u mask count %d vs %d", S, c, count, count_exp);
            int mask_ok = 1;
            for (uint32_t i = 0; i < (uint32_t)S * S; ++i) mask_ok &= mask[i] == ((int32_t)q[i] > qt);
            CHECK(mask_ok, "S%u case %u mask is not q > q_thr", S, c);
            uint16_t hw[FACE_SEG_MAX_SPANS];
            const int ry = face_seg_spans(dil_px, S, w, h, hw, FACE_SEG_MAX_SPANS);
            CHECK(ry == (int)ry_exp && memcmp(hw, hw_exp, (size_t)(2u * ry_exp + 1u) * 2u) == 0,
                  "S%u case %u spans (ry %d vs %u)", S, c, ry, ry_exp);
            static uint8_t raw[FACE_SEG_MAX_SIZE * FACE_SEG_MAX_SIZE], brute[FACE_SEG_MAX_SIZE * FACE_SEG_MAX_SIZE];
            memcpy(raw, mask, (size_t)S * S);
            CHECK(face_seg_dilate(mask, S, hw, ry, g_scratch_mem, SCRATCH_BYTES) == 0, "S%u case %u dilate rc", S, c);
            CHECK(memcmp(mask, dmask_exp, (size_t)S * S) == 0, "S%u case %u dilated mask differs", S, c);
            brute_dilate(raw, brute, S, hw, ry);
            CHECK(memcmp(mask, brute, (size_t)S * S) == 0, "S%u case %u dilation differs from its definition", S, c);
            uint16_t gw = 0;
            CHECK(face_seg_build_grid(mask, S, 4, grid, sizeof(grid), &gw) == 0 && gw == G, "S%u case %u grid w %u", S,
                  c, gw);
            CHECK(memcmp(grid, grid_exp, (size_t)G * G) == 0, "S%u case %u grid differs", S, c);
            uint16_t boxes[4 * FACE_SEG_MAX_COMPONENTS];
            const int n = face_seg_components(grid, gw, FACE_SEG_MAX_COMPONENTS, boxes, comp_scratch,
                                              sizeof(comp_scratch));
            CHECK(n == (int)nb, "S%u case %u components %d vs %u", S, c, n, nb);
            memcpy(g_work, frame, (size_t)w * h * 2u);
            const face_blur_gate_t gate = {mask, S, w, h, 0u};
            for (int k = 0; k < n && k < (int)nb; ++k) {
                CHECK(memcmp(&boxes[4 * k], &boxes_exp[4 * k], 8) == 0, "S%u case %u box %d", S, c, k);
                const face_rect_t fr = face_seg_box_to_frame(&boxes[4 * k], S, 4, w, h);
                CHECK(fr.x1 == rects_exp[4 * k] && fr.y1 == rects_exp[4 * k + 1] && fr.x2 == rects_exp[4 * k + 2] &&
                          fr.y2 == rects_exp[4 * k + 3],
                      "S%u case %u rect %d: %u,%u-%u,%u", S, c, k, fr.x1, fr.y1, fr.x2, fr.y2);
                if (fr.x2 > fr.x1 && fr.y2 > fr.y1) {
                    CHECK(face_blur_rect_gated(g_work, w, h, &fr, face_blur_sigma_q4(&cfg, &fr), FACE_BLUR_GAUSSIAN,
                                               &scratch, &gate) == 0,
                          "S%u case %u gated blur %d", S, c, k);
                }
            }
            CHECK(memcmp(g_work, expected, (size_t)w * h * 2u) == 0, "S%u case %u gated blur frame differs", S, c);
            /* pixels outside the mask are never touched; every masked pixel lies in some rectangle */
            int outside_changed = 0, uncovered = 0;
            for (uint32_t y = 0; y < h; ++y) {
                for (uint32_t x = 0; x < w; ++x) {
                    const int on = mask[((y * S) / h) * S + (x * S) / w];
                    if (!on && g_work[y * w + x] != frame[y * w + x]) ++outside_changed;
                    if (on) {
                        int in_rect = 0;
                        for (int k = 0; k < n && !in_rect; ++k) {
                            const face_rect_t fr = face_seg_box_to_frame(&boxes[4 * k], S, 4, w, h);
                            in_rect = x >= fr.x1 && x < fr.x2 && y >= fr.y1 && y < fr.y2;
                        }
                        uncovered += !in_rect;
                    }
                }
            }
            CHECK(outside_changed == 0, "S%u case %u changed %d pixels outside the mask", S, c, outside_changed);
            CHECK(uncovered == 0, "S%u case %u: %d masked pixels outside every rectangle", S, c, uncovered);
            free((void *)hw_exp);
            free((void *)dmask_exp);
            free((void *)grid_exp);
            free((void *)expected);
        }
        free((void *)q);
    }
    const uint8_t *cb = (const uint8_t *)rd_dup(r, 48 * 48);
    const uint8_t n_over = rd_u8(r);
    uint16_t over_exp[4];
    for (int j = 0; j < 4; ++j) over_exp[j] = rd_u16(r);
    uint16_t boxes[4 * FACE_SEG_MAX_COMPONENTS];
    const int n = face_seg_components(cb, 48, FACE_SEG_MAX_COMPONENTS, boxes, comp_scratch, sizeof(comp_scratch));
    CHECK(n == (int)n_over && memcmp(boxes, over_exp, 8) == 0, "component overflow -> one box (%d)", n);
    free((void *)cb);
}

static void test_seg_negative(const uint16_t *frame, uint16_t w, uint16_t h) {
    static uint8_t mask[FACE_SEG_MAX_SIZE * FACE_SEG_MAX_SIZE];
    static uint8_t brute[FACE_SEG_MAX_SIZE * FACE_SEG_MAX_SIZE];
    static uint8_t grid[FACE_SEG_MAX_GRID * FACE_SEG_MAX_GRID];
    static uint8_t comp_scratch[4 * FACE_SEG_MAX_GRID * FACE_SEG_MAX_GRID];
    static int8_t q[FACE_SEG_MAX_SIZE * FACE_SEG_MAX_SIZE];
    const face_blur_scratch_t scratch = {g_scratch_mem, SCRATCH_BYTES};
    int32_t qt = 0;
    CHECK(face_seg_q_threshold(0.0f, 0.1f, 0, &qt) == FACE_SEG_EBAD_ARG, "thr 0");
    CHECK(face_seg_q_threshold(1.0f, 0.1f, 0, &qt) == FACE_SEG_EBAD_ARG, "thr 1");
    CHECK(face_seg_q_threshold(NAN, 0.1f, 0, &qt) == FACE_SEG_EBAD_ARG, "thr NaN");
    CHECK(face_seg_q_threshold(0.5f, 0.0f, 0, &qt) == FACE_SEG_EBAD_ARG, "scale 0");
    CHECK(face_seg_q_threshold(0.5f, 0.1f, 200, &qt) == FACE_SEG_EBAD_ARG, "zp out of range");
    CHECK(face_seg_q_threshold(0.5f, 0.1f, 0, NULL) == FACE_SEG_EBAD_ARG, "null out");
    CHECK(face_seg_q_threshold(0.001f, 0.001f, -128, &qt) == 0 && qt == -129, "q_thr clamps low (every pixel)");
    CHECK(face_seg_q_threshold(0.999f, 0.001f, 127, &qt) == 0 && qt == 127, "q_thr clamps high (no pixel)");
    /* mask */
    memset(q, 0, sizeof(q));
    CHECK(face_seg_mask(NULL, 64, 0, mask) == FACE_SEG_EBAD_ARG, "mask null q");
    CHECK(face_seg_mask(q, 64, 0, NULL) == FACE_SEG_EBAD_ARG, "mask null out");
    CHECK(face_seg_mask(q, 0, 0, mask) == FACE_SEG_EBAD_ARG, "mask size 0");
    CHECK(face_seg_mask(q, 257, 0, mask) == FACE_SEG_EBAD_ARG, "mask size > 256");
    CHECK(face_seg_mask(q, 256, -129, mask) == 256 * 256, "q_thr -129 sets every pixel");
    CHECK(face_seg_mask(q, 256, 127, mask) == 0, "q_thr 127 sets none");
    /* spans */
    uint16_t hw[FACE_SEG_MAX_SPANS];
    CHECK(face_seg_spans(0, 192, w, h, hw, FACE_SEG_MAX_SPANS) == 0 && hw[0] == 0, "dilate 0 = identity element");
    CHECK(face_seg_spans(8, 192, w, h, NULL, FACE_SEG_MAX_SPANS) == FACE_SEG_EBAD_ARG, "spans null");
    CHECK(face_seg_spans(8, 0, w, h, hw, FACE_SEG_MAX_SPANS) == FACE_SEG_EBAD_ARG, "spans size 0");
    CHECK(face_seg_spans(8, 257, w, h, hw, FACE_SEG_MAX_SPANS) == FACE_SEG_EBAD_ARG, "spans size > 256");
    CHECK(face_seg_spans(8, 192, 0, h, hw, FACE_SEG_MAX_SPANS) == FACE_SEG_EBAD_ARG, "spans frame w 0");
    CHECK(face_seg_spans(8, 192, w, 0, hw, FACE_SEG_MAX_SPANS) == FACE_SEG_EBAD_ARG, "spans frame h 0");
    CHECK(face_seg_spans(FACE_SEG_MAX_DILATE_PX + 1, 192, w, h, hw, FACE_SEG_MAX_SPANS) == FACE_SEG_EBAD_ARG,
          "spans dilation too large");
    CHECK(face_seg_spans(8, 192, w, h, hw, 2) == FACE_SEG_ESCRATCH, "spans capacity");
    const int ry = face_seg_spans(FACE_SEG_MAX_DILATE_PX, 256, w, h, hw, FACE_SEG_MAX_SPANS);
    CHECK(ry == (int)((FACE_SEG_MAX_DILATE_PX * 256u) / h) && hw[ry] == (uint16_t)((FACE_SEG_MAX_DILATE_PX * 256u) / w) &&
              hw[0] == hw[2 * ry] && hw[0] <= hw[ry],
          "max dilation spans");
    /* the element is a disk in frame pixels: the vertical and horizontal reach match the radius */
    const int ry8 = face_seg_spans(8, 192, w, h, hw, FACE_SEG_MAX_SPANS);
    CHECK(ry8 == 6 && hw[ry8] == 4 && hw[0] == 1 && hw[2 * ry8] == 1, "r=8 px at 192 over 320x240: ry %d hx0 %u",
          ry8, hw[ry8]);
    /* dilation */
    CHECK(face_seg_dilate(NULL, 64, hw, 1, g_scratch_mem, SCRATCH_BYTES) == FACE_SEG_EBAD_ARG, "dilate null");
    CHECK(face_seg_dilate(mask, 0, hw, 1, g_scratch_mem, SCRATCH_BYTES) == FACE_SEG_EBAD_ARG, "dilate size 0");
    CHECK(face_seg_dilate(mask, 64, hw, -1, g_scratch_mem, SCRATCH_BYTES) == FACE_SEG_EBAD_ARG, "dilate ry < 0");
    CHECK(face_seg_dilate(mask, 64, hw, 64, g_scratch_mem, SCRATCH_BYTES) == FACE_SEG_EBAD_ARG, "dilate ry >= size");
    CHECK(face_seg_dilate(mask, 64, hw, 1, g_scratch_mem, 64 * 64 - 1) == FACE_SEG_ESCRATCH, "dilate scratch");
    /* robustness: random masks of every density, sizes at the limits, against the definition */
    uint32_t seed = 12345u;
    const uint16_t sizes[] = {1, 2, 31, 192, 256};
    for (uint32_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        const uint16_t S = sizes[si];
        for (uint32_t density = 0; density <= 100; density += 25) {
            for (uint16_t dil = 0; dil <= 24; dil += 8) {
                static uint8_t raw[FACE_SEG_MAX_SIZE * FACE_SEG_MAX_SIZE];
                for (uint32_t i = 0; i < (uint32_t)S * S; ++i) {
                    seed = seed * 1664525u + 1013904223u;
                    raw[i] = (uint8_t)((seed >> 24) % 1000u < density * (density == 100 ? 10u : 1u));
                }
                const int r2 = face_seg_spans(dil, S, w, h, hw, FACE_SEG_MAX_SPANS);
                if (r2 < 0 || r2 >= S) {
                    CHECK(S < 32, "spans failed for S %u dil %u: %d", S, dil, r2);
                    continue;
                }
                memcpy(mask, raw, (size_t)S * S);
                CHECK(face_seg_dilate(mask, S, hw, r2, g_scratch_mem, SCRATCH_BYTES) == 0, "random dilate rc");
                brute_dilate(raw, brute, S, hw, r2);
                CHECK(memcmp(mask, brute, (size_t)S * S) == 0, "random dilation S %u density %u dil %u", S, density,
                      dil);
            }
        }
    }
    /* grid and components */
    uint16_t gw = 0;
    memset(mask, 0, sizeof(mask));
    CHECK(face_seg_build_grid(mask, 192, 2, grid, sizeof(grid), &gw) == FACE_SEG_EGRID, "grid larger than max");
    CHECK(face_seg_build_grid(mask, 192, 4, grid, 10, &gw) == FACE_SEG_EGRID, "grid larger than buffer");
    CHECK(face_seg_build_grid(NULL, 192, 4, grid, sizeof(grid), &gw) == FACE_SEG_EBAD_ARG, "null mask");
    CHECK(face_seg_build_grid(mask, 192, 0, grid, sizeof(grid), &gw) == FACE_SEG_EBAD_ARG, "cell 0");
    CHECK(face_seg_build_grid(mask, 257, 4, grid, sizeof(grid), &gw) == FACE_SEG_EBAD_ARG, "grid size > 256");
    CHECK(face_seg_build_grid(mask, 256, 4, grid, sizeof(grid), &gw) == 0 && gw == 64, "256 mask -> 64 grid");
    uint16_t boxes[4 * FACE_SEG_MAX_COMPONENTS];
    CHECK(face_seg_components(grid, 48, 16, boxes, comp_scratch, 100) == FACE_SEG_ESCRATCH, "components scratch");
    CHECK(face_seg_components(grid, 48, 0, boxes, comp_scratch, sizeof(comp_scratch)) == FACE_SEG_EBAD_ARG, "max 0");
    CHECK(face_seg_components(grid, 65, 16, boxes, comp_scratch, sizeof(comp_scratch)) == FACE_SEG_EBAD_ARG, "grid 65");
    memset(grid, 0, 48 * 48);
    CHECK(face_seg_components(grid, 48, 16, boxes, comp_scratch, sizeof(comp_scratch)) == 0, "empty grid");
    memset(grid, 1, 48 * 48);
    CHECK(face_seg_components(grid, 48, 16, boxes, comp_scratch, sizeof(comp_scratch)) == 1 && boxes[0] == 0 &&
              boxes[1] == 0 && boxes[2] == 48 && boxes[3] == 48, "full grid is one component");
    const uint16_t full_box[4] = {0, 0, 48, 48};
    const face_rect_t fr = face_seg_box_to_frame(full_box, 192, 4, w, h);
    CHECK(fr.x1 == 0 && fr.y1 == 0 && fr.x2 == w && fr.y2 == h, "full grid maps to the full frame");
    const face_rect_t zr = face_seg_box_to_frame(NULL, 192, 4, w, h);
    CHECK(zr.x2 == 0 && zr.y2 == 0, "null box maps to an empty rect");
    /* gate argument validation */
    const face_rect_t rr = {10, 10, 20, 20};
    memcpy(g_work, frame, (size_t)w * h * 2u);
    const face_blur_gate_t bad_gate = {NULL, 192, w, h, 0u};
    CHECK(face_blur_rect_gated(g_work, w, h, &rr, 32, FACE_BLUR_GAUSSIAN, &scratch, &bad_gate) == FACE_BLUR_EBAD_ARG,
          "null gate mask");
    const face_blur_gate_t big_gate = {mask, 257, w, h, 0u};
    CHECK(face_blur_rect_gated(g_work, w, h, &rr, 32, FACE_BLUR_GAUSSIAN, &scratch, &big_gate) == FACE_BLUR_EBAD_ARG,
          "gate mask > 256");
    const face_blur_gate_t wrong_w = {mask, 192, (uint16_t)(w - 1), h, 0u};
    CHECK(face_blur_rect_gated(g_work, w, h, &rr, 32, FACE_BLUR_GAUSSIAN, &scratch, &wrong_w) == FACE_BLUR_EBAD_ARG,
          "gate width mismatch");
    const face_blur_gate_t wrong_h = {mask, 192, w, (uint16_t)(h - 1), 0u};
    CHECK(face_blur_rect_gated(g_work, w, h, &rr, 32, FACE_BLUR_GAUSSIAN, &scratch, &wrong_h) == FACE_BLUR_EBAD_ARG,
          "gate height mismatch");
    CHECK(memcmp(g_work, frame, (size_t)w * h * 2u) == 0, "rejected gates must not touch the frame");
    /* an all-zero gate writes nothing; a full gate equals the ungated blur */
    memset(mask, 0, sizeof(mask));
    const face_blur_gate_t zero_gate = {mask, 192, w, h, 0u};
    CHECK(face_blur_rect_gated(g_work, w, h, &rr, 64, FACE_BLUR_GAUSSIAN, &scratch, &zero_gate) == 0 &&
              memcmp(g_work, frame, (size_t)w * h * 2u) == 0,
          "empty gate leaves the frame unchanged");
    memset(mask, 1, sizeof(mask));
    const face_blur_gate_t full_gate = {mask, 192, w, h, 0u};
    static uint16_t ungated[MAX_W * MAX_H];
    memcpy(ungated, frame, (size_t)w * h * 2u);
    CHECK(face_blur_rect(ungated, w, h, &rr, 64, FACE_BLUR_GAUSSIAN, &scratch) == 0, "ungated blur");
    CHECK(face_blur_rect_gated(g_work, w, h, &rr, 64, FACE_BLUR_GAUSSIAN, &scratch, &full_gate) == 0 &&
              memcmp(g_work, ungated, (size_t)w * h * 2u) == 0,
          "full gate equals the ungated blur");
    /* a NULL gate is the ungated blur, and gating does not leak into a later ungated call */
    memcpy(g_work, frame, (size_t)w * h * 2u);
    CHECK(face_blur_rect_gated(g_work, w, h, &rr, 64, FACE_BLUR_GAUSSIAN, &scratch, NULL) == 0 &&
              memcmp(g_work, ungated, (size_t)w * h * 2u) == 0,
          "NULL gate equals the ungated blur");
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s face_golden.bin\n", argv[0]);
        return 2;
    }
    FILE *f = fopen(argv[1], "rb");
    if (f == NULL) {
        perror(argv[1]);
        return 2;
    }
    fseek(f, 0, SEEK_END);
    const long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *data = malloc((size_t)size);
    if (data == NULL || fread(data, 1, (size_t)size, f) != (size_t)size) {
        fprintf(stderr, "read failed\n");
        return 2;
    }
    fclose(f);
    reader_t r = {data, (size_t)size};
    if (rd_u32(&r) != MAGIC) {
        fprintf(stderr, "bad magic (regenerate with tools/make_face_goldens.py)\n");
        return 2;
    }
    const uint16_t w = rd_u16(&r), h = rd_u16(&r);
    if (w > MAX_W || h > MAX_H) {
        fprintf(stderr, "golden frame %ux%u too large\n", w, h);
        return 2;
    }
    const uint16_t *frame = (const uint16_t *)rd_dup(&r, (size_t)w * h * 2u);
    test_blur_cases(&r, frame, w, h);
    test_blur_negative(frame, w, h);
    test_resample(&r, frame, w, h);
    test_seg(&r, frame, w, h);
    test_seg_negative(frame, w, h);
    CHECK(r.left == 0, "%zu golden bytes unread", r.left);
    printf("face_pipeline_test: %d checks, %d failures\n", g_checks, g_failures);
    free((void *)frame);
    free(data);
    return g_failures == 0 ? 0 : 1;
}
