/* Host tests for the soft blur-weight path: weight LUT, bilinear weight sampling (against the
 * training reference formula in facedet/softseg.py) and the per-pixel blend. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "face_blur.h"
#include "face_seg.h"

static int g_failures, g_checks;
#define CHECK(cond)                                                                \
    do {                                                                           \
        ++g_checks;                                                                \
        if (!(cond)) {                                                             \
            fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond);      \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

enum { W = 320, H = 240, G = 64 };

static void test_lut(void) {
    uint8_t lut[256];
    CHECK(face_seg_weight_lut(0.1f, 0, 0.2f, 0.5f, lut) == 0);
    for (int i = 1; i < 256; ++i) {
        CHECK(lut[i] >= lut[i - 1]);
    }
    for (int i = 0; i < 256; ++i) {
        const double p = 1.0 / (1.0 + exp(-(i - 128) * 0.1));
        if (p >= 0.5) {
            CHECK(lut[i] == 255u);
        } else if (p <= 0.2) {
            CHECK(lut[i] == 0u);
        } else {
            CHECK(fabs(lut[i] - (p - 0.2) / 0.3 * 255.0) <= 1.0);
        }
    }
    CHECK(face_seg_weight_lut(0.1f, 0, 0.5f, 0.5f, lut) != 0);
    CHECK(face_seg_weight_lut(0.1f, 0, -0.1f, 0.5f, lut) != 0);
    CHECK(face_seg_weight_lut(0.1f, 0, 0.2f, 1.5f, lut) != 0);
    CHECK(face_seg_weight_lut(0.0f, 0, 0.2f, 0.5f, lut) != 0);
    CHECK(face_seg_weight_lut(0.1f, 200, 0.2f, 0.5f, lut) != 0);
    CHECK(face_seg_weight_lut(0.1f, 0, 0.2f, 0.5f, NULL) != 0);
    CHECK(face_seg_weight_lut(NAN, 0, 0.2f, 0.5f, lut) != 0);
}

static void test_weights_map(void) {
    uint8_t lut[256], w[G * G];
    int8_t q[G * G];
    face_seg_weight_lut(0.1f, 0, 0.2f, 0.5f, lut);
    memset(q, -128, sizeof(q));
    CHECK(face_seg_weights(q, G, lut, w) == 0);
    q[5] = 127;
    q[6] = -30; /* sigmoid(-3) is below lo */
    CHECK(face_seg_weights(q, G, lut, w) == 1);
    CHECK(w[5] == 255u && w[6] == 0u);
    CHECK(face_seg_weights(NULL, G, lut, w) < 0);
    CHECK(face_seg_weights(q, 0, lut, w) < 0);
    CHECK(face_seg_weights(q, 257, lut, w) < 0);
}

/* facedet/softseg.py upsample_weights, in double. */
static double ref_weight(const uint8_t *m, int fx, int fy) {
    double ys = (fy + 0.5) * G / H - 0.5, xs = (fx + 0.5) * G / W - 0.5;
    ys = ys < 0 ? 0 : ys > G - 1 ? G - 1 : ys;
    xs = xs < 0 ? 0 : xs > G - 1 ? G - 1 : xs;
    const int y0 = (int)floor(ys), x0 = (int)floor(xs);
    const int y1 = y0 + 1 < G ? y0 + 1 : G - 1, x1 = x0 + 1 < G ? x0 + 1 : G - 1;
    const double ay = ys - y0, ax = xs - x0;
    const double top = m[y0 * G + x0] * (1 - ax) + m[y0 * G + x1] * ax;
    const double bot = m[y1 * G + x0] * (1 - ax) + m[y1 * G + x1] * ax;
    return top * (1 - ay) + bot * ay;
}

static void test_sampling_matches_reference(void) {
    static uint8_t m[G * G];
    for (int i = 0; i < G * G; ++i) {
        m[i] = (uint8_t)((i * 37u + (i / G) * 11u) & 255u);
    }
    const face_blur_gate_t gate = {m, G, W, H, 1u};
    int worst = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const int got = face_blur_gate_sample(&gate, (uint16_t)x, (uint16_t)y);
            const int w255 = got - (got >> 8);
            const int err = (int)fabs(w255 - ref_weight(m, x, y));
            worst = err > worst ? err : worst;
        }
    }
    CHECK(worst <= 2);
    memset(m, 255, sizeof(m));
    CHECK(face_blur_gate_sample(&gate, 0, 0) == 256);
    CHECK(face_blur_gate_sample(&gate, W - 1, H - 1) == 256);
    memset(m, 0, sizeof(m));
    CHECK(face_blur_gate_sample(&gate, 100, 100) == 0);
    CHECK(face_blur_gate_sample(&gate, W, 0) == -1);
    CHECK(face_blur_gate_sample(&gate, 0, H) == -1);
    CHECK(face_blur_gate_sample(NULL, 0, 0) == -1);
    const face_blur_gate_t bad = {m, 0, W, H, 1u};
    CHECK(face_blur_gate_sample(&bad, 0, 0) == -1);
}

static uint16_t rgb(int r, int g, int b) {
    return (uint16_t)(((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3));
}

static void make_frame(uint16_t *f) {
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            f[y * W + x] = ((x / 4 + y / 4) & 1) ? rgb(255, 255, 255) : rgb(0, 0, 0);
        }
    }
}

static void test_blend(void) {
    static uint16_t orig[W * H], hard[W * H], soft[W * H], half[W * H];
    static uint8_t scratch[160 * 1024];
    static uint8_t m[G * G];
    const face_blur_scratch_t sc = {scratch, sizeof(scratch)};
    const face_rect_t r = {100, 60, 220, 180};
    const uint16_t sigma = 8u * 16u;
    make_frame(orig);

    memcpy(hard, orig, sizeof(orig));
    CHECK(face_blur_rect(hard, W, H, &r, sigma, FACE_BLUR_GAUSSIAN, &sc) == 0);
    memset(m, 255, sizeof(m));
    const face_blur_gate_t full = {m, G, W, H, 1u};
    memcpy(soft, orig, sizeof(orig));
    CHECK(face_blur_rect_gated(soft, W, H, &r, sigma, FACE_BLUR_GAUSSIAN, &sc, &full) == 0);
    CHECK(memcmp(hard, soft, sizeof(hard)) == 0);

    memset(m, 0, sizeof(m));
    memcpy(soft, orig, sizeof(orig));
    CHECK(face_blur_rect_gated(soft, W, H, &r, sigma, FACE_BLUR_GAUSSIAN, &sc, &full) == 0);
    CHECK(memcmp(orig, soft, sizeof(orig)) == 0);

    memset(m, 128, sizeof(m));
    memcpy(half, orig, sizeof(orig));
    CHECK(face_blur_rect_gated(half, W, H, &r, sigma, FACE_BLUR_GAUSSIAN, &sc, &full) == 0);
    int between = 0, outside_changed = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const int i = y * W + x;
            const int in = x >= r.x1 && x < r.x2 && y >= r.y1 && y < r.y2;
            if (!in) {
                outside_changed += half[i] != orig[i];
                continue;
            }
            const int g_o = (orig[i] >> 5) & 63, g_b = (hard[i] >> 5) & 63, g_h = (half[i] >> 5) & 63;
            const int lo = g_o < g_b ? g_o : g_b, hi = g_o > g_b ? g_o : g_b;
            between += g_h >= lo - 1 && g_h <= hi + 1 && abs(2 * g_h - g_o - g_b) <= 3;
        }
    }
    CHECK(outside_changed == 0);
    CHECK(between == (r.x2 - r.x1) * (r.y2 - r.y1));

    /* The pyramid and pixelate paths blend the same way. */
    memset(m, 255, sizeof(m));
    for (int mode = FACE_BLUR_GAUSSIAN_REFERENCE; mode <= FACE_BLUR_PIXELATE; ++mode) {
        memcpy(hard, orig, sizeof(orig));
        memcpy(soft, orig, sizeof(orig));
        CHECK(face_blur_rect(hard, W, H, &r, 24u * 16u, (face_blur_mode_t)mode, &sc) == 0);
        CHECK(face_blur_rect_gated(soft, W, H, &r, 24u * 16u, (face_blur_mode_t)mode, &sc, &full) == 0);
        CHECK(memcmp(hard, soft, sizeof(hard)) == 0);
    }
    memset(m, 0, sizeof(m));
    memcpy(soft, orig, sizeof(orig));
    CHECK(face_blur_rect_gated(soft, W, H, &r, 24u * 16u, FACE_BLUR_PIXELATE, &sc, &full) == 0);
    CHECK(memcmp(orig, soft, sizeof(orig)) == 0);
}

int main(void) {
    test_lut();
    test_weights_map();
    test_sampling_matches_reference();
    test_blend();
    printf("soft_blend_test: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures != 0;
}
