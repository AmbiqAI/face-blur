#include "face_blur.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

#define Q15_ONE 32768
#define Q15_HALF 16384
#define CHANNELS 3u
/* Below this sigma the direct filter is used by FACE_BLUR_GAUSSIAN. */
#define PYRAMID_SIGMA_Q4 (4u * 16u)

static inline void unpack(uint16_t p, uint8_t *c) {
    c[0] = (uint8_t)(p >> 11);
    c[1] = (uint8_t)((p >> 5) & 0x3Fu);
    c[2] = (uint8_t)(p & 0x1Fu);
}

static inline uint16_t pack(const uint8_t *c) {
    return (uint16_t)(((uint32_t)c[0] << 11) | ((uint32_t)c[1] << 5) | c[2]);
}

static inline int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

int face_blur_kernel(uint16_t sigma_q4, int max_radius, int32_t *taps) {
    if (taps == NULL || sigma_q4 == 0u || max_radius < 0 || max_radius > FACE_BLUR_MAX_RADIUS) {
        return -1;
    }
    const double sigma = sigma_q4 / 16.0;
    int radius = (int)ceil(3.0 * sigma);
    if (radius > max_radius) {
        radius = max_radius;
    }
    double w[2 * FACE_BLUR_MAX_RADIUS + 1];
    double sum = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        w[i + radius] = exp(-(double)(i * i) / (2.0 * sigma * sigma));
        sum += w[i + radius];
    }
    int32_t total = 0;
    for (int i = 0; i <= 2 * radius; ++i) {
        taps[i] = (int32_t)floor(w[i] / sum * Q15_ONE + 0.5);
        total += taps[i];
    }
    taps[radius] += Q15_ONE - total;
    return radius;
}

/*
 * Separable Gaussian over a w x h, 3-channel uint8 image described by
 * accessor callbacks, with replicate padding. Rows are filtered horizontally
 * into a ring of 2r+1 rows (ring bytes >= (2r+1) * w * 3), then vertically
 * into the destination row. The source row y is read before destination row
 * y is written, and rows below y are read only before they are written, so
 * source and destination may alias (in-place).
 */
typedef void (*load_row_fn)(const void *ctx, int y, uint8_t *dst);
typedef void (*store_row_fn)(void *ctx, int y, const uint8_t *src);

static int gauss_separable(const void *src_ctx, void *dst_ctx, load_row_fn load, store_row_fn store,
                           int w, int h, const int32_t *taps, int radius, uint8_t *ring, uint32_t ring_bytes,
                           uint8_t *row_tmp) {
    const int k = 2 * radius + 1;
    const uint32_t row_bytes = (uint32_t)w * CHANNELS;
    if ((uint32_t)k * row_bytes > ring_bytes) {
        return FACE_BLUR_ESCRATCH;
    }
    int next = 0; /* next source row to filter horizontally */
    for (int y = 0; y < h; ++y) {
        const int need = y + radius < h - 1 ? y + radius : h - 1;
        for (; next <= need; ++next) {
            load(src_ctx, next, row_tmp);
            uint8_t *out = ring + (uint32_t)(next % k) * row_bytes;
            for (int x = 0; x < w; ++x) {
                int32_t acc[CHANNELS] = {Q15_HALF, Q15_HALF, Q15_HALF};
                for (int i = -radius; i <= radius; ++i) {
                    const int sx = clampi(x + i, 0, w - 1);
                    const int32_t t = taps[i + radius];
                    acc[0] += t * row_tmp[sx * 3 + 0];
                    acc[1] += t * row_tmp[sx * 3 + 1];
                    acc[2] += t * row_tmp[sx * 3 + 2];
                }
                out[x * 3 + 0] = (uint8_t)(acc[0] >> 15);
                out[x * 3 + 1] = (uint8_t)(acc[1] >> 15);
                out[x * 3 + 2] = (uint8_t)(acc[2] >> 15);
            }
        }
        for (int x = 0; x < w; ++x) {
            int32_t acc[CHANNELS] = {Q15_HALF, Q15_HALF, Q15_HALF};
            for (int i = -radius; i <= radius; ++i) {
                const int sy = clampi(y + i, 0, h - 1);
                const uint8_t *r = ring + (uint32_t)(sy % k) * row_bytes + (uint32_t)x * 3u;
                const int32_t t = taps[i + radius];
                acc[0] += t * r[0];
                acc[1] += t * r[1];
                acc[2] += t * r[2];
            }
            row_tmp[x * 3 + 0] = (uint8_t)(acc[0] >> 15);
            row_tmp[x * 3 + 1] = (uint8_t)(acc[1] >> 15);
            row_tmp[x * 3 + 2] = (uint8_t)(acc[2] >> 15);
        }
        store(dst_ctx, y, row_tmp);
    }
    return 0;
}

/* Active write mask of the blur in progress (NULL = write every pixel). Set
 * only for the duration of face_blur_rect_gated(); the module is not reentrant. */
static const face_blur_gate_t *s_gate = NULL;
static uint8_t s_gate_col[FACE_BLUR_GATE_MAX_SIDE];
static uint8_t s_gate_row[FACE_BLUR_GATE_MAX_SIDE];
/* Soft gates: second bilinear tap and its Q8 fraction per frame column / row. */
static uint8_t s_gate_col1[FACE_BLUR_GATE_MAX_SIDE];
static uint8_t s_gate_row1[FACE_BLUR_GATE_MAX_SIDE];
static uint8_t s_gate_colf[FACE_BLUR_GATE_MAX_SIDE];
static uint8_t s_gate_rowf[FACE_BLUR_GATE_MAX_SIDE];

/* Pixel-centre aligned, edge-clamped bilinear taps: src = (i + 0.5) * size / frame - 0.5 in Q8. */
static void bilinear_taps(uint32_t frame, uint32_t size, uint8_t *i0, uint8_t *i1, uint8_t *frac) {
    for (uint32_t i = 0u; i < frame; ++i) {
        int32_t t = (int32_t)(((2u * i + 1u) * size * 128u) / frame) - 128;
        if (t < 0) {
            t = 0;
        }
        uint32_t a = (uint32_t)t >> 8;
        uint32_t f = (uint32_t)t & 255u;
        if (a >= size - 1u) {
            a = size - 1u;
            f = 0u;
        }
        i0[i] = (uint8_t)a;
        i1[i] = (uint8_t)(a + 1u < size ? a + 1u : a);
        frac[i] = (uint8_t)f;
    }
}

static void gate_prepare(const face_blur_gate_t *g) {
    if (g->soft) {
        bilinear_taps(g->frame_w, g->size, s_gate_col, s_gate_col1, s_gate_colf);
        bilinear_taps(g->frame_h, g->size, s_gate_row, s_gate_row1, s_gate_rowf);
        return;
    }
    for (uint32_t i = 0u; i < g->frame_w; ++i) {
        s_gate_col[i] = (uint8_t)((i * g->size) / g->frame_w);
    }
    for (uint32_t i = 0u; i < g->frame_h; ++i) {
        s_gate_row[i] = (uint8_t)((i * g->size) / g->frame_h);
    }
}

/* Write weight of frame pixel (fx, fy): 0 (keep) .. 256 (blurred value exactly). */
static inline uint32_t gate_weight(uint32_t fx, uint32_t fy) {
    if (s_gate == NULL) {
        return 256u;
    }
    const uint8_t *m = s_gate->mask;
    const uint32_t n = s_gate->size;
    if (!s_gate->soft) {
        return m[(uint32_t)s_gate_row[fy] * n + s_gate_col[fx]] != 0u ? 256u : 0u;
    }
    const uint32_t r0 = (uint32_t)s_gate_row[fy] * n, r1 = (uint32_t)s_gate_row1[fy] * n;
    const uint32_t c0 = s_gate_col[fx], c1 = s_gate_col1[fx];
    const uint32_t ax = s_gate_colf[fx], ay = s_gate_rowf[fy];
    const uint32_t top = m[r0 + c0] * (256u - ax) + m[r0 + c1] * ax;
    const uint32_t bot = m[r1 + c0] * (256u - ax) + m[r1 + c1] * ax;
    const uint32_t w = (top * (256u - ay) + bot * ay + 32768u) >> 16;
    return w + (w >> 7);
}

/* Stores the blurred triplet c into *dst with weight w (0..256). */
static inline void gate_store(uint16_t *dst, const uint8_t *c, uint32_t w) {
    if (w == 0u) {
        return;
    }
    if (w >= 256u) {
        *dst = pack(c);
        return;
    }
    uint8_t o[CHANNELS];
    uint8_t m[CHANNELS];
    unpack(*dst, o);
    for (uint32_t ch = 0u; ch < CHANNELS; ++ch) {
        m[ch] = (uint8_t)((c[ch] * w + o[ch] * (256u - w) + 128u) >> 8);
    }
    *dst = pack(m);
}

/* Frame rectangle accessors (RGB565 <-> channel triplets). */
typedef struct {
    uint16_t *frame;
    uint16_t width;
    face_rect_t rect;
} rect_ctx_t;

static void load_rect_row(const void *vctx, int y, uint8_t *dst) {
    const rect_ctx_t *ctx = (const rect_ctx_t *)vctx;
    const uint16_t *p = ctx->frame + (uint32_t)(ctx->rect.y1 + y) * ctx->width + ctx->rect.x1;
    const int w = ctx->rect.x2 - ctx->rect.x1;
    for (int x = 0; x < w; ++x) {
        unpack(p[x], dst + x * 3);
    }
}

static void store_rect_row(void *vctx, int y, const uint8_t *src) {
    rect_ctx_t *ctx = (rect_ctx_t *)vctx;
    uint16_t *p = ctx->frame + (uint32_t)(ctx->rect.y1 + y) * ctx->width + ctx->rect.x1;
    const int w = ctx->rect.x2 - ctx->rect.x1;
    const uint32_t fy = (uint32_t)ctx->rect.y1 + (uint32_t)y;
    for (int x = 0; x < w; ++x) {
        gate_store(&p[x], src + x * 3, gate_weight((uint32_t)ctx->rect.x1 + (uint32_t)x, fy));
    }
}

/* Planar-interleaved uint8 image accessors (low-resolution level). */
typedef struct {
    uint8_t *data;
    int width;
} u8_ctx_t;

static void load_u8_row(const void *vctx, int y, uint8_t *dst) {
    const u8_ctx_t *ctx = (const u8_ctx_t *)vctx;
    memcpy(dst, ctx->data + (uint32_t)y * (uint32_t)ctx->width * CHANNELS, (uint32_t)ctx->width * CHANNELS);
}

static void store_u8_row(void *vctx, int y, const uint8_t *src) {
    u8_ctx_t *ctx = (u8_ctx_t *)vctx;
    memcpy(ctx->data + (uint32_t)y * (uint32_t)ctx->width * CHANNELS, src, (uint32_t)ctx->width * CHANNELS);
}

static int rect_valid(const face_rect_t *r, uint16_t width, uint16_t height) {
    return r != NULL && r->x1 < r->x2 && r->y1 < r->y2 && r->x2 <= width && r->y2 <= height;
}

static int blur_direct(uint16_t *frame, uint16_t width, const face_rect_t *rect, uint16_t sigma_q4,
                       const face_blur_scratch_t *scratch) {
    int32_t taps[2 * FACE_BLUR_MAX_RADIUS + 1];
    const int radius = face_blur_kernel(sigma_q4, FACE_BLUR_MAX_RADIUS, taps);
    if (radius < 0) {
        return FACE_BLUR_EBAD_ARG;
    }
    const int w = rect->x2 - rect->x1;
    const int h = rect->y2 - rect->y1;
    const uint32_t row_bytes = (uint32_t)w * CHANNELS;
    if (scratch->bytes < row_bytes * (uint32_t)(2 * radius + 2)) {
        return FACE_BLUR_ESCRATCH;
    }
    rect_ctx_t ctx = {frame, width, *rect};
    return gauss_separable(&ctx, &ctx, load_rect_row, store_rect_row, w, h, taps, radius,
                           scratch->data + row_bytes, scratch->bytes - row_bytes, scratch->data);
}

/* Residual low-resolution sigma (Q4) after a D-box downsample and bilinear upsample. */
static uint16_t residual_sigma_q4(uint16_t sigma_q4, uint32_t d) {
    const double sigma = sigma_q4 / 16.0;
    const double dd = (double)d;
    double v = (sigma * sigma - (dd * dd - 1.0) / 12.0 - dd * dd / 6.0) / (dd * dd);
    if (v < 0.25) {
        v = 0.25;
    }
    const double s = sqrt(v);
    int32_t q = (int32_t)floor(s * 16.0 + 0.5);
    return (uint16_t)(q < 4 ? 4 : (q > 65535 ? 65535 : q));
}

static int blur_pyramid(uint16_t *frame, uint16_t width, const face_rect_t *rect, uint16_t sigma_q4,
                        const face_blur_scratch_t *scratch) {
    const int w = rect->x2 - rect->x1;
    const int h = rect->y2 - rect->y1;
    uint32_t d = (uint32_t)(sigma_q4 / 16u) / 2u;
    if (d < 2u) {
        d = 2u;
    }
    int32_t taps[2 * FACE_BLUR_MAX_RADIUS + 1];
    int radius = 0;
    int lw = 0, lh = 0;
    uint32_t level_bytes = 0u, ring_bytes = 0u, row_bytes = 0u;
    for (;; ++d) {
        if (d > FACE_BLUR_MAX_DOWNSAMPLE) {
            return FACE_BLUR_ESCRATCH;
        }
        lw = (w + (int)d - 1) / (int)d;
        lh = (h + (int)d - 1) / (int)d;
        radius = face_blur_kernel(residual_sigma_q4(sigma_q4, d), FACE_BLUR_MAX_RADIUS, taps);
        if (radius < 0) {
            return FACE_BLUR_EBAD_ARG;
        }
        level_bytes = (uint32_t)lw * (uint32_t)lh * CHANNELS;
        row_bytes = (uint32_t)lw * CHANNELS;
        ring_bytes = row_bytes * (uint32_t)(2 * radius + 1);
        if (level_bytes + ring_bytes + row_bytes <= scratch->bytes) {
            break;
        }
    }
    uint8_t *level = scratch->data;
    uint8_t *row_tmp = level + level_bytes;
    uint8_t *ring = row_tmp + row_bytes;
    /* Box downsample with rounding; edge blocks average what exists. */
    for (int ly = 0; ly < lh; ++ly) {
        const int y0 = ly * (int)d;
        const int y1 = y0 + (int)d < h ? y0 + (int)d : h;
        for (int lx = 0; lx < lw; ++lx) {
            const int x0 = lx * (int)d;
            const int x1 = x0 + (int)d < w ? x0 + (int)d : w;
            uint32_t sum[CHANNELS] = {0u, 0u, 0u};
            for (int y = y0; y < y1; ++y) {
                const uint16_t *p = frame + (uint32_t)(rect->y1 + y) * width + rect->x1;
                for (int x = x0; x < x1; ++x) {
                    uint8_t c[CHANNELS];
                    unpack(p[x], c);
                    sum[0] += c[0];
                    sum[1] += c[1];
                    sum[2] += c[2];
                }
            }
            const uint32_t n = (uint32_t)(y1 - y0) * (uint32_t)(x1 - x0);
            uint8_t *o = level + ((uint32_t)ly * (uint32_t)lw + (uint32_t)lx) * CHANNELS;
            o[0] = (uint8_t)((sum[0] + n / 2u) / n);
            o[1] = (uint8_t)((sum[1] + n / 2u) / n);
            o[2] = (uint8_t)((sum[2] + n / 2u) / n);
        }
    }
    u8_ctx_t lctx = {level, lw};
    const int rc = gauss_separable(&lctx, &lctx, load_u8_row, store_u8_row, lw, lh, taps, radius, ring,
                                   ring_bytes, row_tmp);
    if (rc != 0) {
        return rc;
    }
    /* Bilinear upsample: output pixel centre (x + 0.5) maps to level coordinate
     * (x + 0.5) / d - 0.5, in Q8; clamped so edge pixels replicate. */
    for (int y = 0; y < h; ++y) {
        const int32_t vq = (int32_t)(((2 * y + 1) * 128) / (int)d) - 128;
        int y0 = vq >> 8;
        int fy = vq & 255;
        if (vq < 0) {
            y0 = 0;
            fy = 0;
        }
        int y1 = y0 + 1;
        if (y1 > lh - 1) {
            y1 = lh - 1;
        }
        if (y0 > lh - 1) {
            y0 = lh - 1;
        }
        uint16_t *out = frame + (uint32_t)(rect->y1 + y) * width + rect->x1;
        const uint8_t *r0 = level + (uint32_t)y0 * row_bytes;
        const uint8_t *r1 = level + (uint32_t)y1 * row_bytes;
        for (int x = 0; x < w; ++x) {
            const int32_t uq = (int32_t)(((2 * x + 1) * 128) / (int)d) - 128;
            int x0 = uq >> 8;
            int fx = uq & 255;
            if (uq < 0) {
                x0 = 0;
                fx = 0;
            }
            int x1 = x0 + 1;
            if (x1 > lw - 1) {
                x1 = lw - 1;
            }
            if (x0 > lw - 1) {
                x0 = lw - 1;
            }
            uint8_t c[CHANNELS];
            for (uint32_t ch = 0u; ch < CHANNELS; ++ch) {
                const int32_t top = r0[x0 * 3 + (int)ch] * (256 - fx) + r0[x1 * 3 + (int)ch] * fx;
                const int32_t bot = r1[x0 * 3 + (int)ch] * (256 - fx) + r1[x1 * 3 + (int)ch] * fx;
                c[ch] = (uint8_t)((top * (256 - fy) + bot * fy + 32768) >> 16);
            }
            gate_store(&out[x], c, gate_weight((uint32_t)rect->x1 + (uint32_t)x, (uint32_t)rect->y1 + (uint32_t)y));
        }
    }
    return 0;
}

static int pixelate(uint16_t *frame, uint16_t width, const face_rect_t *rect, uint16_t sigma_q4) {
    /* Block side = 2 sigma (a sigma-wide Gaussian removes about the same detail), at least 2 px. */
    int block = (int)((2u * sigma_q4 + 8u) / 16u);
    if (block < 2) {
        block = 2;
    }
    const int w = rect->x2 - rect->x1;
    const int h = rect->y2 - rect->y1;
    for (int y0 = 0; y0 < h; y0 += block) {
        const int y1 = y0 + block < h ? y0 + block : h;
        for (int x0 = 0; x0 < w; x0 += block) {
            const int x1 = x0 + block < w ? x0 + block : w;
            uint32_t sum[CHANNELS] = {0u, 0u, 0u};
            for (int y = y0; y < y1; ++y) {
                const uint16_t *p = frame + (uint32_t)(rect->y1 + y) * width + rect->x1;
                for (int x = x0; x < x1; ++x) {
                    uint8_t c[CHANNELS];
                    unpack(p[x], c);
                    sum[0] += c[0];
                    sum[1] += c[1];
                    sum[2] += c[2];
                }
            }
            const uint32_t n = (uint32_t)(y1 - y0) * (uint32_t)(x1 - x0);
            const uint8_t c[CHANNELS] = {(uint8_t)((sum[0] + n / 2u) / n), (uint8_t)((sum[1] + n / 2u) / n),
                                         (uint8_t)((sum[2] + n / 2u) / n)};
            for (int y = y0; y < y1; ++y) {
                uint16_t *p = frame + (uint32_t)(rect->y1 + y) * width + rect->x1;
                for (int x = x0; x < x1; ++x) {
                    gate_store(&p[x], c, gate_weight((uint32_t)rect->x1 + (uint32_t)x, (uint32_t)rect->y1 + (uint32_t)y));
                }
            }
        }
    }
    return 0;
}

uint32_t face_blur_scratch_bytes(uint16_t width, uint16_t height) {
    /* The larger of the direct path at the maximum radius on the widest
     * rectangle and the finest pyramid level (D = 2) of the whole frame. */
    const uint32_t side = width > height ? width : height;
    const uint32_t direct = side * CHANNELS * (uint32_t)(2 * FACE_BLUR_MAX_RADIUS + 2);
    const uint32_t lw = (width + 1u) / 2u;
    const uint32_t lh = (height + 1u) / 2u;
    const uint32_t pyramid = lw * lh * CHANNELS + lw * CHANNELS * (uint32_t)(2 * FACE_BLUR_MAX_RADIUS + 2);
    return pyramid > direct ? pyramid : direct;
}

int face_blur_rect(uint16_t *frame, uint16_t width, uint16_t height, const face_rect_t *rect,
                   uint16_t sigma_q4, face_blur_mode_t mode, const face_blur_scratch_t *scratch) {
    if (frame == NULL || width == 0u || height == 0u || scratch == NULL || scratch->data == NULL ||
        sigma_q4 == 0u) {
        return FACE_BLUR_EBAD_ARG;
    }
    if (!rect_valid(rect, width, height)) {
        return FACE_BLUR_EBAD_RECT;
    }
    switch (mode) {
    case FACE_BLUR_GAUSSIAN_REFERENCE:
        return blur_direct(frame, width, rect, sigma_q4, scratch);
    case FACE_BLUR_GAUSSIAN:
        if (sigma_q4 < PYRAMID_SIGMA_Q4) {
            return blur_direct(frame, width, rect, sigma_q4, scratch);
        }
        return blur_pyramid(frame, width, rect, sigma_q4, scratch);
    case FACE_BLUR_PIXELATE:
        return pixelate(frame, width, rect, sigma_q4);
    default:
        return FACE_BLUR_EBAD_MODE;
    }
}

static int gate_valid(const face_blur_gate_t *gate, uint16_t width, uint16_t height) {
    return gate->mask != NULL && gate->size != 0u && gate->size <= 256u && gate->frame_w == width &&
           gate->frame_h == height && width <= FACE_BLUR_GATE_MAX_SIDE && height <= FACE_BLUR_GATE_MAX_SIDE;
}

int face_blur_gate_sample(const face_blur_gate_t *gate, uint16_t fx, uint16_t fy) {
    if (gate == NULL || !gate_valid(gate, gate->frame_w, gate->frame_h) || fx >= gate->frame_w ||
        fy >= gate->frame_h) {
        return -1;
    }
    gate_prepare(gate);
    s_gate = gate;
    const int w = (int)gate_weight(fx, fy);
    s_gate = NULL;
    return w;
}

int face_blur_rect_gated(uint16_t *frame, uint16_t width, uint16_t height, const face_rect_t *rect,
                         uint16_t sigma_q4, face_blur_mode_t mode, const face_blur_scratch_t *scratch,
                         const face_blur_gate_t *gate) {
    if (gate != NULL) {
        if (!gate_valid(gate, width, height)) {
            return FACE_BLUR_EBAD_ARG;
        }
        gate_prepare(gate);
    }
    s_gate = gate;
    const int rc = face_blur_rect(frame, width, height, rect, sigma_q4, mode, scratch);
    s_gate = NULL;
    return rc;
}

uint16_t face_blur_sigma_q4(const face_blur_config_t *cfg, const face_rect_t *rect) {
    if (cfg == NULL || rect == NULL) {
        return 0u;
    }
    const uint32_t w = rect->x2 > rect->x1 ? (uint32_t)(rect->x2 - rect->x1) : 0u;
    const uint32_t h = rect->y2 > rect->y1 ? (uint32_t)(rect->y2 - rect->y1) : 0u;
    const uint32_t side = w > h ? w : h;
    uint32_t q = side * cfg->strength / 16u; /* side * strength / 256 in Q4 */
    if (q < cfg->sigma_min_q4) {
        q = cfg->sigma_min_q4;
    }
    const uint32_t cap = (uint32_t)cfg->sigma_max * 16u;
    if (cap != 0u && q > cap) {
        q = cap;
    }
    if (q == 0u) {
        q = 16u;
    }
    return (uint16_t)(q > 65535u ? 65535u : q);
}

int face_blur_full_frame(uint16_t *frame, uint16_t width, uint16_t height,
                         const face_blur_config_t *cfg, const face_blur_scratch_t *scratch) {
    if (cfg == NULL) {
        return FACE_BLUR_EBAD_ARG;
    }
    const face_rect_t all = {0u, 0u, width, height};
    return face_blur_rect(frame, width, height, &all, face_blur_sigma_q4(cfg, &all),
                          (face_blur_mode_t)cfg->mode, scratch);
}
