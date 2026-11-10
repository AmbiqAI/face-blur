#include "face_seg.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

int face_seg_q_threshold(float score_thr, float scale, int32_t zero_point, int32_t *q_thr) {
    if (q_thr == NULL || !(score_thr > 0.0f) || !(score_thr < 1.0f) || !(scale > 0.0f) ||
        zero_point < -128 || zero_point > 127) {
        return FACE_SEG_EBAD_ARG;
    }
    const double p = (double)score_thr;
    const float logit = (float)log(p / (1.0 - p));
    const float t = (float)zero_point + logit / scale;
    double f = floor((double)t);
    if (f < -129.0) {
        f = -129.0;
    }
    if (f > 127.0) {
        f = 127.0;
    }
    *q_thr = (int32_t)f;
    return 0;
}

int32_t face_seg_mask(const int8_t *q, uint16_t size, int32_t q_thr, uint8_t *mask) {
    if (q == NULL || mask == NULL || size == 0u || size > FACE_SEG_MAX_SIZE) {
        return FACE_SEG_EBAD_ARG;
    }
    const uint32_t n = (uint32_t)size * size;
    int32_t count = 0;
    for (uint32_t i = 0u; i < n; ++i) {
        const uint8_t v = (int32_t)q[i] > q_thr ? 1u : 0u;
        mask[i] = v;
        count += v;
    }
    return count;
}

int face_seg_weight_lut(float scale, int32_t zero_point, float lo, float hi, uint8_t *lut) {
    if (lut == NULL || !(scale > 0.0f) || !(lo >= 0.0f) || !(hi > lo) || !(hi <= 1.0f) || zero_point < -128 ||
        zero_point > 127) {
        return FACE_SEG_EBAD_ARG;
    }
    for (int32_t i = 0; i < 256; ++i) {
        const float p = 1.0f / (1.0f + expf(-((float)(i - 128 - zero_point)) * scale));
        float w = (p - lo) / (hi - lo);
        if (!(w > 0.0f)) {
            w = 0.0f;
        }
        lut[i] = p >= hi || w >= 1.0f ? 255u : (uint8_t)(w * 255.0f + 0.5f);
    }
    return 0;
}

int32_t face_seg_weights(const int8_t *q, uint16_t size, const uint8_t *lut, uint8_t *weights) {
    if (q == NULL || lut == NULL || weights == NULL || size == 0u || size > FACE_SEG_MAX_SIZE) {
        return FACE_SEG_EBAD_ARG;
    }
    const uint32_t n = (uint32_t)size * size;
    int32_t count = 0;
    for (uint32_t i = 0u; i < n; ++i) {
        const uint8_t w = lut[(int32_t)q[i] + 128];
        weights[i] = w;
        count += w != 0u;
    }
    return count;
}

static uint32_t isqrt64(uint64_t v) {
    uint64_t lo = 0u, hi = 1u << 20;
    while (hi * hi <= v) {
        hi <<= 1;
    }
    while (lo + 1u < hi) {
        const uint64_t mid = (lo + hi) / 2u;
        if (mid * mid <= v) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return (uint32_t)lo;
}

int face_seg_spans(uint16_t dilate_px, uint16_t size, uint16_t frame_w, uint16_t frame_h, uint16_t *half_width,
                   uint32_t cap) {
    if (half_width == NULL || size == 0u || size > FACE_SEG_MAX_SIZE || frame_w == 0u || frame_h == 0u ||
        dilate_px > FACE_SEG_MAX_DILATE_PX) {
        return FACE_SEG_EBAD_ARG;
    }
    const uint64_t r = (uint64_t)dilate_px * size;
    const uint64_t r2 = r * r;
    const int ry = (int)(r / frame_h);
    if ((uint32_t)(2 * ry + 1) > cap || ry >= (int)size) {
        return FACE_SEG_ESCRATCH;
    }
    for (int dy = -ry; dy <= ry; ++dy) {
        const uint64_t ady = (uint64_t)(dy < 0 ? -dy : dy) * frame_h;
        const uint32_t hx = isqrt64(r2 - ady * ady) / frame_w;
        if (hx > 254u) {
            return FACE_SEG_EBAD_ARG;
        }
        half_width[dy + ry] = (uint16_t)hx;
    }
    return ry;
}

int face_seg_dilate(uint8_t *mask, uint16_t size, const uint16_t *half_width, int ry, uint8_t *scratch,
                    uint32_t scratch_bytes) {
    if (mask == NULL || half_width == NULL || size == 0u || size > FACE_SEG_MAX_SIZE || ry < 0 ||
        ry >= (int)size) {
        return FACE_SEG_EBAD_ARG;
    }
    const int s = size;
    if (scratch == NULL || scratch_bytes < (uint32_t)s * (uint32_t)s) {
        return FACE_SEG_ESCRATCH;
    }
    /* Bounding box of the set pixels; everything farther than the element's reach stays 0. */
    uint8_t row_any[FACE_SEG_MAX_SIZE];
    int x_lo = s, x_hi = -1, y_lo = s, y_hi = -1;
    for (int y = 0; y < s; ++y) {
        const uint8_t *m = mask + y * s;
        int first = -1, last = -1;
        for (int x = 0; x < s; ++x) {
            if (m[x]) {
                if (first < 0) first = x;
                last = x;
            }
        }
        row_any[y] = (uint8_t)(first >= 0);
        if (first >= 0) {
            if (first < x_lo) x_lo = first;
            if (last > x_hi) x_hi = last;
            if (y < y_lo) y_lo = y;
            y_hi = y;
        }
    }
    if (y_hi < 0) {
        return 0;
    }
    int h_max = 0;
    for (int i = 0; i <= 2 * ry; ++i) {
        if (half_width[i] > h_max) h_max = half_width[i];
    }
    const int c0 = x_lo - h_max < 0 ? 0 : x_lo - h_max;
    const int c1 = x_hi + h_max > s - 1 ? s - 1 : x_hi + h_max;
    const int r0 = y_lo - ry < 0 ? 0 : y_lo - ry;
    const int r1 = y_hi + ry > s - 1 ? s - 1 : y_hi + ry;
    /* dist[y][x], x in [c0, c1]: distance along row y to its nearest set pixel, saturated at 255. */
    for (int y = y_lo; y <= y_hi; ++y) {
        if (!row_any[y]) {
            continue;
        }
        const uint8_t *m = mask + y * s;
        uint8_t *d = scratch + y * s;
        uint32_t run = 255u;
        for (int x = c0; x <= c1; ++x) {
            run = m[x] ? 0u : (run < 255u ? run + 1u : 255u);
            d[x] = (uint8_t)run;
        }
        run = 255u;
        for (int x = c1; x >= c0; --x) {
            run = m[x] ? 0u : (run < 255u ? run + 1u : 255u);
            if (run < d[x]) {
                d[x] = (uint8_t)run;
            }
        }
    }
    for (int y = 0; y < s; ++y) {
        uint8_t *o = mask + y * s;
        memset(o, 0, (size_t)s);
        if (y < r0 || y > r1) {
            continue;
        }
        for (int dy = -ry; dy <= ry; ++dy) {
            const int sy = y + dy;
            if (sy < 0 || sy >= s || !row_any[sy]) {
                continue;
            }
            const uint8_t *d = scratch + sy * s;
            const uint8_t h = (uint8_t)half_width[dy + ry];
            for (int x = c0; x <= c1; ++x) {
                o[x] |= (uint8_t)(d[x] <= h);
            }
        }
    }
    return 0;
}

int face_seg_build_grid(const uint8_t *mask, uint16_t size, uint16_t cell, uint8_t *grid, uint32_t grid_cap,
                        uint16_t *grid_w) {
    if (mask == NULL || grid == NULL || grid_w == NULL || size == 0u || size > FACE_SEG_MAX_SIZE || cell == 0u) {
        return FACE_SEG_EBAD_ARG;
    }
    const uint32_t g = ((uint32_t)size + cell - 1u) / cell;
    if (g > FACE_SEG_MAX_GRID || g * g > grid_cap) {
        return FACE_SEG_EGRID;
    }
    memset(grid, 0, g * g);
    for (uint32_t y = 0u; y < size; ++y) {
        const uint8_t *row = mask + y * size;
        uint8_t *grow = grid + (y / cell) * g;
        for (uint32_t x = 0u; x < size; ++x) {
            if (row[x]) {
                grow[x / cell] = 1u;
            }
        }
    }
    *grid_w = (uint16_t)g;
    return 0;
}

int face_seg_components(const uint8_t *grid, uint16_t grid_w, uint16_t max_comp, uint16_t *boxes,
                        void *scratch, uint32_t scratch_bytes) {
    if (grid == NULL || boxes == NULL || scratch == NULL || grid_w == 0u || grid_w > FACE_SEG_MAX_GRID ||
        max_comp == 0u) {
        return FACE_SEG_EBAD_ARG;
    }
    const uint32_t n = (uint32_t)grid_w * grid_w;
    if (scratch_bytes < 4u * n) {
        return FACE_SEG_ESCRATCH;
    }
    uint16_t *label = (uint16_t *)scratch;
    uint16_t *stack = label + n;
    memset(label, 0, 2u * n);
    const int w = grid_w;
    uint32_t count = 0u;
    int all_x1 = w, all_y1 = w, all_x2 = 0, all_y2 = 0;
    for (int y = 0; y < w; ++y) {
        for (int x = 0; x < w; ++x) {
            const uint32_t i0 = (uint32_t)y * w + x;
            if (!grid[i0] || label[i0]) {
                continue;
            }
            ++count;
            const uint16_t lab = (uint16_t)(count > 65535u ? 65535u : count);
            uint32_t sp = 0u;
            stack[sp++] = (uint16_t)i0;
            label[i0] = lab;
            int x1 = x, y1 = y, x2 = x + 1, y2 = y + 1;
            while (sp > 0u) {
                const uint32_t ci = stack[--sp];
                const int cy = (int)(ci / (uint32_t)w);
                const int cx = (int)(ci % (uint32_t)w);
                if (cx < x1) x1 = cx;
                if (cy < y1) y1 = cy;
                if (cx + 1 > x2) x2 = cx + 1;
                if (cy + 1 > y2) y2 = cy + 1;
                for (int ny = cy - 1; ny <= cy + 1; ++ny) {
                    for (int nx = cx - 1; nx <= cx + 1; ++nx) {
                        if (ny < 0 || ny >= w || nx < 0 || nx >= w) {
                            continue;
                        }
                        const uint32_t ni = (uint32_t)ny * w + nx;
                        if (grid[ni] && !label[ni]) {
                            label[ni] = lab;
                            stack[sp++] = (uint16_t)ni; /* each cell is pushed once: sp <= n */
                        }
                    }
                }
            }
            if (count <= max_comp) {
                boxes[4u * (count - 1u) + 0u] = (uint16_t)x1;
                boxes[4u * (count - 1u) + 1u] = (uint16_t)y1;
                boxes[4u * (count - 1u) + 2u] = (uint16_t)x2;
                boxes[4u * (count - 1u) + 3u] = (uint16_t)y2;
            }
            if (x1 < all_x1) all_x1 = x1;
            if (y1 < all_y1) all_y1 = y1;
            if (x2 > all_x2) all_x2 = x2;
            if (y2 > all_y2) all_y2 = y2;
        }
    }
    if (count > max_comp) {
        boxes[0] = (uint16_t)all_x1;
        boxes[1] = (uint16_t)all_y1;
        boxes[2] = (uint16_t)all_x2;
        boxes[3] = (uint16_t)all_y2;
        return 1;
    }
    return (int)count;
}

static uint16_t box_lo(uint32_t g, uint32_t cell, uint32_t frame, uint32_t size) {
    const uint32_t v = (g * cell * frame) / size;
    return (uint16_t)(v > frame ? frame : v);
}

static uint16_t box_hi(uint32_t g, uint32_t cell, uint32_t frame, uint32_t size) {
    const uint32_t v = (g * cell * frame + size - 1u) / size;
    return (uint16_t)(v > frame ? frame : v);
}

face_rect_t face_seg_box_to_frame(const uint16_t *box, uint16_t size, uint16_t cell, uint16_t frame_w,
                                  uint16_t frame_h) {
    face_rect_t r = {0u, 0u, 0u, 0u};
    if (box == NULL || size == 0u || cell == 0u) {
        return r;
    }
    r.x1 = box_lo(box[0], cell, frame_w, size);
    r.y1 = box_lo(box[1], cell, frame_h, size);
    r.x2 = box_hi(box[2], cell, frame_w, size);
    r.y2 = box_hi(box[3], cell, frame_h, size);
    return r;
}
