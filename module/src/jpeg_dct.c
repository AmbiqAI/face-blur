#include "jpeg_dct.h"

#include <string.h>

#if defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE & 1)
#include <arm_mve.h>
#define JPEG_DCT_MVE 1
#else
#define JPEG_DCT_MVE 0
#endif

static const uint8_t kZigzag[64] = {
    0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,  12, 19, 26, 33, 40, 48,
    41, 34, 27, 20, 13, 6,  7,  14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23,
    30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
};

static uint32_t be16(const uint8_t *p) {
    return ((uint32_t)p[0] << 8) | p[1];
}

static jpeg_dct_status_t parse_dqt(const uint8_t *p, uint32_t len, jpeg_dct_info_t *info, bool *have) {
    while (len > 0u) {
        const uint8_t pq = p[0] >> 4;
        const uint8_t tq = p[0] & 15u;
        if (pq != 0u || tq > 1u || len < 65u) {
            return JPEG_DCT_ERR_TABLE;
        }
        for (uint32_t k = 0u; k < 64u; ++k) {
            if (p[1 + k] == 0u) {
                return JPEG_DCT_ERR_TABLE;
            }
            info->qt[tq][kZigzag[k]] = p[1 + k];
        }
        have[tq] = true;
        p += 65u;
        len -= 65u;
    }
    return JPEG_DCT_OK;
}

static jpeg_dct_status_t parse_dht(const uint8_t *p, uint32_t len, jpeg_dct_info_t *info, bool *have_dc,
                                   bool *have_ac) {
    while (len > 0u) {
        if (len < 17u) {
            return JPEG_DCT_ERR_TABLE;
        }
        const uint8_t tc = p[0] >> 4;
        const uint8_t th = p[0] & 15u;
        if (tc > 1u || th > 1u) {
            return JPEG_DCT_ERR_TABLE;
        }
        jpeg_dct_huff_spec_t *spec = tc == 0u ? &info->dc[th] : &info->ac[th];
        uint32_t count = 0u;
        spec->bits[0] = 0u;
        for (uint32_t l = 1u; l <= 16u; ++l) {
            spec->bits[l] = p[l];
            count += p[l];
        }
        if (count == 0u || count > 256u || len < 17u + count) {
            return JPEG_DCT_ERR_TABLE;
        }
        memcpy(spec->vals, p + 17, count);
        spec->count = (uint16_t)count;
        (tc == 0u ? have_dc : have_ac)[th] = true;
        p += 17u + count;
        len -= 17u + count;
    }
    return JPEG_DCT_OK;
}

static jpeg_dct_status_t parse_sof0(const uint8_t *p, uint32_t len, jpeg_dct_info_t *info) {
    if (len != 6u + 3u * 3u || p[0] != 8u || p[5] != 3u) {
        return JPEG_DCT_ERR_UNSUPPORTED;
    }
    info->height = (uint16_t)be16(p + 1);
    info->width = (uint16_t)be16(p + 3);
    if (info->width == 0u || info->height == 0u || (info->width % 16u) != 0u || (info->height % 8u) != 0u) {
        return JPEG_DCT_ERR_UNSUPPORTED;
    }
    static const uint8_t kSampling[3] = {0x21, 0x11, 0x11};
    for (uint32_t c = 0u; c < 3u; ++c) {
        const uint8_t *comp = p + 6 + 3 * c;
        if (comp[0] != c + 1u || comp[1] != kSampling[c] || comp[2] > 1u) {
            return JPEG_DCT_ERR_UNSUPPORTED;
        }
        info->comp_qt[c] = comp[2];
    }
    info->blocks_w = (uint16_t)(info->width / 8u);
    info->blocks_h = (uint16_t)(info->height / 8u);
    return JPEG_DCT_OK;
}

static jpeg_dct_status_t parse_sos(const uint8_t *p, uint32_t len, jpeg_dct_info_t *info) {
    if (len != 1u + 3u * 2u + 3u || p[0] != 3u) {
        return JPEG_DCT_ERR_UNSUPPORTED;
    }
    for (uint32_t c = 0u; c < 3u; ++c) {
        const uint8_t id = p[1 + 2 * c];
        const uint8_t td = p[2 + 2 * c] >> 4;
        const uint8_t ta = p[2 + 2 * c] & 15u;
        if (id != c + 1u || td > 1u || ta > 1u) {
            return JPEG_DCT_ERR_UNSUPPORTED;
        }
        info->comp_dc[c] = td;
        info->comp_ac[c] = ta;
    }
    if (p[7] != 0u || p[8] != 63u || p[9] != 0u) {
        return JPEG_DCT_ERR_UNSUPPORTED;
    }
    return JPEG_DCT_OK;
}

jpeg_dct_status_t jpeg_dct_parse(const uint8_t *jpeg, uint32_t len, jpeg_dct_info_t *info) {
    if (jpeg == NULL || info == NULL || len < 4u) {
        return JPEG_DCT_ERR_ARG;
    }
    memset(info, 0, sizeof(*info));
    if (jpeg[0] != 0xFFu || jpeg[1] != 0xD8u) {
        return JPEG_DCT_ERR_MARKER;
    }
    bool have_qt[2] = {false, false}, have_dc[2] = {false, false}, have_ac[2] = {false, false};
    bool have_sof = false;
    uint32_t pos = 2u;
    for (;;) {
        if (pos + 4u > len) {
            return JPEG_DCT_ERR_MARKER;
        }
        if (jpeg[pos] != 0xFFu) {
            return JPEG_DCT_ERR_MARKER;
        }
        const uint8_t marker = jpeg[pos + 1];
        if (marker == 0xFFu) {
            ++pos; /* fill byte */
            continue;
        }
        const uint32_t seg = be16(jpeg + pos + 2);
        if (seg < 2u || pos + 2u + seg > len) {
            return JPEG_DCT_ERR_MARKER;
        }
        const uint8_t *body = jpeg + pos + 4;
        const uint32_t body_len = seg - 2u;
        jpeg_dct_status_t st = JPEG_DCT_OK;
        if (marker == 0xDBu) {
            st = parse_dqt(body, body_len, info, have_qt);
        } else if (marker == 0xC4u) {
            st = parse_dht(body, body_len, info, have_dc, have_ac);
        } else if (marker == 0xC0u) {
            st = have_sof ? JPEG_DCT_ERR_UNSUPPORTED : parse_sof0(body, body_len, info);
            have_sof = true;
        } else if (marker == 0xDDu) {
            st = (body_len == 2u && be16(body) == 0u) ? JPEG_DCT_OK : JPEG_DCT_ERR_UNSUPPORTED;
        } else if ((marker >= 0xC1u && marker <= 0xCFu) || marker == 0xD8u || marker == 0xD9u ||
                   (marker >= 0xD0u && marker <= 0xD7u)) {
            st = (marker >= 0xC1u && marker <= 0xCFu) ? JPEG_DCT_ERR_UNSUPPORTED : JPEG_DCT_ERR_MARKER;
        } else if (marker == 0xDAu) {
            if (!have_sof) {
                return JPEG_DCT_ERR_MARKER;
            }
            st = parse_sos(body, body_len, info);
            if (st != JPEG_DCT_OK) {
                return st;
            }
            for (uint32_t c = 0u; c < 3u; ++c) {
                if (!have_qt[info->comp_qt[c]] || !have_dc[info->comp_dc[c]] || !have_ac[info->comp_ac[c]]) {
                    return JPEG_DCT_ERR_TABLE;
                }
            }
            info->header = jpeg;
            info->header_len = pos + 2u + seg;
            uint32_t end = info->header_len;
            /* The scan ends at the first marker other than a stuffed 0xFF00 or a fill byte. */
            while (end + 1u < len && !(jpeg[end] == 0xFFu && jpeg[end + 1] != 0x00u && jpeg[end + 1] != 0xFFu)) {
                ++end;
            }
            if (end + 1u >= len || jpeg[end + 1] != 0xD9u) {
                return JPEG_DCT_ERR_MARKER;
            }
            info->scan = jpeg + info->header_len;
            info->scan_len = end - info->header_len;
            return JPEG_DCT_OK;
        }
        if (st != JPEG_DCT_OK) {
            return st;
        }
        pos += 2u + seg;
    }
}

static jpeg_dct_status_t build_hdec(const jpeg_dct_huff_spec_t *spec, jpeg_dct_hdec_t *h) {
    memset(h->look_len, 0, sizeof(h->look_len));
    uint32_t code = 0u, k = 0u;
    for (uint32_t l = 1u; l <= 16u; ++l) {
        h->valoff[l] = (int32_t)k - (int32_t)code;
        for (uint32_t i = 0u; i < spec->bits[l]; ++i, ++k, ++code) {
            if (code >= (1u << l)) {
                return JPEG_DCT_ERR_TABLE;
            }
            if (l <= 9u) {
                const uint32_t shift = 9u - l;
                for (uint32_t j = 0u; j < (1u << shift); ++j) {
                    h->look_len[(code << shift) | j] = (uint8_t)l;
                    h->look_sym[(code << shift) | j] = spec->vals[k];
                }
            }
        }
        h->maxcode[l] = spec->bits[l] != 0u ? (int32_t)code - 1 : -1;
        code <<= 1;
    }
    h->maxcode[17] = 0x7FFFFFFF;
    memcpy(h->vals, spec->vals, spec->count);
    return JPEG_DCT_OK;
}

typedef struct {
    const uint8_t *p, *end;
    uint32_t acc;  /* left-aligned bits */
    int32_t bits;  /* valid bits in acc */
    uint32_t pad;  /* zero bits appended past the end of the data */
    uint32_t loaded; /* bits moved into acc so far; loaded - bits = position in the unstuffed scan */
} bitreader_t;

static void br_fill(bitreader_t *b) {
    while (b->bits <= 24) {
        uint32_t byte = 0u;
        if (b->p < b->end) {
            byte = *b->p++;
            if (byte == 0xFFu) {
                if (b->p < b->end && *b->p == 0x00u) {
                    ++b->p;
                } else {
                    b->end = b->p - 1; /* a marker: data ends here */
                    byte = 0u;
                    b->pad += 8u;
                }
            }
        } else {
            b->pad += 8u;
        }
        b->acc |= byte << (24 - b->bits);
        b->bits += 8;
        b->loaded += 8u;
    }
}

static inline uint32_t br_get(bitreader_t *b, uint32_t n) {
    if (n == 0u) {
        return 0u;
    }
    if (b->bits < (int32_t)n) {
        br_fill(b);
    }
    const uint32_t v = b->acc >> (32u - n);
    b->acc <<= n;
    b->bits -= (int32_t)n;
    return v;
}

static inline int32_t br_huff(bitreader_t *b, const jpeg_dct_hdec_t *h) {
    if (b->bits < 16) {
        br_fill(b);
    }
    const uint32_t peek = b->acc >> 23;
    const uint32_t l = h->look_len[peek];
    if (l != 0u) {
        b->acc <<= l;
        b->bits -= (int32_t)l;
        return h->look_sym[peek];
    }
    for (uint32_t len = 10u; len <= 16u; ++len) {
        const int32_t code = (int32_t)(b->acc >> (32u - len));
        if (code <= h->maxcode[len]) {
            const int32_t idx = h->valoff[len] + code;
            if (idx < 0 || idx > 255) {
                return -1;
            }
            b->acc <<= len;
            b->bits -= (int32_t)len;
            return h->vals[idx];
        }
    }
    return -1;
}

static inline int32_t extend(uint32_t v, uint32_t s) {
    return (s != 0u && v < (1u << (s - 1u))) ? (int32_t)v - (int32_t)(1u << s) + 1 : (int32_t)v;
}

/* AC lookahead entry: bits 0-4 bits to consume, 5-7 kind, 8-11 zero run, 12-15 size, 16-31 value. */
enum { FAST_SLOW = 0, FAST_COEF = 1, FAST_EOB = 2, FAST_ZRL = 3, FAST_SYMBOL = 4 };
#define FAST_ENTRY(len, kind, run, size, value)                                                         \
    ((uint32_t)(len) | ((uint32_t)(kind) << 5) | ((uint32_t)(run) << 8) | ((uint32_t)(size) << 12) | \
     ((uint32_t)(uint16_t)(int16_t)(value) << 16))

/* Codes up to JPEG_DCT_FAST_BITS long decode in one lookup; when the value bits fit too, so does the
 * coefficient. Longer codes and invalid symbols stay FAST_SLOW and take the canonical path. */
static void build_ac_fast(const jpeg_dct_huff_spec_t *spec, uint32_t *fast) {
    const uint32_t nb = JPEG_DCT_FAST_BITS;
    memset(fast, 0, (1u << nb) * sizeof(uint32_t));
    uint32_t code = 0u, k = 0u;
    for (uint32_t l = 1u; l <= 16u; ++l) {
        for (uint32_t i = 0u; i < spec->bits[l]; ++i, ++k, ++code) {
            if (l > nb || code >= (1u << l)) {
                continue;
            }
            const uint32_t sym = spec->vals[k];
            const uint32_t run = sym >> 4, size = sym & 15u;
            const uint32_t base = code << (nb - l), span = 1u << (nb - l);
            for (uint32_t j = 0u; j < span; ++j) {
                uint32_t e = FAST_ENTRY(0, FAST_SLOW, 0, 0, 0);
                if (sym == 0x00u) {
                    e = FAST_ENTRY(l, FAST_EOB, 0, 0, 0);
                } else if (sym == 0xF0u) {
                    e = FAST_ENTRY(l, FAST_ZRL, 0, 0, 0);
                } else if (size != 0u && size <= 10u) {
                    if (l + size <= nb) {
                        const uint32_t vbits = (j >> (nb - l - size)) & ((1u << size) - 1u);
                        e = FAST_ENTRY(l + size, FAST_COEF, run, size, extend(vbits, size));
                    } else {
                        e = FAST_ENTRY(l, FAST_SYMBOL, run, size, 0);
                    }
                }
                fast[base + j] = e;
            }
        }
        code <<= 1;
    }
}

static jpeg_dct_status_t decode_block(bitreader_t *b, const jpeg_dct_hdec_t *hdc, const jpeg_dct_hdec_t *hac,
                                      const uint32_t *fast, int32_t *pred, int16_t *blk) {
    memset(blk, 0, 64u * sizeof(int16_t));
    const int32_t s = br_huff(b, hdc);
    if (s < 0 || s > 11) {
        return JPEG_DCT_ERR_HUFFMAN;
    }
    *pred += extend(br_get(b, (uint32_t)s), (uint32_t)s);
    if (*pred < -JPEG_DCT_MAX_COEF || *pred > JPEG_DCT_MAX_COEF) {
        return JPEG_DCT_ERR_RANGE;
    }
    blk[0] = (int16_t)*pred;
    for (uint32_t k = 1u; k < 64u;) {
        if (b->bits < 16) {
            br_fill(b);
        }
        const uint32_t e = fast[b->acc >> (32u - JPEG_DCT_FAST_BITS)];
        const uint32_t kind = (e >> 5) & 7u;
        if (kind != FAST_SLOW) {
            const uint32_t len = e & 31u;
            b->acc <<= len;
            b->bits -= (int32_t)len;
            if (kind == FAST_EOB) {
                break;
            }
            if (kind == FAST_ZRL) {
                k += 16u;
                if (k > 64u) {
                    return JPEG_DCT_ERR_HUFFMAN;
                }
                continue;
            }
            k += (e >> 8) & 15u;
            if (k > 63u) {
                return JPEG_DCT_ERR_HUFFMAN;
            }
            if (kind == FAST_COEF) {
                blk[kZigzag[k]] = (int16_t)(e >> 16);
            } else {
                const uint32_t sz = (e >> 12) & 15u;
                blk[kZigzag[k]] = (int16_t)extend(br_get(b, sz), sz);
            }
            ++k;
            continue;
        }
        const int32_t rs = br_huff(b, hac);
        if (rs < 0) {
            return JPEG_DCT_ERR_HUFFMAN;
        }
        const uint32_t r = (uint32_t)rs >> 4;
        const uint32_t sz = (uint32_t)rs & 15u;
        if (sz == 0u) {
            if (r != 15u) {
                break; /* EOB */
            }
            k += 16u;
            if (k > 64u) {
                return JPEG_DCT_ERR_HUFFMAN;
            }
            continue;
        }
        k += r;
        if (k > 63u || sz > 10u) {
            return JPEG_DCT_ERR_HUFFMAN;
        }
        blk[kZigzag[k]] = (int16_t)extend(br_get(b, sz), sz);
        ++k;
    }
    return JPEG_DCT_OK;
}

/* One luma block's coefficients clamped to int8 (the identity-lut model input). */
static inline void narrow_block(const int16_t *blk, int8_t *o) {
#if JPEG_DCT_MVE
    for (uint32_t k = 0u; k < 64u; k += 8u) {
        vstrbq_s16(o + k, vmaxq_s16(vminq_s16(vld1q_s16(blk + k), vdupq_n_s16(127)), vdupq_n_s16(-128)));
    }
#else
    for (uint32_t k = 0u; k < 64u; ++k) {
        const int16_t v = blk[k];
        o[k] = (int8_t)(v < -128 ? -128 : (v > 127 ? 127 : v));
    }
#endif
}

static inline int8_t clamp8(int32_t v) {
    return (int8_t)(v < -128 ? -128 : (v > 127 ? 127 : v));
}

static bool planes_fit(const jpeg_dct_info_t *info, const jpeg_dct_planes_t *planes) {
    const uint32_t yb = (uint32_t)info->blocks_w * info->blocks_h;
    return planes->y != NULL && planes->cb != NULL && planes->cr != NULL && planes->y_capacity >= yb &&
           planes->c_capacity >= yb / 2u;
}

jpeg_dct_status_t jpeg_dct_decode(const jpeg_dct_info_t *info, jpeg_dct_decoder_t *dec,
                                  const jpeg_dct_planes_t *planes) {
    if (info == NULL || dec == NULL || planes == NULL || info->scan == NULL || info->blocks_w == 0u) {
        return JPEG_DCT_ERR_ARG;
    }
    if (!planes_fit(info, planes)) {
        return JPEG_DCT_ERR_SPACE;
    }
    for (uint32_t t = 0u; t < 2u; ++t) {
        /* Tables a component does not reference may be absent (count 0); build only real ones. */
        if (info->dc[t].count != 0u && build_hdec(&info->dc[t], &dec->dc[t]) != JPEG_DCT_OK) {
            return JPEG_DCT_ERR_TABLE;
        }
        if (info->ac[t].count != 0u) {
            if (build_hdec(&info->ac[t], &dec->ac[t]) != JPEG_DCT_OK) {
                return JPEG_DCT_ERR_TABLE;
            }
            build_ac_fast(&info->ac[t], dec->ac_fast[t]);
        }
    }
    if (planes->input != NULL &&
        planes->input_len < (uint32_t)info->blocks_w * info->blocks_h * JPEG_DCT_INPUT_CHANNELS) {
        return JPEG_DCT_ERR_SPACE;
    }
    bitreader_t b = {info->scan, info->scan + info->scan_len, 0u, 0, 0u, 0u};
    int32_t pred[3] = {0, 0, 0};
    const uint32_t mcus_w = info->blocks_w / 2u;
    const uint32_t mcus = mcus_w * info->blocks_h;
    if (planes->mcu_bits != NULL && planes->mcu_capacity < mcus + 1u) {
        return JPEG_DCT_ERR_SPACE;
    }
    int16_t *const out[3] = {planes->y, planes->cb, planes->cr};
    for (uint32_t my = 0u; my < info->blocks_h; ++my) {
        for (uint32_t mx = 0u; mx < mcus_w; ++mx) {
            if (planes->mcu_bits != NULL) {
                planes->mcu_bits[my * mcus_w + mx] = b.loaded - (uint32_t)b.bits;
            }
            const uint32_t yblk = my * info->blocks_w + 2u * mx;
            const uint32_t cblk = my * mcus_w + mx;
            const uint32_t blocks[4] = {yblk, yblk + 1u, cblk, cblk};
            static const uint8_t comp_of[4] = {0, 0, 1, 2};
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t c = comp_of[i];
                int16_t *blk = out[c] + 64u * blocks[i];
                const jpeg_dct_status_t st = decode_block(&b, &dec->dc[info->comp_dc[c]], &dec->ac[info->comp_ac[c]],
                                                          dec->ac_fast[info->comp_ac[c]], &pred[c], blk);
                if (st != JPEG_DCT_OK) {
                    return st;
                }
                if (b.pad > 0u && (int32_t)b.pad > b.bits) {
                    return JPEG_DCT_ERR_TRUNCATED;
                }
                if (planes->input != NULL && c == 0u) {
                    narrow_block(blk, planes->input + JPEG_DCT_INPUT_CHANNELS * blocks[i]);
                }
            }
            if (planes->input != NULL) {
                const int8_t cb = clamp8(out[1][64u * cblk]), cr = clamp8(out[2][64u * cblk]);
                int8_t *o = planes->input + JPEG_DCT_INPUT_CHANNELS * yblk;
                o[64] = cb;
                o[65] = cr;
                o[JPEG_DCT_INPUT_CHANNELS + 64u] = cb;
                o[JPEG_DCT_INPUT_CHANNELS + 65u] = cr;
            }
        }
    }
    if (planes->mcu_bits != NULL) {
        planes->mcu_bits[mcus] = b.loaded - (uint32_t)b.bits;
    }
    return JPEG_DCT_OK;
}

static jpeg_dct_status_t build_henc(const jpeg_dct_huff_spec_t *spec, jpeg_dct_henc_t *h) {
    memset(h->size, 0, sizeof(h->size));
    uint32_t code = 0u, k = 0u;
    for (uint32_t l = 1u; l <= 16u; ++l) {
        for (uint32_t i = 0u; i < spec->bits[l]; ++i, ++k, ++code) {
            if (code >= (1u << l) || h->size[spec->vals[k]] != 0u) {
                return JPEG_DCT_ERR_TABLE;
            }
            h->code[spec->vals[k]] = (uint16_t)code;
            h->size[spec->vals[k]] = (uint8_t)l;
        }
        code <<= 1;
    }
    return JPEG_DCT_OK;
}

typedef struct {
    uint8_t *out;
    uint32_t cap, len;
    uint32_t acc;
    uint32_t bits;
    bool full;
} bitwriter_t;

static inline void bw_byte(bitwriter_t *w, uint8_t v) {
    if (w->len < w->cap) {
        w->out[w->len++] = v;
    } else {
        w->full = true;
    }
}

static inline void bw_put(bitwriter_t *w, uint32_t code, uint32_t size) {
    w->acc = (w->acc << size) | (code & ((1u << size) - 1u));
    w->bits += size;
    while (w->bits >= 8u) {
        const uint8_t v = (uint8_t)(w->acc >> (w->bits - 8u));
        bw_byte(w, v);
        if (v == 0xFFu) {
            bw_byte(w, 0x00u);
        }
        w->bits -= 8u;
    }
    w->acc &= (1u << w->bits) - 1u;
}

static inline uint32_t magnitude(int32_t v) {
    const uint32_t a = (uint32_t)(v < 0 ? -v : v);
    return a == 0u ? 0u : 32u - (uint32_t)__builtin_clz(a);
}

static bool put_symbol(bitwriter_t *w, const jpeg_dct_henc_t *h, uint32_t sym) {
    if (h->size[sym] == 0u) {
        return false;
    }
    bw_put(w, h->code[sym], h->size[sym]);
    return true;
}

static jpeg_dct_status_t encode_block(bitwriter_t *w, const jpeg_dct_henc_t *hdc, const jpeg_dct_henc_t *hac,
                                      int32_t *pred, const int16_t *blk) {
    if (blk[0] < -JPEG_DCT_MAX_COEF || blk[0] > JPEG_DCT_MAX_COEF) {
        return JPEG_DCT_ERR_RANGE;
    }
    const int32_t diff = blk[0] - *pred;
    *pred = blk[0];
    uint32_t s = magnitude(diff);
    if (s > 11u || !put_symbol(w, hdc, s)) {
        return JPEG_DCT_ERR_TABLE;
    }
    if (s != 0u) {
        bw_put(w, (uint32_t)(diff < 0 ? diff - 1 : diff), s);
    }
    /* Nonzero AC positions in zigzag order, then only those are visited. */
    uint64_t nz = 0u;
    for (uint32_t k = 1u; k < 64u; ++k) {
        nz |= (uint64_t)(blk[kZigzag[k]] != 0) << k;
    }
    uint32_t last = 0u;
    while (nz != 0u) {
        const uint32_t k = (uint32_t)__builtin_ctzll(nz);
        nz &= nz - 1u;
        const int32_t v = blk[kZigzag[k]];
        if (v < -1023 || v > 1023) {
            return JPEG_DCT_ERR_RANGE;
        }
        uint32_t run = k - last - 1u;
        while (run >= 16u) {
            if (!put_symbol(w, hac, 0xF0u)) {
                return JPEG_DCT_ERR_TABLE;
            }
            run -= 16u;
        }
        s = magnitude(v);
        if (!put_symbol(w, hac, (run << 4) | s)) {
            return JPEG_DCT_ERR_TABLE;
        }
        bw_put(w, (uint32_t)(v < 0 ? v - 1 : v), s);
        last = k;
    }
    if (last != 63u && !put_symbol(w, hac, 0x00u)) {
        return JPEG_DCT_ERR_TABLE;
    }
    return JPEG_DCT_OK;
}

/* Copies n bits of the source scan into the output (the writer re-stuffs 0xFF bytes). */
static void copy_bits(bitreader_t *src, bitwriter_t *w, uint32_t n) {
    while (n >= 16u) {
        bw_put(w, br_get(src, 16u), 16u);
        n -= 16u;
    }
    bw_put(w, br_get(src, n), n);
}

static void skip_bits(bitreader_t *src, uint32_t n) {
    while (n >= 16u) {
        (void)br_get(src, 16u);
        n -= 16u;
    }
    (void)br_get(src, n);
}

jpeg_dct_status_t jpeg_dct_encode(const jpeg_dct_info_t *info, jpeg_dct_encoder_t *enc,
                                  const jpeg_dct_planes_t *planes, const uint8_t *dirty, uint8_t *out,
                                  uint32_t cap, uint32_t *out_len) {
    if (info == NULL || enc == NULL || planes == NULL || out == NULL || out_len == NULL || info->header == NULL ||
        info->blocks_w == 0u) {
        return JPEG_DCT_ERR_ARG;
    }
    *out_len = 0u;
    if (!planes_fit(info, planes)) {
        return JPEG_DCT_ERR_SPACE;
    }
    const uint32_t mcus_w = info->blocks_w / 2u;
    const uint32_t mcus = mcus_w * info->blocks_h;
    if (dirty != NULL) {
        /* Copying needs the offsets of this very scan, and a source the output does not overwrite. */
        const uint8_t *src_end = info->scan + info->scan_len;
        if (planes->mcu_bits == NULL || planes->mcu_capacity < mcus + 1u || info->scan == NULL ||
            (out < src_end && info->header < out + cap)) {
            return JPEG_DCT_ERR_ARG;
        }
        for (uint32_t i = 0u; i < mcus; ++i) {
            if (planes->mcu_bits[i] > planes->mcu_bits[i + 1u]) {
                return JPEG_DCT_ERR_ARG;
            }
        }
        if (planes->mcu_bits[mcus] > 8u * info->scan_len) {
            return JPEG_DCT_ERR_ARG;
        }
    }
    if (cap < info->header_len + 2u) {
        return JPEG_DCT_ERR_SPACE;
    }
    for (uint32_t c = 0u; c < 3u; ++c) {
        const uint32_t td = info->comp_dc[c], ta = info->comp_ac[c];
        if (build_henc(&info->dc[td], &enc->dc[td]) != JPEG_DCT_OK ||
            build_henc(&info->ac[ta], &enc->ac[ta]) != JPEG_DCT_OK) {
            return JPEG_DCT_ERR_TABLE;
        }
    }
    memmove(out, info->header, info->header_len);
    bitwriter_t w = {out, cap - 2u, info->header_len, 0u, 0u, false};
    bitreader_t src = {info->scan, info->scan + info->scan_len, 0u, 0, 0u, 0u};
    uint32_t src_pos = 0u;
    int32_t pred[3] = {0, 0, 0};
    const int16_t *const in[3] = {planes->y, planes->cb, planes->cr};
    for (uint32_t m = 0u; m < mcus; ++m) {
        const uint32_t my = m / mcus_w, mx = m % mcus_w;
        const uint32_t yblk = my * info->blocks_w + 2u * mx;
        const uint32_t cblk = m;
        /* An MCU after a changed one is re-encoded too: its DC differences depend on the changed DCs. */
        const bool fresh = dirty == NULL || dirty[m] != 0u || (m > 0u && dirty[m - 1u] != 0u);
        if (!fresh) {
            skip_bits(&src, planes->mcu_bits[m] - src_pos);
            copy_bits(&src, &w, planes->mcu_bits[m + 1u] - planes->mcu_bits[m]);
            src_pos = planes->mcu_bits[m + 1u];
            pred[0] = in[0][64u * (yblk + 1u)];
            pred[1] = in[1][64u * cblk];
            pred[2] = in[2][64u * cblk];
        } else {
            const uint32_t blocks[4] = {yblk, yblk + 1u, cblk, cblk};
            static const uint8_t comp_of[4] = {0, 0, 1, 2};
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t c = comp_of[i];
                const jpeg_dct_status_t st = encode_block(&w, &enc->dc[info->comp_dc[c]], &enc->ac[info->comp_ac[c]],
                                                          &pred[c], in[c] + 64u * blocks[i]);
                if (st != JPEG_DCT_OK) {
                    return st;
                }
            }
        }
        if (w.full) {
            return JPEG_DCT_ERR_SPACE;
        }
    }
    if (w.bits != 0u) {
        bw_put(&w, 0xFFu, 8u - w.bits); /* pad with ones */
    }
    if (w.full) {
        return JPEG_DCT_ERR_SPACE;
    }
    w.out[w.len++] = 0xFFu; /* cap - 2 reserved these two bytes */
    w.out[w.len++] = 0xD9u;
    *out_len = w.len;
    return JPEG_DCT_OK;
}

jpeg_dct_status_t jpeg_dct_to_input_i8(const jpeg_dct_info_t *info, const jpeg_dct_planes_t *planes,
                                       const int8_t lut[256], int8_t *out, uint32_t out_len) {
    if (info == NULL || planes == NULL || lut == NULL || out == NULL || info->blocks_w == 0u) {
        return JPEG_DCT_ERR_ARG;
    }
    if (!planes_fit(info, planes)) {
        return JPEG_DCT_ERR_SPACE;
    }
    const uint32_t blocks = (uint32_t)info->blocks_w * info->blocks_h;
    if (out_len < blocks * JPEG_DCT_INPUT_CHANNELS) {
        return JPEG_DCT_ERR_SPACE;
    }
    const uint32_t cw = info->blocks_w / 2u;
    bool identity = true;
    for (int32_t i = 0; i < 256; ++i) {
        identity &= lut[i] == (int8_t)(i - 128);
    }
    for (uint32_t by = 0u; by < info->blocks_h; ++by) {
        for (uint32_t bx = 0u; bx < info->blocks_w; ++bx) {
            const int16_t *blk = planes->y + 64u * (by * info->blocks_w + bx);
            int8_t *o = out + JPEG_DCT_INPUT_CHANNELS * (by * info->blocks_w + bx);
            if (identity) {
                /* Input quantized with scale 1, zero point 0: a plain saturating narrow. */
#if JPEG_DCT_MVE
                for (uint32_t k = 0u; k < 64u; k += 8u) {
                    const int16x8_t v = vmaxq_s16(vminq_s16(vld1q_s16(blk + k), vdupq_n_s16(127)), vdupq_n_s16(-128));
                    vstrbq_s16(o + k, v);
                }
#else
                for (uint32_t k = 0u; k < 64u; ++k) {
                    const int16_t v = blk[k];
                    o[k] = (int8_t)(v < -128 ? -128 : (v > 127 ? 127 : v));
                }
#endif
            } else {
                for (uint32_t k = 0u; k < 64u; ++k) {
                    int32_t v = blk[k];
                    v = v < -128 ? -128 : (v > 127 ? 127 : v);
                    o[k] = lut[v + 128];
                }
            }
            const uint32_t c = by * cw + bx / 2u;
            int32_t cb = planes->cb[64u * c], cr = planes->cr[64u * c];
            cb = cb < -128 ? -128 : (cb > 127 ? 127 : cb);
            cr = cr < -128 ? -128 : (cr > 127 ? 127 : cr);
            o[64] = lut[cb + 128];
            o[65] = lut[cr + 128];
        }
    }
    return JPEG_DCT_OK;
}

/* Summed-area table of the DC values of a w x h block grid: sat[(y+1)(w+1) + x+1] = sum over [0,y] x [0,x]. */
static void dc_integral(const int16_t *plane, uint32_t w, uint32_t h, int32_t *sat) {
    for (uint32_t x = 0u; x <= w; ++x) {
        sat[x] = 0;
    }
    for (uint32_t y = 0u; y < h; ++y) {
        int32_t row = 0;
        sat[(y + 1u) * (w + 1u)] = 0;
        for (uint32_t x = 0u; x < w; ++x) {
            row += plane[64u * (y * w + x)];
            sat[(y + 1u) * (w + 1u) + x + 1u] = sat[y * (w + 1u) + x + 1u] + row;
        }
    }
}

static int16_t dc_box_mean(const int32_t *sat, uint32_t w, uint32_t h, uint32_t x, uint32_t y, uint32_t rx,
                           uint32_t ry) {
    const uint32_t x0 = x > rx ? x - rx : 0u;
    const uint32_t y0 = y > ry ? y - ry : 0u;
    const uint32_t x1 = x + rx < w ? x + rx + 1u : w;
    const uint32_t y1 = y + ry < h ? y + ry + 1u : h;
    const uint32_t s = w + 1u;
    const int32_t sum = sat[y1 * s + x1] - sat[y0 * s + x1] - sat[y1 * s + x0] + sat[y0 * s + x0];
    const int32_t n = (int32_t)((y1 - y0) * (x1 - x0));
    return (int16_t)(sum >= 0 ? (sum + n / 2) / n : -((-sum + n / 2) / n));
}

static void blur_block(int16_t *blk, int16_t mean, uint32_t w) {
    if (w == 0u) {
        return;
    }
    const int32_t keep = 255 - (int32_t)w;
    blk[0] = (int16_t)((blk[0] * keep + mean * (int32_t)w) / 255);
    for (uint32_t k = 1u; k < 64u; ++k) {
        blk[k] = (int16_t)(blk[k] * keep / 255);
    }
}

jpeg_dct_status_t jpeg_dct_blur(const jpeg_dct_info_t *info, const jpeg_dct_planes_t *planes,
                                const uint8_t *weights, const uint8_t *radii, uint32_t radius, int32_t *scratch,
                                uint32_t scratch_len) {
    if (info == NULL || planes == NULL || weights == NULL || scratch == NULL || info->blocks_w == 0u ||
        radius > JPEG_DCT_MAX_RADIUS) {
        return JPEG_DCT_ERR_ARG;
    }
    if (!planes_fit(info, planes)) {
        return JPEG_DCT_ERR_SPACE;
    }
    const uint32_t bw = info->blocks_w, bh = info->blocks_h, cw = bw / 2u;
    if (scratch_len < (bw + 1u) * (bh + 1u)) {
        return JPEG_DCT_ERR_SPACE;
    }
    if (radii != NULL) {
        for (uint32_t i = 0u; i < bw * bh; ++i) {
            if (radii[i] > JPEG_DCT_MAX_RADIUS) {
                return JPEG_DCT_ERR_ARG;
            }
        }
    }
    /* Every mean comes from the unblurred DCs: blocks are only written after their plane's table is built. */
    dc_integral(planes->y, bw, bh, scratch);
    for (uint32_t y = 0u; y < bh; ++y) {
        for (uint32_t x = 0u; x < bw; ++x) {
            const uint32_t i = y * bw + x;
            if (weights[i] == 0u) {
                continue;
            }
            const uint32_t r = radii != NULL ? radii[i] : radius;
            blur_block(planes->y + 64u * i, dc_box_mean(scratch, bw, bh, x, y, r, r), weights[i]);
        }
    }
    int16_t *const chroma[2] = {planes->cb, planes->cr};
    for (uint32_t c = 0u; c < 2u; ++c) {
        dc_integral(chroma[c], cw, bh, scratch);
        for (uint32_t y = 0u; y < bh; ++y) {
            for (uint32_t x = 0u; x < cw; ++x) {
                const uint32_t i0 = y * bw + 2u * x, i1 = i0 + 1u;
                const uint8_t w = weights[i0] > weights[i1] ? weights[i0] : weights[i1];
                if (w == 0u) {
                    continue;
                }
                uint32_t r = radius;
                if (radii != NULL) {
                    r = radii[i0] > radii[i1] ? radii[i0] : radii[i1];
                }
                blur_block(chroma[c] + 64u * (y * cw + x), dc_box_mean(scratch, cw, bh, x, y, (r + 1u) / 2u, r), w);
            }
        }
    }
    return JPEG_DCT_OK;
}
