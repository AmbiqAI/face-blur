#pragma once
/*
 * Baseline JPEG in the DCT domain: entropy decode to quantized coefficients,
 * coefficient-domain blur, and entropy re-encode, with no IDCT or colour
 * conversion. Plain C, no allocation; shared by the firmware and the host
 * training pipeline (ctypes), so both see the same coefficients.
 *
 * Supported streams (what the OV5640 emits): SOF0, 8-bit, three components,
 * Y sampled 2x1 and Cb/Cr 1x1 (4:2:2), one interleaved scan with Ss=0,
 * Se=63, Ah=Al=0, no restart interval, width a multiple of 16 and height a
 * multiple of 8. Anything else is rejected, never partially decoded.
 *
 * Coefficient planes hold one 64-entry block per 8x8 block in natural
 * (row-major) order, blocks in raster order: luma blocks_w x blocks_h,
 * chroma (blocks_w / 2) x blocks_h.
 */
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    JPEG_DCT_OK = 0,
    JPEG_DCT_ERR_ARG = 1,         /* NULL pointer, zero length or too-small buffer */
    JPEG_DCT_ERR_MARKER = 2,      /* missing SOI/SOS/EOI or a marker inside the scan */
    JPEG_DCT_ERR_UNSUPPORTED = 3, /* progressive, restart interval, other sampling or size */
    JPEG_DCT_ERR_TABLE = 4,       /* malformed or missing quantization/Huffman table */
    JPEG_DCT_ERR_HUFFMAN = 5,     /* invalid code or coefficient run */
    JPEG_DCT_ERR_TRUNCATED = 6,   /* entropy data ended before the last block */
    JPEG_DCT_ERR_RANGE = 7,       /* coefficient outside the baseline range */
    JPEG_DCT_ERR_SPACE = 8,       /* output buffer or plane capacity too small */
} jpeg_dct_status_t;

#define JPEG_DCT_MAX_COEF 2047

typedef struct {
    uint8_t bits[17]; /* bits[l] = number of codes of length l, l = 1..16 */
    uint8_t vals[256];
    uint16_t count;
} jpeg_dct_huff_spec_t;

typedef struct {
    uint16_t width, height;
    uint16_t blocks_w, blocks_h; /* luma blocks */
    uint8_t qt[2][64];           /* natural order */
    uint8_t comp_qt[3], comp_dc[3], comp_ac[3];
    jpeg_dct_huff_spec_t dc[2], ac[2];
    const uint8_t *header; /* SOI .. end of the SOS segment, reused verbatim when re-encoding */
    uint32_t header_len;
    const uint8_t *scan; /* entropy-coded data, up to (not including) EOI */
    uint32_t scan_len;
} jpeg_dct_info_t;

typedef struct {
    int16_t *y, *cb, *cr;
    uint32_t y_capacity; /* blocks each plane can hold */
    uint32_t c_capacity;
    /* Optional: the decoder records where each MCU's entropy data starts (bits into the unstuffed scan),
     * plus the end of the last one, so the encoder can copy unchanged MCUs. NULL = not recorded. */
    uint32_t *mcu_bits;
    uint32_t mcu_capacity; /* entries; needs MCUs + 1 */
    /* Optional: the decoder also writes the model input (the layout of jpeg_dct_to_input_i8 with an
     * identity lut, i.e. coefficients clamped to int8) as it goes. NULL = not written. */
    int8_t *input;
    uint32_t input_len;
} jpeg_dct_planes_t;

typedef struct {
    uint8_t look_len[512]; /* 9-bit lookahead: code length, 0 if longer */
    uint8_t look_sym[512];
    int32_t maxcode[18];
    int32_t valoff[17];
    uint8_t vals[256];
} jpeg_dct_hdec_t;

/* AC lookahead entries for the next 10 bits: how many bits to consume and what they decode to. */
#define JPEG_DCT_FAST_BITS 10u
typedef struct {
    jpeg_dct_hdec_t dc[2], ac[2];
    uint32_t ac_fast[2][1u << JPEG_DCT_FAST_BITS];
} jpeg_dct_decoder_t;

typedef struct {
    uint16_t code[256];
    uint8_t size[256]; /* 0 = symbol not in the table */
} jpeg_dct_henc_t;

typedef struct {
    jpeg_dct_henc_t dc[2], ac[2];
} jpeg_dct_encoder_t;

jpeg_dct_status_t jpeg_dct_parse(const uint8_t *jpeg, uint32_t len, jpeg_dct_info_t *info);
jpeg_dct_status_t jpeg_dct_decode(const jpeg_dct_info_t *info, jpeg_dct_decoder_t *dec,
                                  const jpeg_dct_planes_t *planes);
/*
 * Writes info's header and the planes' entropy data into out. dirty (one byte per MCU, raster order;
 * NULL = every MCU) marks MCUs whose coefficients may differ from info's scan: the others are copied
 * bit for bit from the scan, which needs planes->mcu_bits from decoding that same scan. The output is
 * byte-identical to a full re-encode as long as every changed MCU is marked.
 */
jpeg_dct_status_t jpeg_dct_encode(const jpeg_dct_info_t *info, jpeg_dct_encoder_t *enc,
                                  const jpeg_dct_planes_t *planes, const uint8_t *dirty, uint8_t *out,
                                  uint32_t cap, uint32_t *out_len);

/*
 * Model input, NHWC blocks_h x blocks_w x JPEG_DCT_INPUT_CHANNELS int8:
 * the 64 luma coefficients (natural order) followed by the Cb and Cr DC of
 * the chroma block covering it, each mapped through lut[clamp(q) + 128].
 */
#define JPEG_DCT_INPUT_CHANNELS 66u
jpeg_dct_status_t jpeg_dct_to_input_i8(const jpeg_dct_info_t *info, const jpeg_dct_planes_t *planes,
                                       const int8_t lut[256], int8_t *out, uint32_t out_len);

/*
 * Blur by weight, one byte per luma block (0 = untouched, 255 = full):
 * AC scaled by (255 - w) / 255 and DC blended with the mean DC of the
 * (2r+1)^2 blocks around it (clipped at the frame edge) by w / 255, so
 * w = 255 leaves a DC-only block smoothed over its neighbours. r is
 * radii[i] per luma block, or `radius` everywhere when radii is NULL, at
 * most JPEG_DCT_MAX_RADIUS. A chroma block (two luma blocks wide) takes the
 * larger weight and radius of its two luma blocks, horizontally halved.
 * scratch holds (blocks_w + 1) * (blocks_h + 1) int32 values.
 */
#define JPEG_DCT_MAX_RADIUS 16u
jpeg_dct_status_t jpeg_dct_blur(const jpeg_dct_info_t *info, const jpeg_dct_planes_t *planes,
                                const uint8_t *weights, const uint8_t *radii, uint32_t radius, int32_t *scratch,
                                uint32_t scratch_len);

#ifdef __cplusplus
}
#endif
