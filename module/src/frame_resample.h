#pragma once
/*
 * Integer resampling shared by the face-blur pipeline and its Python
 * reference (tools/face_pipeline_ref.py): nearest-neighbour with floor
 * mapping, RGB565 little-endian pixels.
 */
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * dst[oy][ox] = src[win_y + oy * win_h / dst_h][win_x + ox * win_w / dst_w].
 * src_stride is in pixels. Returns 0, or -1 when the window is empty or does
 * not fit the source (src_w x src_h) or the destination is empty.
 */
int frame_resample_rgb565(const uint16_t *src, uint16_t src_w, uint16_t src_h, uint16_t src_stride,
                          uint16_t win_x, uint16_t win_y, uint16_t win_w, uint16_t win_h,
                          uint16_t *dst, uint16_t dst_w, uint16_t dst_h);

/* v * 255 / 31 and v * 255 / 63 (the JPEG preprocessor's expansion), tabulated. */
extern const uint8_t frame_expand5[32];
extern const uint8_t frame_expand6[64];

/* Expands a 5/6/5 pixel to 8-bit channels exactly as the JPEG preprocessor does. */
static inline void frame_rgb565_to_rgb888(uint16_t p, uint8_t *rgb) {
    rgb[0] = frame_expand5[(p >> 11) & 0x1Fu];
    rgb[1] = frame_expand6[(p >> 5) & 0x3Fu];
    rgb[2] = frame_expand5[p & 0x1Fu];
}

/*
 * Builds the model input from the whole frame_w x frame_h frame stretched to
 * size x size (nearest, floor mapping per axis: src x = ox * frame_w / size,
 * src y = oy * frame_h / size), RGB (channels 3) or BT.601 luma (channels 1,
 * (77R+150G+29B+128)>>8), each 8-bit value mapped through lut[256].
 * Returns 0 or -1 on bad arguments.
 */
int frame_to_input_i8(const uint16_t *frame, uint16_t frame_w, uint16_t frame_h, uint16_t size, uint8_t channels,
                      const int8_t *lut, int8_t *out, uint32_t out_bytes);

/*
 * Patches of the RGB model input without building it: frame_input_patch_i8() writes rows
 * [py * kh, py * kh + kh) x columns [px * kw, px * kw + kw) of exactly what frame_to_input_i8()
 * would produce for (frame, size, 3 channels, lut), row-major, kh rows of kw * 3 bytes.
 */
#define FRAME_INPUT_MAX_SIZE 512u
typedef struct {
    const uint16_t *frame;
    uint16_t frame_w;
    uint16_t frame_h;
    uint16_t size;
    uint16_t col[FRAME_INPUT_MAX_SIZE]; /* source column per input column */
    int8_t lut_r[32];                   /* lut[] composed with the 5/6/5 expansion */
    int8_t lut_g[64];
    int8_t lut_b[32];
} frame_input_map_t;

int frame_input_map_init(frame_input_map_t *m, const uint16_t *frame, uint16_t frame_w, uint16_t frame_h,
                         uint16_t size, const int8_t *lut);
int frame_input_patch_i8(const frame_input_map_t *m, uint32_t py, uint32_t px, uint32_t kh, uint32_t kw,
                         int8_t *dst);

#ifdef __cplusplus
}
#endif
