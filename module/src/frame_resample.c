#include "frame_resample.h"

#include <stddef.h>

const uint8_t frame_expand5[32] = {
    0, 8, 16, 24, 32, 41, 49, 57, 65, 74, 82, 90, 98, 106, 115, 123,
    131, 139, 148, 156, 164, 172, 180, 189, 197, 205, 213, 222, 230, 238, 246, 255};
const uint8_t frame_expand6[64] = {
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 85,
    89, 93, 97, 101, 105, 109, 113, 117, 121, 125, 129, 133, 137, 141, 145, 149, 153, 157, 161,
    165, 170, 174, 178, 182, 186, 190, 194, 198, 202, 206, 210, 214, 218, 222, 226, 230, 234,
    238, 242, 246, 250, 255};

int frame_resample_rgb565(const uint16_t *src, uint16_t src_w, uint16_t src_h, uint16_t src_stride,
                          uint16_t win_x, uint16_t win_y, uint16_t win_w, uint16_t win_h,
                          uint16_t *dst, uint16_t dst_w, uint16_t dst_h) {
    if (src == NULL || dst == NULL || win_w == 0u || win_h == 0u || dst_w == 0u || dst_h == 0u ||
        src_stride < src_w || (uint32_t)win_x + win_w > src_w || (uint32_t)win_y + win_h > src_h) {
        return -1;
    }
    for (uint32_t oy = 0u; oy < dst_h; ++oy) {
        const uint32_t sy = win_y + (oy * win_h) / dst_h;
        const uint16_t *row = src + sy * src_stride + win_x;
        uint16_t *out = dst + oy * dst_w;
        for (uint32_t ox = 0u; ox < dst_w; ++ox) {
            out[ox] = row[(ox * win_w) / dst_w];
        }
    }
    return 0;
}

int frame_to_input_i8(const uint16_t *frame, uint16_t frame_w, uint16_t frame_h, uint16_t size, uint8_t channels,
                      const int8_t *lut, int8_t *out, uint32_t out_bytes) {
    if (frame == NULL || lut == NULL || out == NULL || frame_w == 0u || frame_h == 0u || size == 0u ||
        size > 512u || (channels != 1u && channels != 3u) || out_bytes < (uint32_t)size * size * channels) {
        return -1;
    }
    uint16_t col[512];
    for (uint32_t ox = 0u; ox < size; ++ox) {
        col[ox] = (uint16_t)((ox * frame_w) / size);
    }
    uint32_t o = 0u;
    for (uint32_t oy = 0u; oy < size; ++oy) {
        const uint16_t *row = frame + ((oy * frame_h) / size) * frame_w;
        for (uint32_t ox = 0u; ox < size; ++ox) {
            uint8_t rgb[3];
            frame_rgb565_to_rgb888(row[col[ox]], rgb);
            if (channels == 3u) {
                out[o++] = lut[rgb[0]];
                out[o++] = lut[rgb[1]];
                out[o++] = lut[rgb[2]];
            } else {
                const uint32_t y = (77u * rgb[0] + 150u * rgb[1] + 29u * rgb[2] + 128u) >> 8;
                out[o++] = lut[y];
            }
        }
    }
    return 0;
}
