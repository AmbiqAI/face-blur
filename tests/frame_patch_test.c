/* frame_input_patch_i8 must reproduce frame_to_input_i8's RGB input exactly, patch by patch. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "frame_resample.h"

static int g_failures, g_checks;
#define CHECK(cond)                                                           \
    do {                                                                      \
        ++g_checks;                                                           \
        if (!(cond)) {                                                        \
            fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                     \
        }                                                                     \
    } while (0)

enum { W = 320, H = 240 };

static int compare(const uint16_t *frame, const int8_t *lut, uint32_t size, uint32_t k) {
    static int8_t full[512 * 512 * 3];
    static frame_input_map_t map;
    int8_t patch[64 * 64 * 3];
    if (frame_to_input_i8(frame, W, H, (uint16_t)size, 3, lut, full, sizeof(full)) != 0 ||
        frame_input_map_init(&map, frame, W, H, (uint16_t)size, lut) != 0) {
        return -1;
    }
    int bad = 0;
    for (uint32_t py = 0; py < size / k; ++py) {
        for (uint32_t px = 0; px < size / k; ++px) {
            if (frame_input_patch_i8(&map, py, px, k, k, patch) != 0) {
                return -1;
            }
            for (uint32_t r = 0; r < k; ++r) {
                bad += memcmp(patch + r * k * 3, full + ((py * k + r) * size + px * k) * 3, k * 3) != 0;
            }
        }
    }
    return bad;
}

int main(void) {
    static uint16_t frame[W * H];
    int8_t lut[256];
    srand(7);
    for (int i = 0; i < W * H; ++i) {
        frame[i] = (uint16_t)(rand() & 0xFFFF);
    }
    for (int v = 0; v < 256; ++v) {
        lut[v] = (int8_t)(v - 128 + (v % 7));
    }
    CHECK(compare(frame, lut, 256, 8) == 0);
    CHECK(compare(frame, lut, 192, 8) == 0);
    CHECK(compare(frame, lut, 128, 4) == 0);
    CHECK(compare(frame, lut, 512, 16) == 0);
    CHECK(compare(frame, lut, 64, 64) == 0);

    frame_input_map_t map;
    int8_t patch[8 * 8 * 3];
    CHECK(frame_input_map_init(NULL, frame, W, H, 256, lut) == -1);
    CHECK(frame_input_map_init(&map, NULL, W, H, 256, lut) == -1);
    CHECK(frame_input_map_init(&map, frame, W, H, 256, NULL) == -1);
    CHECK(frame_input_map_init(&map, frame, 0, H, 256, lut) == -1);
    CHECK(frame_input_map_init(&map, frame, W, H, 0, lut) == -1);
    CHECK(frame_input_map_init(&map, frame, W, H, 513, lut) == -1);
    CHECK(frame_input_map_init(&map, frame, W, H, 256, lut) == 0);
    CHECK(frame_input_patch_i8(&map, 31, 31, 8, 8, patch) == 0);
    CHECK(frame_input_patch_i8(&map, 32, 0, 8, 8, patch) == -1);
    CHECK(frame_input_patch_i8(&map, 0, 32, 8, 8, patch) == -1);
    CHECK(frame_input_patch_i8(&map, 0, 0, 0, 8, patch) == -1);
    CHECK(frame_input_patch_i8(&map, 0, 0, 8, 0, patch) == -1);
    CHECK(frame_input_patch_i8(&map, 0, 0, 8, 8, NULL) == -1);
    CHECK(frame_input_patch_i8(NULL, 0, 0, 8, 8, patch) == -1);
    printf("frame_patch_test: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures != 0;
}
