#include "preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "JPEGDEC.h"
#include "frame_resample.h"
#include "nsx_mem.h"

namespace {

constexpr uint32_t kDecodeMaxWidth = 320u;
constexpr uint32_t kDecodeMaxHeight = 256u;
static NSX_MEM_SRAM_BSS uint16_t g_decode[kDecodeMaxWidth * kDecodeMaxHeight] __attribute__((aligned(32)));

static JPEGDEC g_jpeg;
static uint32_t g_decode_w = 0u;
static uint32_t g_decode_h = 0u;
static void (*g_background_hook)(void) = nullptr;

static int draw_block(JPEGDRAW *draw) {
    if (g_background_hook != nullptr) {
        g_background_hook();
    }
    const uint16_t *source = draw->pPixels;
    for (int row = 0; row < draw->iHeight; ++row) {
        const int y = draw->y + row;
        if (y < 0 || y >= static_cast<int>(g_decode_h) || draw->x < 0) {
            continue;
        }
        const int width = std::min<int>(draw->iWidthUsed, static_cast<int>(g_decode_w) - draw->x);
        if (width > 0) {
            std::memcpy(g_decode + static_cast<uint32_t>(y) * g_decode_w + static_cast<uint32_t>(draw->x),
                        source + row * draw->iWidth, static_cast<size_t>(width) * sizeof(uint16_t));
        }
    }
    return 1;
}

}  // namespace

void preprocess_set_background_hook(void (*hook)(void)) {
    g_background_hook = hook;
}

bool preprocess_build_lut_i8(const ModelInput &input, const InputNormalization &normalization,
                             int8_t *lut) {
    if (lut == nullptr || input.dtype != NSXV_DTYPE_INT8 || !(input.scale > 0.0f)) {
        return false;
    }
    for (uint32_t v = 0u; v < 256u; ++v) {
        const float real = static_cast<float>(v) * normalization.scale + normalization.offset;
        const int32_t q = static_cast<int32_t>(std::lround(real / input.scale)) + input.zero_point;
        lut[v] = static_cast<int8_t>(std::clamp<int32_t>(q, -128, 127));
    }
    return true;
}

bool preprocess_jpeg_to_frame(const uint8_t *jpeg, uint32_t jpeg_bytes, uint16_t *frame, uint16_t frame_w,
                              uint16_t frame_h) {
    if (jpeg == nullptr || jpeg_bytes < 4u || frame == nullptr || frame_w == 0u || frame_h == 0u ||
        frame_w > kDecodeMaxWidth || frame_h > kDecodeMaxHeight) {
        return false;
    }
    if (g_jpeg.openRAM(const_cast<uint8_t *>(jpeg), static_cast<int>(jpeg_bytes), draw_block) == 0) {
        return false;
    }
    const uint32_t jpeg_w = static_cast<uint32_t>(g_jpeg.getWidth());
    const uint32_t jpeg_h = static_cast<uint32_t>(g_jpeg.getHeight());
    if (jpeg_w == 0u || jpeg_h == 0u || jpeg_w > kDecodeMaxWidth || jpeg_h > kDecodeMaxHeight) {
        g_jpeg.close();
        return false;
    }
    uint32_t region_w = jpeg_w;
    uint32_t region_h = jpeg_w * frame_h / frame_w;
    if (region_h > jpeg_h) {
        region_h = jpeg_h;
        region_w = jpeg_h * frame_w / frame_h;
    }
    g_decode_w = jpeg_w;
    g_decode_h = jpeg_h;
    g_jpeg.setPixelType(RGB565_LITTLE_ENDIAN);
    const int decoded = g_jpeg.decode(0, 0, 0);
    g_jpeg.close();
    if (decoded == 0 || region_w == 0u || region_h == 0u) {
        return false;
    }
    return frame_resample_rgb565(g_decode, static_cast<uint16_t>(jpeg_w), static_cast<uint16_t>(jpeg_h),
                                 static_cast<uint16_t>(jpeg_w), static_cast<uint16_t>((jpeg_w - region_w) / 2u),
                                 static_cast<uint16_t>((jpeg_h - region_h) / 2u), static_cast<uint16_t>(region_w),
                                 static_cast<uint16_t>(region_h), frame, frame_w, frame_h) == 0;
}
