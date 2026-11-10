#pragma once
/* Types and limits shared by the face-blur pipeline (no host protocol). */
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NSXV_INPUT_MAX_DIM 256u
#define NSXV_OUTPUT_MAX_COUNT 8u
#define NSXV_OUTPUT_MAX_RANK 4u
/* Upper bound for a QVGA JPEG from the Arducam Mega (worst-case scenes). */
#define NSXV_JPEG_MAX_BYTES (96u * 1024u)
#define NSXV_FACE_FRAME_WIDTH 320u
#define NSXV_FACE_FRAME_HEIGHT 240u
#define NSXV_FACE_FRAME_BYTES (NSXV_FACE_FRAME_WIDTH * NSXV_FACE_FRAME_HEIGHT * 2u)
#define NSXV_FACE_MAX_FACES 8u

typedef enum {
    NSXV_CAMERA_TRANSPORT_UNKNOWN = 0,
    NSXV_CAMERA_TRANSPORT_IOM0_GPIO = 1,
    NSXV_CAMERA_TRANSPORT_MSPI3 = 2,
    NSXV_CAMERA_TRANSPORT_IOM0_DMA = 3,
} nsxv_camera_transport_t;

typedef enum {
    NSXV_DTYPE_INT8 = 1,
    NSXV_DTYPE_UINT8 = 2,
    NSXV_DTYPE_FLOAT32 = 3,
    NSXV_DTYPE_INT32 = 4,
} nsxv_dtype_t;

#define NSXV_FACE_BLUR_GAUSSIAN 0u
#define NSXV_FACE_BLUR_GAUSSIAN_REFERENCE 1u
#define NSXV_FACE_BLUR_PIXELATE 2u
#define NSXV_FACE_FALLBACK_FULL_BLUR 0u /* face model unavailable: blur the whole frame */
#define NSXV_FACE_FALLBACK_DROP 1u      /* face model unavailable: emit nothing */

typedef struct __attribute__((packed)) {
    uint8_t enable;
    uint8_t blur_mode;      /* NSXV_FACE_BLUR_* */
    uint8_t fallback;       /* NSXV_FACE_FALLBACK_* */
    uint8_t conservative;   /* 1: threshold halved and mask dilation + 4 px */
    float score_threshold;  /* (0, 1) */
    float nms_threshold;    /* (0, 1]; unused by segmenters */
    uint8_t margin_pct;     /* 0..200; unused by segmenters */
    uint8_t strength;       /* sigma = longer side of the blurred region * strength / 256 */
    uint8_t max_faces;      /* 1..NSXV_FACE_MAX_FACES */
    uint8_t sigma_max;      /* sigma cap in pixels (0 = none) */
    uint8_t sigma_min_q4;   /* sigma floor, Q4 */
    uint8_t reserved[3];    /* [0]: face mask dilation in frame pixels (0..64); [1..2] zero */
} nsxv_face_blur_config_t;

#define NSXV_FACE_FLAG_SANITIZED 0x01u
#define NSXV_FACE_FLAG_FALLBACK 0x02u
#define NSXV_FACE_FLAG_INFERENCE_FAILED 0x04u
#define NSXV_FACE_FLAG_DECODE_FAILED 0x08u
#define NSXV_FACE_FLAG_DROPPED 0x10u
#define NSXV_FACE_FLAG_BLUR_FAILED 0x20u

#ifdef __cplusplus
}
#endif
