#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*camera_port_idle_cb_t)(void);

/*
 * Invoked with (bytes_ready, total_bytes) as frame bytes become valid in the
 * destination buffer. The final invocation always reports the full frame
 * size; the batch transport only makes that single call.
 */
typedef void (*camera_port_progress_cb_t)(
    uint32_t bytes_ready, uint32_t total_bytes);

uint32_t camera_port_init(void);
uint32_t camera_port_recover(void);
uint8_t camera_port_transport(void);
uint32_t camera_port_bus_hz(void);
uint32_t camera_port_transfer_errors(void);
uint8_t camera_port_init_stage(void);
uint8_t camera_port_mapping(void);
uint8_t camera_port_probe_value(void);
/*
 * Give the camera a chance to collect a finished capture and re-arm. Cheap
 * when there is nothing to do; call it from long-running work (inference,
 * decoding) so the camera is not left idle.
 */
void camera_port_service(void);
/* Drop captured-but-undelivered frames, e.g. before a stream (re)starts. */
void camera_port_discard(void);
/*
 * True when camera_port_capture_jpeg() would return a frame without
 * waiting; lets long-running work hand out frames at op boundaries.
 */
bool camera_port_frame_ready(void);
/*
 * Return the next QVGA JPEG frame. Frames arrive from the camera in batches
 * and are handed out paced at the capture rate. On success *frame_bytes
 * holds the actual compressed size (variable per scene).
 */
/* Age of the last delivered frame: from its estimated capture to its delivery, microseconds. */
uint32_t camera_port_last_frame_age_us(void);
/* Older frames dropped by newest-frame delivery since boot. */
uint32_t camera_port_stale_frames(void);
uint32_t camera_port_capture_jpeg(
    uint8_t *buffer,
    uint32_t capacity,
    uint32_t *frame_bytes,
    uint32_t *capture_us,
    uint32_t *transfer_us,
    camera_port_idle_cb_t idle_cb,
    camera_port_progress_cb_t progress_cb);

#ifdef __cplusplus
}
#endif
