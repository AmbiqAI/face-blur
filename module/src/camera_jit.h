/*
 * Just-in-time camera trigger: when to arm a one-frame capture so that it is
 * read and ready shortly before the consumer asks for its next frame.
 *
 * The sensor streams on its own clock; an armed capture records the first
 * whole frame that starts after the arm. Frame ends therefore fall on a grid
 * (period T, phase tracked from the observed capture completions), and the
 * capture that ends at grid point E must be armed after the previous frame
 * has started (E - 2T + open_offset) and before its own frame starts.
 *
 * All times are DWT cycle counts; differences are taken modulo 2^32, so no
 * interval used here may exceed 2^31 cycles.
 */
#ifndef CAMERA_JIT_H
#define CAMERA_JIT_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Late frames add CAMERA_JIT_MISS_COST to a score that on-time frames drain by one; past the limit (a sustained
 * miss rate above about one in nine) the trigger gives up and capture is continuous. */
#define CAMERA_JIT_MISS_COST 8u
#define CAMERA_JIT_MISS_LIMIT 32u

typedef struct {
    /* Configuration (camera_jit_init). */
    uint32_t slack_min;      /* margin between the frame being ready and the request */
    uint32_t slack_max;
    uint32_t max_gap;        /* longer request gaps reset the request period */
    /* Sensor timing (camera_jit_calibrate, then tracked). */
    uint32_t frame_cycles;   /* sensor frame period; 0: unknown */
    uint32_t open_offset;    /* arm this long after a frame end to catch the frame after next */
    uint32_t frame_end;      /* a recent sensor frame end */
    bool frame_end_valid;
    /* Consumer and read timing. */
    uint32_t request;        /* last request */
    bool request_valid;
    uint32_t period;         /* request period; 0: unknown */
    uint32_t read;           /* capture seen complete -> frame read; 0: unknown */
    uint32_t slack;
    /* Outcome. */
    uint32_t hits;
    uint32_t misses;
    uint32_t miss_score;
    bool disabled;           /* gave up: capture continuously */
} camera_jit_t;

void camera_jit_init(camera_jit_t *jit, uint32_t slack_min, uint32_t slack_max, uint32_t max_gap);

/*
 * Derive the sensor period and the arm window from back-to-back captures:
 * done[i] is when capture i was seen complete, armed[i] when it was armed
 * (armed[i] after done[i - 1]). The arm delays must span more than one frame
 * period so that the completions are not all the same multiple of it.
 * Returns false (period unknown, so capture stays continuous) when the
 * completions do not fit one period in [min_frame, max_frame].
 */
bool camera_jit_calibrate(camera_jit_t *jit, const uint32_t *done, const uint32_t *armed, uint32_t count,
                          uint32_t min_frame, uint32_t max_frame);

/* A capture was seen complete at `seen` (at or after the true frame end). */
void camera_jit_note_frame_end(camera_jit_t *jit, uint32_t seen);

/* Forget the sensor phase (sensor reset or restarted stream). */
void camera_jit_reset_phase(camera_jit_t *jit);

/* Time from a capture being seen complete to its frame being read. */
void camera_jit_note_read(camera_jit_t *jit, uint32_t cycles);

/* The consumer asked for a frame at `now`; `ready` if a new frame was waiting. */
void camera_jit_note_request(camera_jit_t *jit, uint32_t now, bool ready);

/* Forget the request timing (stream stopped or restarted). */
void camera_jit_reset_requests(camera_jit_t *jit);

/*
 * Whether to arm the next capture at `now`; true whenever the timing is not known. With a frame already
 * waiting for the next request, the capture is timed for the request after it.
 */
bool camera_jit_arm_due(const camera_jit_t *jit, uint32_t now, bool frame_waiting);

#ifdef __cplusplus
}
#endif

#endif
