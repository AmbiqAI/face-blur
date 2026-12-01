#include "camera_jit.h"

#include <stddef.h>

/* floor(a / b) for b > 0. */
static int32_t floor_div(int32_t a, int32_t b) {
    int32_t q = a / b;
    if ((a % b) != 0 && a < 0) {
        --q;
    }
    return q;
}

void camera_jit_init(camera_jit_t *jit, uint32_t slack_min, uint32_t slack_max, uint32_t max_gap) {
    if (jit == NULL) {
        return;
    }
    *jit = (camera_jit_t){0};
    jit->slack_min = slack_min;
    jit->slack_max = slack_max < slack_min ? slack_min : slack_max;
    jit->max_gap = max_gap;
    jit->slack = slack_min;
}

/* Fit the completion intervals to multiples of `period`; returns the number of distinct multiples, 0 on a misfit. */
static uint32_t camera_jit_fit(const uint32_t *done, uint32_t count, uint32_t period) {
    uint32_t seen_min = UINT32_MAX;
    uint32_t seen_max = 0u;
    for (uint32_t i = 1u; i < count; ++i) {
        const uint32_t d = done[i] - done[i - 1u];
        const uint32_t m = (d + period / 2u) / period;
        const uint32_t near = m * period;
        const uint32_t err = d > near ? d - near : near - d;
        if (m == 0u || err > period / 8u) {
            return 0u;
        }
        seen_min = m < seen_min ? m : seen_min;
        seen_max = m > seen_max ? m : seen_max;
    }
    return seen_min == seen_max ? 1u : 2u;
}

bool camera_jit_calibrate(camera_jit_t *jit, const uint32_t *done, const uint32_t *armed, uint32_t count,
                          uint32_t min_frame, uint32_t max_frame) {
    if (jit == NULL) {
        return false;
    }
    jit->frame_cycles = 0u;
    jit->frame_end_valid = false;
    if (done == NULL || armed == NULL || count < 4u || min_frame == 0u || max_frame < min_frame ||
        max_frame > (UINT32_C(1) << 26)) {
        return false;
    }
    uint32_t d_min = UINT32_MAX;
    for (uint32_t i = 1u; i < count; ++i) {
        const uint32_t d = done[i] - done[i - 1u];
        const uint32_t a = armed[i] - done[i - 1u];
        if (d == 0u || d > 8u * max_frame || a >= d) {
            return false;
        }
        d_min = d < d_min ? d : d_min;
    }
    /* The largest period that fits every interval, from at least two different multiples (else ambiguous). */
    uint32_t period = 0u;
    for (uint32_t k = 1u; k <= 4u && d_min / k >= min_frame; ++k) {
        const uint32_t candidate = d_min / k;
        if (candidate <= max_frame && camera_jit_fit(done, count, candidate) == 2u) {
            period = candidate;
            break;
        }
    }
    if (period == 0u) {
        return false;
    }
    uint64_t sum_d = 0u;
    uint32_t sum_m = 0u;
    for (uint32_t i = 1u; i < count; ++i) {
        const uint32_t d = done[i] - done[i - 1u];
        sum_d += d;
        sum_m += (d + period / 2u) / period;
    }
    period = (uint32_t)(sum_d / sum_m);
    if (period < min_frame || period > max_frame) {
        return false;
    }
    /*
     * A capture armed `a` after a frame end catches the frame ending m periods later, so the
     * blanking before a frame starts (the arm window's opening) lies in (a - (m - 1)T, a - (m - 2)T].
     */
    int64_t lo = INT64_MIN;
    int64_t hi = INT64_MAX;
    for (uint32_t i = 1u; i < count; ++i) {
        const uint32_t d = done[i] - done[i - 1u];
        const int64_t m = (int64_t)((d + period / 2u) / period);
        const int64_t a = (int64_t)(armed[i] - done[i - 1u]);
        const int64_t l = a - (m - 1) * (int64_t)period;
        const int64_t h = a - (m - 2) * (int64_t)period;
        lo = l > lo ? l : lo;
        hi = h < hi ? h : hi;
    }
    if (hi < 0 || lo > hi + (int64_t)(period / 8u)) {
        return false;
    }
    const uint64_t open = (uint64_t)hi + period / 16u;
    if (open >= period) {
        return false;
    }
    jit->frame_cycles = period;
    jit->open_offset = (uint32_t)open;
    jit->frame_end = done[count - 1u];
    jit->frame_end_valid = true;
    return true;
}

void camera_jit_note_frame_end(camera_jit_t *jit, uint32_t seen) {
    if (jit == NULL || jit->frame_cycles == 0u) {
        return;
    }
    const int32_t period = (int32_t)jit->frame_cycles;
    const int32_t delta = (int32_t)(seen - jit->frame_end);
    if (!jit->frame_end_valid || delta > 64 * period || delta < -64 * period) {
        jit->frame_end = seen;
        jit->frame_end_valid = true;
        return;
    }
    const int32_t n = floor_div(delta, period);
    const int32_t r = delta - n * period; /* 0 <= r < period */
    const uint32_t grid = jit->frame_end + (uint32_t)(n * period);
    /*
     * A completion is seen at or after the true frame end, often several ms after (it is only checked between
     * other work), so a residual is mostly that delay. Just short of a full period means the phase is a little
     * late: move it back at once. Small residuals let the phase creep later, to follow a slightly long period
     * estimate; large ones are late checks and are ignored.
     */
    if (r >= period - period / 8) {
        jit->frame_end = seen;
    } else if (r <= period / 4) {
        jit->frame_end = grid + (uint32_t)(r / 16);
    } else {
        jit->frame_end = grid;
    }
}

void camera_jit_reset_phase(camera_jit_t *jit) {
    if (jit != NULL) {
        jit->frame_end_valid = false;
    }
}

void camera_jit_note_read(camera_jit_t *jit, uint32_t cycles) {
    if (jit == NULL || cycles == 0u || cycles > jit->max_gap) {
        return;
    }
    jit->read = jit->read == 0u ? cycles : jit->read + (uint32_t)((int32_t)(cycles - jit->read) / 8);
}

void camera_jit_note_request(camera_jit_t *jit, uint32_t now, bool ready) {
    if (jit == NULL) {
        return;
    }
    if (jit->request_valid) {
        const uint32_t gap = now - jit->request;
        if (gap == 0u || gap > jit->max_gap) {
            jit->period = 0u;
        } else {
            jit->period = jit->period == 0u ? gap : jit->period + (uint32_t)((int32_t)(gap - jit->period) / 8);
        }
    }
    const bool timed = jit->request_valid && jit->period != 0u && jit->frame_cycles != 0u && !jit->disabled;
    jit->request = now;
    jit->request_valid = true;
    if (!timed) {
        return;
    }
    if (ready) {
        ++jit->hits;
        if (jit->miss_score > 0u) {
            --jit->miss_score;
        }
        if (jit->slack > jit->slack_min) {
            const uint32_t step = (jit->slack - jit->slack_min) / 32u;
            jit->slack -= step == 0u ? 1u : step;
        }
        return;
    }
    ++jit->misses;
    const uint32_t step = (jit->slack_max - jit->slack_min) / 4u;
    jit->slack += step == 0u ? 1u : step;
    if (jit->slack > jit->slack_max) {
        jit->slack = jit->slack_max;
    }
    jit->miss_score += CAMERA_JIT_MISS_COST;
    if (jit->miss_score > CAMERA_JIT_MISS_LIMIT) {
        jit->disabled = true;
    }
}

void camera_jit_reset_requests(camera_jit_t *jit) {
    if (jit != NULL) {
        jit->request_valid = false;
        jit->period = 0u;
    }
}

bool camera_jit_arm_due(const camera_jit_t *jit, uint32_t now, bool frame_waiting) {
    if (jit == NULL || jit->disabled || jit->frame_cycles == 0u || !jit->frame_end_valid || !jit->request_valid ||
        jit->period == 0u || jit->read == 0u) {
        return true;
    }
    /* A waiting frame serves the next request (even one due now), so time the capture for the one after. */
    const uint32_t deadline = jit->request + jit->period * (frame_waiting ? 2u : 1u);
    if ((int32_t)(deadline - now) <= 0) {
        return true;
    }
    const int32_t period = (int32_t)jit->frame_cycles;
    const uint32_t target = deadline - jit->slack - jit->read;
    const int32_t n = floor_div((int32_t)(target - jit->frame_end), period);
    const uint32_t frame_end = jit->frame_end + (uint32_t)(n * period);
    const uint32_t open = frame_end - 2u * jit->frame_cycles + jit->open_offset;
    return (int32_t)(now - open) >= 0;
}
