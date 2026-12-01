/* Just-in-time camera trigger: calibration, phase tracking and a closed-loop run against a simulated sensor. */
#include "camera_jit.h"

#include <stdio.h>
#include <stdlib.h>

#define MS(x) ((uint32_t)((x) * 250000.0)) /* cycles at 250 MHz */

static int g_failures;
#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            ++g_failures;                                   \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);     \
            printf(__VA_ARGS__);                            \
            printf("\n");                                   \
        }                                                   \
    } while (0)

static uint32_t g_rng = 12345u;
static uint32_t rnd(uint32_t n) {
    g_rng = g_rng * 1103515245u + 12345u;
    return n == 0u ? 0u : (g_rng >> 8) % n;
}

/* A free-running sensor: frame k ends at phase + k * period; a frame starts `blank` after the previous end. */
typedef struct {
    uint32_t phase;
    uint32_t period;
    uint32_t blank;
} sensor_t;

/* End of the first frame that starts after `armed`. */
static uint32_t sensor_capture_end(sensor_t *s, uint32_t armed) {
    while ((int32_t)(armed - s->phase) > 4 * (int32_t)s->period) {
        s->phase += s->period;
    }
    const int32_t since = (int32_t)(armed - s->phase - s->blank);
    int32_t k = since / (int32_t)s->period;
    if (since < 0 && since % (int32_t)s->period != 0) {
        --k;
    }
    return s->phase + (uint32_t)((k + 2) * (int32_t)s->period);
}

static bool calibrate(camera_jit_t *jit, sensor_t *s, uint32_t start, uint32_t notice, uint32_t count) {
    uint32_t done[16];
    uint32_t armed[16];
    uint32_t t = start;
    for (uint32_t i = 0u; i < count; ++i) {
        armed[i] = t;
        done[i] = sensor_capture_end(s, t) + notice;
        t = done[i] + MS(2.0) * i;
    }
    return camera_jit_calibrate(jit, done, armed, count, MS(5.0), MS(100.0));
}

static void test_calibration(void) {
    camera_jit_t jit;
    const uint32_t starts[] = {0u, 0xFFF00000u, 0x7FFF0000u};
    for (uint32_t s_i = 0u; s_i < 3u; ++s_i) {
        sensor_t s = {starts[s_i] + MS(3.3), MS(16.9), MS(1.5)};
        camera_jit_init(&jit, MS(3.0), MS(20.0), MS(1000.0));
        CHECK(calibrate(&jit, &s, starts[s_i], MS(0.05), 16u), "calibration from %08x", starts[s_i]);
        const uint32_t err = jit.frame_cycles > s.period ? jit.frame_cycles - s.period : s.period - jit.frame_cycles;
        CHECK(err < s.period / 1000u, "period %u vs %u", jit.frame_cycles, s.period);
        CHECK(jit.open_offset >= s.blank && jit.open_offset < s.blank + s.period / 4u, "open offset %u (blank %u)",
              jit.open_offset, s.blank);
    }

    /* Every completion the same multiple: the period is ambiguous. */
    uint32_t done[6];
    uint32_t armed[6];
    for (uint32_t i = 0u; i < 6u; ++i) {
        done[i] = MS(33.8) * (i + 1u);
        armed[i] = i == 0u ? 0u : done[i - 1u] + MS(0.1);
    }
    camera_jit_init(&jit, MS(3.0), MS(20.0), MS(1000.0));
    CHECK(!camera_jit_calibrate(&jit, done, armed, 6u, MS(5.0), MS(100.0)), "ambiguous period accepted");
    CHECK(jit.frame_cycles == 0u && camera_jit_arm_due(&jit, 0u, false), "failed calibration must leave capture continuous");

    /* Intervals that fit no period. */
    const uint32_t odd[6] = {0u, MS(17.0), MS(41.0), MS(52.0), MS(80.5), MS(99.0)};
    const uint32_t odd_armed[6] = {0u, MS(1.0), MS(18.0), MS(42.0), MS(53.0), MS(81.0)};
    CHECK(!camera_jit_calibrate(&jit, odd, odd_armed, 6u, MS(5.0), MS(100.0)), "irregular intervals accepted");

    /* Bad arguments. */
    CHECK(!camera_jit_calibrate(NULL, done, armed, 6u, MS(5.0), MS(100.0)), "NULL state");
    CHECK(!camera_jit_calibrate(&jit, NULL, armed, 6u, MS(5.0), MS(100.0)), "NULL done");
    CHECK(!camera_jit_calibrate(&jit, done, NULL, 6u, MS(5.0), MS(100.0)), "NULL armed");
    CHECK(!camera_jit_calibrate(&jit, done, armed, 3u, MS(5.0), MS(100.0)), "too few captures");
    CHECK(!camera_jit_calibrate(&jit, done, armed, 6u, 0u, MS(100.0)), "zero min frame");
    CHECK(!camera_jit_calibrate(&jit, done, armed, 6u, MS(50.0), MS(10.0)), "min frame above max");
    const uint32_t backwards[4] = {MS(40.0), MS(20.0), MS(60.0), MS(80.0)};
    CHECK(!camera_jit_calibrate(&jit, backwards, armed, 4u, MS(5.0), MS(100.0)), "completion before its arm");

    /* Null-safe entry points. */
    camera_jit_init(NULL, 0u, 0u, 0u);
    camera_jit_note_frame_end(NULL, 0u);
    camera_jit_note_read(NULL, 1u);
    camera_jit_note_request(NULL, 0u, true);
    camera_jit_reset_phase(NULL);
    camera_jit_reset_requests(NULL);
    CHECK(camera_jit_arm_due(NULL, 0u, false), "NULL state must arm");
}

static void test_phase_tracking(void) {
    camera_jit_t jit;
    camera_jit_init(&jit, MS(3.0), MS(20.0), MS(1000.0));
    jit.frame_cycles = MS(16.9);
    camera_jit_note_frame_end(&jit, MS(100.0));
    CHECK(jit.frame_end_valid && jit.frame_end == MS(100.0), "first completion sets the phase");
    /* Seen 1 ms before the predicted grid point: the phase moves there at once. */
    camera_jit_note_frame_end(&jit, MS(100.0) + 3u * MS(16.9) - MS(1.0));
    CHECK(jit.frame_end == MS(100.0) + 3u * MS(16.9) - MS(1.0), "early completion moves the phase");
    /* Seen 4 ms late: the phase moves by a sixteenth. */
    const uint32_t before = jit.frame_end;
    camera_jit_note_frame_end(&jit, before + 2u * MS(16.9) + MS(4.0));
    CHECK(jit.frame_end == before + 2u * MS(16.9) + MS(4.0) / 16u, "late completion moves the phase slowly");
    /* Seen 10 ms late (more than half a period): a late check, not a phase change. */
    const uint32_t steady = jit.frame_end;
    camera_jit_note_frame_end(&jit, steady + 4u * MS(16.9) + MS(10.0));
    CHECK(jit.frame_end == steady + 4u * MS(16.9), "a late check must not move the phase");
    /* Far away: re-anchor. */
    camera_jit_note_frame_end(&jit, steady + 4u * MS(16.9) + MS(5000.0));
    CHECK(jit.frame_end == steady + 4u * MS(16.9) + MS(5000.0), "distant completion re-anchors");
    camera_jit_reset_phase(&jit);
    CHECK(!jit.frame_end_valid && camera_jit_arm_due(&jit, 0u, false), "reset phase arms continuously");
}

static void test_requests(void) {
    camera_jit_t jit;
    camera_jit_init(&jit, MS(3.0), MS(20.0), MS(1000.0));
    jit.frame_cycles = MS(16.9);
    jit.frame_end_valid = true;
    jit.read = MS(13.0);
    CHECK(camera_jit_arm_due(&jit, 0u, false), "no request period yet");
    camera_jit_note_request(&jit, MS(0.0), true);
    camera_jit_note_request(&jit, MS(82.0), true);
    CHECK(jit.period == MS(82.0), "period %u", jit.period);
    CHECK(jit.hits == 1u, "hits %u", jit.hits);
    camera_jit_note_request(&jit, MS(82.0) + MS(2000.0), true);
    CHECK(jit.period == 0u && camera_jit_arm_due(&jit, MS(2083.0), false), "a long gap resets the period");
    camera_jit_note_request(&jit, MS(2164.0), true);
    camera_jit_note_request(&jit, MS(2246.0), true);
    CHECK(camera_jit_arm_due(&jit, MS(2246.0) + MS(82.0), false), "an overdue request arms at once");
    CHECK(!camera_jit_arm_due(&jit, MS(2246.0) + MS(1.0), false), "right after a request it waits");
    /* At the moment the next request is due, a frame waiting for it must not make the capture overdue. */
    CHECK(!camera_jit_arm_due(&jit, MS(2246.0) + MS(82.0), true), "a waiting frame defers the capture");
    for (uint32_t i = 0u; i <= CAMERA_JIT_MISS_LIMIT / CAMERA_JIT_MISS_COST; ++i) {
        camera_jit_note_request(&jit, MS(2246.0) + (i + 1u) * MS(82.0), false);
        CHECK(jit.slack <= jit.slack_max, "slack %u above max", jit.slack);
    }
    CHECK(jit.disabled && camera_jit_arm_due(&jit, MS(2246.0) + MS(83.0), false), "repeated misses fall back to continuous");
    camera_jit_reset_requests(&jit);
    CHECK(!jit.request_valid && jit.period == 0u, "reset requests");
    camera_jit_note_read(&jit, MS(5000.0));
    CHECK(jit.read == MS(13.0), "an implausible read time is ignored");
}

/*
 * Closed loop: the consumer asks every `period`; the driver runs only at service points
 * (every 1-6 ms while the consumer is busy, every 0.25 ms while it waits for a frame).
 */
typedef struct {
    uint32_t frames;
    uint32_t captures;
    uint32_t waits;
    double age_sum;
    double wait_sum;
} run_t;

static run_t run_loop(camera_jit_t *jit, sensor_t *s, uint32_t start, uint32_t requests, uint32_t consumer,
                      uint32_t change_at, uint32_t new_period) {
    run_t out = {0};
    uint32_t t = start;
    bool armed = false, reading = false, have_frame = false, waiting = false;
    uint32_t capture_end = 0u, seen = 0u, read_done = 0u, frame_end = 0u, next_request = t + consumer;
    uint32_t wait_start = 0u;
    uint32_t next_service = t;
    while (out.frames < requests) {
        if (out.frames == change_at && new_period != 0u) {
            s->phase = t;
            s->period = new_period;
        }
        if ((int32_t)(t - next_service) >= 0) {
            /* Layer boundaries: mostly a few ms apart, some up to 12 ms. */
            next_service = t + (waiting ? MS(0.25) : rnd(10u) < 7u ? MS(1.0) + rnd(MS(3.0)) : MS(6.0) + rnd(MS(6.0)));
            if (armed && (int32_t)(t - capture_end) >= 0) {
                armed = false;
                seen = t;
                camera_jit_note_frame_end(jit, seen);
                reading = true;
                read_done = t + MS(12.0) + rnd(MS(2.0));
            } else if (reading && (int32_t)(t - read_done) >= 0) {
                reading = false;
                have_frame = true;
                frame_end = capture_end;
                camera_jit_note_read(jit, t - seen);
            }
            if (!armed && !reading && (waiting || camera_jit_arm_due(jit, t, have_frame))) {
                armed = true;
                ++out.captures;
                capture_end = sensor_capture_end(s, t);
            }
        }
        if (!waiting && (int32_t)(t - next_request) >= 0) {
            /* The driver services the camera on entry, before the request is noted. */
            if (!armed && !reading && camera_jit_arm_due(jit, t, have_frame)) {
                armed = true;
                ++out.captures;
                capture_end = sensor_capture_end(s, t);
            }
            camera_jit_note_request(jit, t, have_frame);
            waiting = !have_frame;
            wait_start = t;
            next_service = t;
        }
        if (waiting && have_frame) {
            waiting = false;
            ++out.waits;
            out.wait_sum += (double)(t - wait_start) / 250000.0;
        }
        if (!waiting && have_frame && (int32_t)(t - next_request) >= 0) {
            have_frame = false;
            ++out.frames;
            out.age_sum += (double)(t - frame_end) / 250000.0;
            next_request = t + consumer;
        }
        t += MS(0.05);
    }
    return out;
}

static void test_closed_loop(void) {
    /* Continuous capture (timing unknown: arm whenever idle) is the baseline. */
    camera_jit_t off;
    camera_jit_init(&off, MS(3.0), MS(20.0), MS(1000.0));
    sensor_t base = {MS(7.0), MS(16.9), MS(1.5)};
    const run_t c = run_loop(&off, &base, MS(1.0), 2000u, MS(82.0), UINT32_MAX, 0u);
    const double continuous_age = c.age_sum / c.frames;
    printf("continuous: %u frames, %u captures, waits %u, age %.1f ms\n", c.frames, c.captures, c.waits,
           continuous_age);

    const uint32_t starts[] = {MS(1.0), 0xFFF00000u};
    for (uint32_t i = 0u; i < 2u; ++i) {
        camera_jit_t jit;
        camera_jit_init(&jit, MS(3.0), MS(20.0), MS(1000.0));
        sensor_t s = {starts[i] + MS(7.0), MS(16.9), MS(1.5)};
        CHECK(calibrate(&jit, &s, starts[i], MS(0.05), 16u), "calibration");
        const run_t r = run_loop(&jit, &s, starts[i] + MS(400.0), 2000u, MS(82.0), UINT32_MAX, 0u);
        const double age = r.age_sum / r.frames;
        const double wait = r.waits ? r.wait_sum / r.waits : 0.0;
        printf("jit: %u frames, %u captures, waits %u (%.1f ms mean), age %.1f ms, hits %u misses %u, slack %.1f ms\n",
               r.frames, r.captures, r.waits, wait, age, jit.hits, jit.misses, jit.slack / 250000.0);
        CHECK(!jit.disabled, "trigger gave up");
        CHECK(r.waits * 20u < r.frames && wait < 1.0, "waited on %u of %u frames, %.1f ms mean", r.waits, r.frames,
              wait);
        CHECK(r.captures < r.frames + r.frames / 10u, "%u captures for %u frames", r.captures, r.frames);
        CHECK(age < continuous_age - 5.0, "mean age %.1f ms vs %.1f continuous", age, continuous_age);
    }

    /* The sensor slows to 33.8 ms frames mid-run (low light): frames keep coming. */
    camera_jit_t jit;
    camera_jit_init(&jit, MS(3.0), MS(20.0), MS(1000.0));
    sensor_t slow = {MS(7.0), MS(16.9), MS(1.5)};
    CHECK(calibrate(&jit, &slow, 0u, MS(0.05), 16u), "calibration");
    const run_t r = run_loop(&jit, &slow, MS(400.0), 1000u, MS(82.0), 300u, MS(33.8));
    printf("period change: %u frames, waits %u (%.1f ms mean), misses %u, disabled %d\n", r.frames, r.waits,
           r.waits ? r.wait_sum / r.waits : 0.0, jit.misses, jit.disabled);
    CHECK(r.frames == 1000u, "stalled after the period change");
    CHECK(jit.disabled, "a sustained miss rate must fall back to continuous capture");
    CHECK(r.waits < 50u, "%u waits after the period change", r.waits);
}

int main(void) {
    test_calibration();
    test_phase_tracking();
    test_requests();
    test_closed_loop();
    if (g_failures != 0) {
        printf("camera_jit_test: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("camera_jit_test: ok\n");
    return 0;
}
