/* Host stand-in for the generated fbv2_model.c, whose operators need MVE. Same lifecycle and callbacks over the
 * real generated context (constant staging included), tensors and constants; operator 0 records the input tensor (the stem output the runner
 * wrote), and g_standin_fail_op makes one operator fail. */
#include <string.h>

#include "fbv2_common.h"
#include "fbv2_model.h"

#define STANDIN_OPS 27

/* fbv2_context.c: copies the staged constants into their RAM arena, as the real model_init does. */
int32_t fbv2_hydrate_constants(fbv2_model_context_t *ctx);
bool fbv2_is_hydrated(void);

int8_t g_standin_body_input[fbv2_input_0_nbytes];
int32_t g_standin_fail_op = -1;
int32_t g_standin_runs = 0;

int32_t fbv2_model_init(fbv2_model_context_t *ctx) {
    if (ctx == NULL) {
        return fbv2_status_null_context;
    }
    int32_t status = fbv2_context_init(ctx);
    if (status == 0) {
        status = fbv2_hydrate_constants(ctx);
    }
    if (status != 0) {
        return status;
    }
    for (int32_t i = 0; i < STANDIN_OPS; ++i) {
        if (ctx->callback) { ctx->callback(i, fbv2_op_state_init_started, 0, ctx->user_data); }
        if (ctx->callback) { ctx->callback(i, fbv2_op_state_init_finished, 0, ctx->user_data); }
    }
    ctx->_lifecycle_state = 1;
    return fbv2_status_ok;
}

int32_t fbv2_model_run(fbv2_model_context_t *ctx) {
    if (ctx == NULL) {
        return fbv2_status_null_context;
    }
    if (ctx->_lifecycle_state != 1) {
        return fbv2_status_not_initialized;
    }
    if (!fbv2_is_hydrated()) {
        return fbv2_status_hydration_required;
    }
    ++g_standin_runs;
    int32_t status = 0;
    for (int32_t i = 0; i < STANDIN_OPS; ++i) {
        if (ctx->callback) { ctx->callback(i, fbv2_op_state_run_started, status, ctx->user_data); }
        if (i == 0) {
            memcpy(g_standin_body_input, ctx->inputs[0].data, sizeof(g_standin_body_input));
        }
        status = i == g_standin_fail_op ? fbv2_status_not_initialized : 0;
        if (ctx->callback) { ctx->callback(i, fbv2_op_state_run_finished, status, ctx->user_data); }
        if (status != 0) {
            return status;
        }
    }
    return status;
}
