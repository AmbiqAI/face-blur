#pragma once

#include "fbdct_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Initialize the operator
 *
 * @param[in] ctx  Context struct.
 *
 * @return 0 on SUCCESS
 */
int32_t fbdct_depthwise_conv_2d_22_init(
    fbdct_model_context_t *ctx
);

/**
 * @brief Perform the operation
 *
 * @param[in] ctx  Context struct.
 *
 * @return 0 on SUCCESS
 */
int32_t fbdct_depthwise_conv_2d_22_run(
    fbdct_model_context_t *ctx
);

#ifdef __cplusplus
}
#endif
