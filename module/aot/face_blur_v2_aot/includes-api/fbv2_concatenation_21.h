#pragma once

#include "fbv2_common.h"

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
int32_t fbv2_concatenation_21_init(
    fbv2_model_context_t *ctx
);

/**
 * Run the operation.
 *
 * @param[in] ctx  Context struct.
 *
 * @return 0 on SUCCESS
 */
int32_t fbv2_concatenation_21_run(
    fbv2_model_context_t *ctx
);

#ifdef __cplusplus
}
#endif
