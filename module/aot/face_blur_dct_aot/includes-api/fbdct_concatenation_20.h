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
int32_t fbdct_concatenation_20_init(
    fbdct_model_context_t *ctx
);

/**
 * Run the operation.
 *
 * @param[in] ctx  Context struct.
 *
 * @return 0 on SUCCESS
 */
int32_t fbdct_concatenation_20_run(
    fbdct_model_context_t *ctx
);

#ifdef __cplusplus
}
#endif
