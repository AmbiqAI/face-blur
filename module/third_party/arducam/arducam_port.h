#pragma once

#include <stdint.h>
#include "nsx_core.h"

int arducam_spi_read(
    uint8_t *buf, uint32_t length, uint64_t reg, uint32_t reg_len, uint32_t cs);
int arducam_spi_write(
    const void *buf, uint32_t length, uint64_t reg, uint32_t reg_len, uint32_t cs);
void arducam_delay_ms(uint16_t delay);
void arducam_delay_us(uint16_t delay);

#define NS_STATUS_FAILURE NSX_STATUS_FAILURE
#define NS_STATUS_SUCCESS NSX_STATUS_SUCCESS

#define NS_TRY_ABORT(operation, message)                                                     \
    do {                                                                                     \
        uint32_t nsx_camera_status_ = (uint32_t)(operation);                                 \
        if (nsx_camera_status_ != 0u) {                                                       \
            nsx_printf("%s (status=%lu)\r\n", (message), (unsigned long)nsx_camera_status_); \
            return CAM_ERR_NO_CALLBACK;                                                      \
        }                                                                                    \
    } while (0)
