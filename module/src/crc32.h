#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

uint32_t nsxv_crc32_begin(void);
uint32_t nsxv_crc32_update(uint32_t crc, const void *data, size_t length);
uint32_t nsxv_crc32_end(uint32_t crc);
uint32_t nsxv_crc32(const void *data, size_t length);

#ifdef __cplusplus
}
#endif
