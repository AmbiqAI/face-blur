#pragma once
/* Host stand-in for the Ambiq HAL: a free-running cycle counter. */
#include <stdint.h>
typedef struct { uint32_t CTRL, CYCCNT; } dwt_stub_t;
typedef struct { uint32_t DEMCR; } coredebug_stub_t;
extern dwt_stub_t g_dwt_stub;
extern coredebug_stub_t g_coredebug_stub;
#define DWT (&g_dwt_stub)
#define CoreDebug (&g_coredebug_stub)
#define DWT_CTRL_CYCCNTENA_Msk 1u
#define CoreDebug_DEMCR_TRCENA_Msk 1u
