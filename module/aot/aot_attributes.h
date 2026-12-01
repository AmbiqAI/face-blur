/* Force-included into the generated heliaAOT sources: places their arenas in NSX linker sections. */
#pragma once

/* nsx_mem.h redefines macros of nsx_core.h, so it has to come second. */
#include "nsx_core.h"
#include "nsx_mem.h"

#define FBDCT_PUT_IN_DTCM NSX_MEM_FAST_BSS
#define FBDCT_PUT_IN_SRAM NSX_MEM_SRAM_BSS
#define FBV2_PUT_IN_DTCM NSX_MEM_FAST_BSS
#define FBV2_PUT_IN_SRAM NSX_MEM_SRAM_BSS
