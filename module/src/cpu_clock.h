#pragma once
/*
 * CPU clock the firmware runs at, for DWT cycle -> microsecond conversions.
 * CMake sets NSXV_CPU_MHZ (250 for NSX_POWER_PERF_HIGH, 96 with
 * -DNSXV_BENCH_LP=ON); never scale one mode's cycles to the other.
 */
#include <stdint.h>

#ifndef NSXV_CPU_MHZ
#define NSXV_CPU_MHZ 250
#endif
#if NSXV_CPU_MHZ < 1 || NSXV_CPU_MHZ > 1000
#error "NSXV_CPU_MHZ out of range"
#endif

#define NSXV_CYCLES_PER_US ((uint32_t)NSXV_CPU_MHZ)

static inline uint32_t nsxv_cycles_to_us(uint32_t cycles) {
    return cycles / NSXV_CYCLES_PER_US;
}
