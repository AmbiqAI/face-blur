#include <stdio.h>
#include <string.h>

#include "crc32.h"

static uint32_t bitwise(const uint8_t *p, size_t n) {
    uint32_t crc = 0xFFFFFFFFu;
    while (n-- > 0u) {
        crc ^= *p++;
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1u) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

static int failures;
#define CHECK(c)                                                         \
    do {                                                                 \
        if (!(c)) {                                                      \
            fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c); \
            ++failures;                                                  \
        }                                                                \
    } while (0)

int main(void) {
    static uint8_t buf[16384 + 16];
    uint32_t s = 0x12345678u;
    for (size_t i = 0; i < sizeof buf; ++i) {
        s = s * 1664525u + 1013904223u;
        buf[i] = (uint8_t)(s >> 24);
    }
    CHECK(nsxv_crc32("123456789", 9) == 0xCBF43926u);
    CHECK(nsxv_crc32(buf, 0) == 0u);
    CHECK(nsxv_crc32(NULL, 0) == 0u);
    CHECK(nsxv_crc32_update(0xDEADBEEFu, NULL, 100) == 0xDEADBEEFu);
    for (size_t off = 0; off < 8; ++off) {
        for (size_t n = 0; n <= 40; ++n) {
            CHECK(nsxv_crc32(buf + off, n) == bitwise(buf + off, n));
        }
        CHECK(nsxv_crc32(buf + off, 16384) == bitwise(buf + off, 16384));
    }
    const size_t splits[] = {1, 3, 7, 8, 9, 4095, 8191};
    for (size_t k = 0; k < sizeof splits / sizeof splits[0]; ++k) {
        uint32_t c = nsxv_crc32_begin();
        c = nsxv_crc32_update(c, buf + 1, splits[k]);
        c = nsxv_crc32_update(c, buf + 1 + splits[k], 16384 - splits[k]);
        CHECK(nsxv_crc32_end(c) == bitwise(buf + 1, 16384));
    }
    if (failures) {
        fprintf(stderr, "crc32_test: %d failures\n", failures);
        return 1;
    }
    printf("crc32_test: ok\n");
    return 0;
}
