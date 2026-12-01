/*
 * Default camera transport: Arducam Mega (OV5640) on the IOM5 SPI block.
 *
 * All camera traffic runs through blocking IOM transfers with hardware chip
 * select on the NCE pad, framed with the IOM instruction phase exactly as
 * Ambiq's neuralSPOT ns-camera driver does on the Apollo510 EVB. The camera
 * must be wired to the native IOM5 pins (SCK=47, MOSI=48, MISO=49, CS=60).
 *
 * Measured constraints that shape this driver:
 *  - Register access is reliable only up to 4MHz. Above that the test
 *    register still loops back, but status and FIFO-length registers read
 *    garbage and writes can land in the wrong register.
 *  - FIFO burst reads tolerate 6MHz (8MHz corrupts data), so bulk reads
 *    switch the IOM clock while registers stay at the validated clock.
 *  - Reading the FIFO while the camera is still writing it returns corrupted
 *    JPEG data, and a single-frame trigger can only catch every other sensor
 *    frame because the read outlasts vertical blanking. One trigger instead
 *    captures a batch of consecutive frames (ARDUCHIP_FRAMES), read in one go
 *    after CAP_DONE.
 *  - Every burst transaction that starts on an empty FIFO returns one dummy
 *    byte first; batches are only read once complete, so only the first
 *    read after a trigger carries it.
 */
#include "camera_port.h"
#include "jpeg_scan.h"
#if CAMERA_JIT_TRIGGER
#include "camera_jit.h"
#endif

#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#include "ArducamCamera.h"
#include "arducam_port.h"
#include "am_bsp.h"
#include "am_mcu_apollo.h"
#include "nsx_core.h"
#include "nsx_mem.h"
#include "cpu_clock.h"
#include "face_blur_types.h"

/* IOM block the camera hangs off: 5 on the Apollo510 EVB (SCK=47, MOSI=48,
 * MISO=49, CS=60); boards without IOM5 pins (Apollo330 EVB: IOM0) set
 * NSXV_CAMERA_IOM from CMake. */
#ifndef NSXV_CAMERA_IOM
#define NSXV_CAMERA_IOM 5
#endif
#define CAMERA_IOM_MODULE ((uint32_t)NSXV_CAMERA_IOM)
#define CAMERA_PASTE3_(a, b, c) a##b##c
#define CAMERA_PASTE3(a, b, c) CAMERA_PASTE3_(a, b, c)
#define CAMERA_CS_CHANNEL CAMERA_PASTE3(AM_BSP_IOM, NSXV_CAMERA_IOM, _CS_CHNL)
#define CAMERA_IOM_POWER CAMERA_PASTE3(AM_HAL_PWRCTRL_PERIPH_IOM, NSXV_CAMERA_IOM, )
#define CAMERA_IOM_IRQN CAMERA_PASTE3(IOMSTR, NSXV_CAMERA_IOM, _IRQn)
#define CAMERA_IOM_ISR CAMERA_PASTE3(am_iomaster, NSXV_CAMERA_IOM, _isr)
#define CAMERA_FIFO_BURST_READ 0x3Cu
/* Word-aligned burst-read chunk per IOM transaction. */
#define CAMERA_READ_CHUNK 4092u
#define CAMERA_CAPTURE_TIMEOUT_US 2000000u
#define CAMERA_BEGIN_ATTEMPTS 5u
#define CAMERA_PROBE_ATTEMPTS 2u
#define CAMERA_RETRY_DELAY_US 50000u
#define CAMERA_LOOPBACK_PROBES 200u
/* Arducam controller registers (mirror driver-private constants). */
#define CAMERA_REG_FRAMES 0x01u
#define CAMERA_REG_SENSOR_CTRL 0x07u
#define CAMERA_REG_DEBUG_ADDR_HIGH 0x0Bu
#define CAMERA_REG_DEBUG_ADDR_LOW 0x0Cu
#define CAMERA_REG_DEBUG_VALUE 0x0Du
#define CAMERA_REG_FORMAT 0x20u
#define CAMERA_REG_CAPTURE_RESOLUTION 0x21u
#define CAMERA_REG_TRIG 0x44u
#define CAMERA_REG_SENSOR_DATA 0x48u
#define CAMERA_CAP_DONE_MASK 0x04u
#define CAMERA_I2C_READ_MODE 0x01u
/*
 * Settle time between Arducam SPI register transactions. The hardware IOM
 * produces clean CS framing, so only a short gap is needed for the camera
 * controller to latch each transaction.
 */
#define CAMERA_REGISTER_DELAY_US 20u

enum {
    CAMERA_STAGE_IOM_INIT = 3u,
    CAMERA_STAGE_IOM_LOOPBACK = 4u,
    CAMERA_STAGE_SENSOR_INIT = 5u,
    CAMERA_STAGE_READY = 6u,
    CAMERA_MAPPING_NATIVE = 0u,
};

typedef struct {
    uint32_t hal_frequency;
    uint32_t frequency_hz;
} camera_clock_t;

/* SPI clocks, slowest first. */
static const camera_clock_t g_clock_ladder[] = {
    {AM_HAL_IOM_1MHZ, 1000000u},
    {AM_HAL_IOM_2MHZ, 2000000u},
    {AM_HAL_IOM_4MHZ, 4000000u},
    {AM_HAL_IOM_6MHZ, 6000000u},
};
#define CAMERA_CLOCK_COUNT \
    (sizeof(g_clock_ladder) / sizeof(g_clock_ladder[0]))
#define CAMERA_REGISTER_CLOCK_MAX 0u /* 1MHz */
#define CAMERA_BULK_CLOCK_DEFAULT 3u /* 6MHz, validated with a real frame */
#define CAMERA_CLOCK_PROMOTE_AFTER 64u

/*
 * OV5640 settings on top of the Arducam defaults (binned QVGA JPEG):
 *  - 0x3035 system clock divider 0x21 -> 0x11 doubles SCLK, ~29 -> ~59 fps
 *    with unchanged timing and field of view.
 *  - JPEG mode 2 pads each frame to the VFIFO line width plus one whole
 *    padding line; a 256-byte line instead of 1024 trims ~0.8KB of zeros
 *    per frame from every FIFO read.
 */
#define OV5640_CHIP_ID 0x5640u
#define OV5640_REG_CHIP_ID_HIGH 0x300Au
#define OV5640_REG_CHIP_ID_LOW 0x300Bu
#define OV5640_REG_SC_PLL_CTRL1 0x3035u
#define OV5640_SC_PLL_CTRL1_60FPS 0x11u
#define OV5640_REG_VFIFO_XSIZE_HIGH 0x4602u
#define OV5640_REG_VFIFO_XSIZE_LOW 0x4603u
#define OV5640_VFIFO_XSIZE 256u

/*
 * Batch capture. Two batch buffers let one batch be handed out while the
 * next is captured; camera_port_service() (called from the application's
 * long-running work) starts a DMA read of a finished batch and re-arms the
 * camera when it lands, so the CPU spends ~nothing on the SPI transfer.
 * Frames are handed out paced at the measured batch rate so the stream
 * stays smooth. Four frames per batch reach the same rate as larger batches
 * (the read spans whole sensor frame periods either way) at lower latency.
 */
#ifndef CAMERA_BATCH_FRAMES
#define CAMERA_BATCH_FRAMES 4u
#endif
/*
 * Newest-frame delivery: hand out the most recent captured frame and drop older
 * ones instead of pacing every frame of a batch. A consumer slower than the
 * camera otherwise works through a backlog and every frame it sees is several
 * frame periods old. Pair with CAMERA_BATCH_FRAMES 1: the camera captures one
 * frame per trigger without pause, each landing in a free buffer or over the
 * older undelivered one, so a delivered frame is at most about one capture
 * cycle old.
 */
#ifndef CAMERA_NEWEST_FRAME
#define CAMERA_NEWEST_FRAME 0
#endif
/*
 * Just-in-time trigger (newest-frame mode only): instead of re-arming as soon as a read lands, arm the one capture
 * whose frame will be read shortly before the pipeline's next request. The sensor's frame period and arm window are
 * measured at init (camera_jit.h); when they cannot be, or frames keep arriving late, capture stays continuous.
 */
#ifndef CAMERA_JIT_TRIGGER
#define CAMERA_JIT_TRIGGER 0
#endif
#if CAMERA_JIT_TRIGGER && !CAMERA_NEWEST_FRAME
#error "CAMERA_JIT_TRIGGER requires CAMERA_NEWEST_FRAME"
#endif
#define CAMERA_JIT_SLACK_MIN_US 3000u
#define CAMERA_JIT_SLACK_MAX_US 20000u
#define CAMERA_JIT_MAX_GAP_US 1000000u
#define CAMERA_JIT_CALIBRATION_CAPTURES 16u
#define CAMERA_JIT_CALIBRATION_STEP_US 2000u
#define CAMERA_JIT_MIN_FRAME_US 5000u
#define CAMERA_JIT_MAX_FRAME_US 100000u
#ifndef CAMERA_BATCH_BYTES
#define CAMERA_BATCH_BYTES (160u * 1024u)
#endif
#define CAMERA_BATCH_POLL_US 250u
/* Unparseable batches in a row before the bulk clock steps down. */
#define CAMERA_BULK_FAILURE_LIMIT 3u

typedef struct {
    uint8_t *data;
    uint32_t len;
    uint32_t pos;
    uint32_t frames_left;
    uint32_t ready_cycles;
    uint32_t interval_us;
    uint32_t wire_us;
    uint32_t frames;        /* frames the trigger captured */
    uint32_t arm_cycles;    /* when the trigger was armed */
    uint32_t done_cycles;   /* when its capture was first seen complete (0: not observed) */
} camera_batch_t;

static ArducamCamera g_camera;
static void *g_iom_handle;
/* Command queue for the nonblocking (DMA) FIFO reads. The IOM reads the
 * entries the HAL writes here, so it must not sit behind the D-cache:
 * default .bss is DTCM on this part. */
#if NSX_FB_CAMERA_TCB_SRAM
static NSX_MEM_SRAM_BSS uint32_t g_iom_tcb[4096] __attribute__((aligned(16)));
#else
static uint32_t g_iom_tcb[4096] __attribute__((aligned(16)));
#endif
/* One in-flight DMA batch read: chunks are queued at once, the last one
 * reports completion from the IOM interrupt. */
static volatile bool g_dma_active;
static volatile bool g_dma_done;
static volatile uint32_t g_dma_status;
static camera_batch_t *g_dma_batch;
static uint32_t g_dma_length;
static uint32_t g_dma_start_cycles;
static uint32_t g_clock_index;
/* Boot-validated register rung; runtime degrades may climb back up to it. */
static uint32_t g_clock_best_index;
static uint32_t g_clean_transfers;
static uint32_t g_transfer_errors;
static uint8_t g_init_stage = CAMERA_STAGE_IOM_INIT;
static uint8_t g_probe_value;
/* Negotiated at boot: some boards frame correctly only in mode 3. */
static am_hal_iom_spi_mode_e g_spi_mode = AM_HAL_IOM_SPI_MODE_0;

/* Bulk reads run at their own clock via precomputed CLKCFG values. */
static uint32_t g_bulk_clock_index;
static uint32_t g_clkcfg_register;
static uint32_t g_clkcfg_bulk;
static uint32_t g_bulk_failures;

static NSX_MEM_SRAM_BSS uint8_t g_batch_data[2][CAMERA_BATCH_BYTES]
    __attribute__((aligned(32)));
static camera_batch_t g_batches[2] = {
    {.data = g_batch_data[0]},
    {.data = g_batch_data[1]},
};
static uint32_t g_deliver;
static uint32_t g_batch_delivered;
static bool g_batch_armed;
static uint32_t g_batch_trigger_frames;
static uint32_t g_batch_arm_cycles;
static uint32_t g_batch_done_cycles;
static uint32_t g_last_frame_age_us;
static uint32_t g_stale_frames;
static uint32_t g_batch_poll_cycles;
static uint32_t g_batch_last_ready_cycles;
static uint32_t g_batch_span_estimate = 16u * 1024u;
static uint32_t g_batch_error;
/* Guards against re-entry when the service hook fires inside camera code. */
static bool g_camera_busy;
#if CAMERA_JIT_TRIGGER
static camera_jit_t g_jit;
/* A read has landed and the next capture waits for its arm time. */
static bool g_jit_arm_pending;
#endif

static inline uint32_t camera_now_cycles(void) {
    /* USB high-speed power transitions and debugger attaches can stop the
     * DWT cycle counter; re-arm it so timings and timeouts stay live. */
    if ((DWT->CTRL & DWT_CTRL_CYCCNTENA_Msk) == 0u ||
        (CoreDebug->DEMCR & CoreDebug_DEMCR_TRCENA_Msk) == 0u) {
        CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
        DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    }
    return DWT->CYCCNT;
}

static inline uint32_t camera_elapsed_us(uint32_t start_cycles) {
    return (camera_now_cycles() - start_cycles) / NSXV_CYCLES_PER_US;
}

/*
 * IOM interrupts are armed only while a DMA batch read is in flight; an
 * idle IOM with interrupts enabled was observed to storm the NVIC.
 */
void CAMERA_IOM_ISR(void) {
    uint32_t status = 0u;
    if (g_iom_handle == NULL || !g_dma_active) {
        NVIC_DisableIRQ(CAMERA_IOM_IRQN);
        NVIC_ClearPendingIRQ(CAMERA_IOM_IRQN);
        return;
    }
    if (am_hal_iom_interrupt_status_get(g_iom_handle, true, &status) ==
        AM_HAL_STATUS_SUCCESS) {
        (void)am_hal_iom_interrupt_clear(g_iom_handle, status);
        (void)am_hal_iom_interrupt_service(g_iom_handle, status);
    }
}

static void camera_iom_shutdown(void) {
    NVIC_DisableIRQ(CAMERA_IOM_IRQN);
    if (g_iom_handle == NULL) {
        return;
    }
    (void)am_hal_iom_interrupt_disable(g_iom_handle, AM_HAL_IOM_INT_ALL);
    (void)am_hal_iom_disable(g_iom_handle);
    (void)am_hal_iom_power_ctrl(
        g_iom_handle, AM_HAL_SYSCTRL_DEEPSLEEP, false);
    (void)am_hal_iom_uninitialize(g_iom_handle);
    g_iom_handle = NULL;
}

/*
 * Pin muxing uses the prebuilt BSP helper exactly as ns_spi does, called
 * BEFORE the IOM block is initialized. Stronger pad drive was measured to
 * break register access on jumper wiring, so the BSP drive is kept.
 */
static void camera_dma_wait(void);

static uint32_t camera_iom_init(const camera_clock_t *clock) {
    camera_dma_wait();
    camera_iom_shutdown();
    const am_hal_iom_config_t config = {
        .ui32ClockFreq = clock->hal_frequency,
        .pNBTxnBuf = g_iom_tcb,
        .ui32NBTxnBufLength = sizeof(g_iom_tcb) / sizeof(g_iom_tcb[0]),
        .eInterfaceMode = AM_HAL_IOM_SPI_MODE,
        .eSpiMode = g_spi_mode,
#if defined(__ARM_FEATURE_MVE)
        .eClockSelPriority = AM_HAL_IOM_PREFER_FREQ_MATCH,
        .align = 0u,
#endif
    };

    am_bsp_iom_pins_enable(CAMERA_IOM_MODULE, AM_HAL_IOM_SPI_MODE);
    uint32_t status = am_hal_iom_initialize(CAMERA_IOM_MODULE, &g_iom_handle);
    if (status == AM_HAL_STATUS_SUCCESS) {
        status = am_hal_iom_power_ctrl(
            g_iom_handle, AM_HAL_SYSCTRL_WAKE, false);
    }
    if (status == AM_HAL_STATUS_SUCCESS) {
        status = am_hal_iom_configure(g_iom_handle, &config);
    }
    if (status == AM_HAL_STATUS_SUCCESS) {
        status = am_hal_iom_enable(g_iom_handle);
    }
    if (status != AM_HAL_STATUS_SUCCESS) {
        camera_iom_shutdown();
        return status;
    }

    (void)am_hal_iom_interrupt_clear(g_iom_handle, AM_HAL_IOM_INT_ALL);
    /*
     * IOM interrupts stay disarmed: all transfers are blocking, and a
     * serviced-but-idle IOM was observed to storm the NVIC and starve
     * the main loop.
     */
    NVIC_ClearPendingIRQ(CAMERA_IOM_IRQN);
    return AM_HAL_STATUS_SUCCESS;
}

/*
 * Capture the CLKCFG value for the bulk clock by configuring the IOM at it
 * once, then return to the register clock. A bulk rung at or below the
 * register rung disables switching.
 */
static bool camera_iom_prepare_bulk_clock(void) {
    g_clkcfg_bulk = 0u;
    if (g_bulk_clock_index > g_clock_index &&
        g_bulk_clock_index < CAMERA_CLOCK_COUNT) {
        if (camera_iom_init(&g_clock_ladder[g_bulk_clock_index]) !=
            AM_HAL_STATUS_SUCCESS) {
            (void)camera_iom_init(&g_clock_ladder[g_clock_index]);
            return false;
        }
        g_clkcfg_bulk = IOMn(CAMERA_IOM_MODULE)->CLKCFG;
    }
    return camera_iom_init(&g_clock_ladder[g_clock_index]) ==
           AM_HAL_STATUS_SUCCESS;
}

/* Only called while the IOM is idle (between blocking transfers). */
static void camera_iom_use_bulk_clock(bool bulk) {
    if (g_clkcfg_bulk == 0u) {
        return;
    }
    if (bulk) {
        /* Degrade/promote may have re-initialized the register clock. */
        g_clkcfg_register = IOMn(CAMERA_IOM_MODULE)->CLKCFG;
    }
    IOMn(CAMERA_IOM_MODULE)->CLKCFG = bulk ? g_clkcfg_bulk : g_clkcfg_register;
}

/* On a transfer failure, retreat one ladder step; never leave the bus dead. */
static void camera_iom_degrade(void) {
    camera_dma_wait();
    ++g_transfer_errors;
    g_clean_transfers = 0u;
    if (g_clock_index > 0u) {
        --g_clock_index;
    }
    (void)camera_iom_init(&g_clock_ladder[g_clock_index]);
}

/* After a run of clean frames, climb back toward the boot-validated clock. */
static void camera_iom_promote(void) {
    if (g_clock_index >= g_clock_best_index || g_dma_active) {
        return;
    }
    if (++g_clean_transfers >= CAMERA_CLOCK_PROMOTE_AFTER) {
        g_clean_transfers = 0u;
        ++g_clock_index;
        (void)camera_iom_init(&g_clock_ladder[g_clock_index]);
    }
}

/*
 * Register transfers use the IOM instruction phase for the address byte(s)
 * and hardware chip select — the exact framing ns_spi/ns-camera uses on
 * this board. The IOM emits [instr bytes][payload] under one CS window.
 */
static uint32_t camera_iom_reg_transfer(
    am_hal_iom_dir_e direction,
    uint32_t *buffer,
    uint32_t length,
    uint64_t reg,
    uint32_t reg_len) {
    am_hal_iom_transfer_t transaction = {
        .uPeerInfo.ui32SpiChipSelect = CAMERA_CS_CHANNEL,
        .ui32InstrLen = reg_len,
        .ui64Instr = reg,
        .ui32NumBytes = length,
        .eDirection = direction,
        .pui32TxBuffer = direction == AM_HAL_IOM_TX ? buffer : NULL,
        .pui32RxBuffer = direction == AM_HAL_IOM_RX ? buffer : NULL,
        .bContinue = false,
        .ui8RepeatCount = 0u,
        .ui8Priority = 1u,
        .ui32PauseCondition = 0u,
        .ui32StatusSetClr = 0u,
    };
    return am_hal_iom_blocking_transfer(g_iom_handle, &transaction);
}

static uint32_t camera_iom_reg_read(
    uint8_t *buf, uint32_t length, uint64_t reg, uint32_t reg_len) {
    uint32_t scratch[3] = {0u, 0u, 0u};
    if (length > 8u) {
        return AM_HAL_STATUS_INVALID_ARG;
    }
    const uint32_t status =
        camera_iom_reg_transfer(AM_HAL_IOM_RX, scratch, length, reg, reg_len);
    if (status == AM_HAL_STATUS_SUCCESS) {
        memcpy(buf, scratch, length);
    }
    return status;
}

static uint32_t camera_iom_reg_write(
    const uint8_t *payload, uint32_t length, uint64_t reg, uint32_t reg_len) {
    uint32_t scratch[4] = {0u, 0u, 0u, 0u};
    if (length > sizeof(scratch)) {
        return AM_HAL_STATUS_INVALID_ARG;
    }
    memcpy(scratch, payload, length);
    return camera_iom_reg_transfer(AM_HAL_IOM_TX, scratch, length, reg, reg_len);
}

/*
 * Arducam host-port hooks: all register traffic runs through hardware IOM
 * blocking transfers at the negotiated register clock (the loopback test
 * validates exactly this path at each clock before it is selected).
 */
int arducam_spi_read(
    uint8_t *buf, uint32_t length, uint64_t reg, uint32_t reg_len, uint32_t cs) {
    (void)cs;
    if (buf == NULL || g_iom_handle == NULL || reg_len == 0u || reg_len > 8u ||
        length == 0u) {
        return (int)AM_HAL_STATUS_INVALID_ARG;
    }
    uint32_t status;
    if (length <= 8u) {
        status = camera_iom_reg_read(buf, length, reg, reg_len);
    } else if (((uintptr_t)buf & 0x3u) == 0u) {
        /* Large reads (e.g. driver-side FIFO reads) go straight to buf. */
        status = camera_iom_reg_transfer(
            AM_HAL_IOM_RX, (uint32_t *)buf, length, reg, reg_len);
    } else {
        status = AM_HAL_STATUS_INVALID_ARG;
    }
    if (status != AM_HAL_STATUS_SUCCESS) {
        ++g_transfer_errors;
    }
    nsx_delay_us(CAMERA_REGISTER_DELAY_US);
    return (int)status;
}

int arducam_spi_write(
    const void *buf, uint32_t length, uint64_t reg, uint32_t reg_len, uint32_t cs) {
    (void)cs;
    if (buf == NULL || g_iom_handle == NULL || reg_len == 0u || reg_len > 8u ||
        length > 8u) {
        return (int)AM_HAL_STATUS_INVALID_ARG;
    }
    const uint32_t status =
        camera_iom_reg_write((const uint8_t *)buf, length, reg, reg_len);
    if (status != AM_HAL_STATUS_SUCCESS) {
        ++g_transfer_errors;
    }
    nsx_delay_us(CAMERA_REGISTER_DELAY_US);
    return (int)status;
}

void arducam_delay_ms(uint16_t delay) {
    nsx_delay_us((uint32_t)delay * 1000u);
}

void arducam_delay_us(uint16_t delay) {
    nsx_delay_us(delay);
}

/*
 * Validate the active clock against the camera's SPI test register. This
 * exercises the same blocking register path the Arducam driver uses.
 */
static bool camera_iom_loopback(uint32_t probes) {
    for (uint32_t index = 0u; index < probes; ++index) {
        const uint8_t test_value = (uint8_t)(0x55u ^ (index & 0x2Au));
        uint8_t probe[4] = {0u, 0u, 0u, 0u};
        if (arducam_spi_write(
                &test_value, 1u, 0x80u, 1u, CAMERA_CS_CHANNEL) != 0 ||
            arducam_spi_read(
                probe, 2u, 0x00u, 1u, CAMERA_CS_CHANNEL) != 0) {
            return false;
        }
        g_probe_value = probe[1];
        if (probe[1] != test_value) {
            return false;
        }
    }
    return true;
}

/*
 * One slow, generously-timed write/read probe. Returns the 4 raw wire
 * bytes read back from register 0x00 after writing the test byte to the
 * camera test register 0x80.
 */
static void camera_iom_probe_raw(uint8_t test_value, uint8_t out[4]) {
    (void)arducam_spi_write(&test_value, 1u, 0x80u, 1u, CAMERA_CS_CHANNEL);
    nsx_delay_us(1000u);
    (void)arducam_spi_read(out, 4u, 0x00u, 1u, CAMERA_CS_CHANNEL);
    nsx_delay_us(1000u);
}

/*
 * Negotiate SPI mode at the slowest clock. Some camera controller
 * revisions sample on the opposite edge from what the datasheet's mode 0
 * timing implies for the Apollo IOM, so both mode 0 and mode 3 are tried.
 * On success the winning mode stays in g_spi_mode. On failure the raw
 * probe byte from the last attempt is preserved for diagnostics.
 */
static bool camera_iom_select_mode(void) {
    static const am_hal_iom_spi_mode_e modes[] = {
        AM_HAL_IOM_SPI_MODE_0,
        AM_HAL_IOM_SPI_MODE_3,
    };
    for (uint32_t m = 0u; m < sizeof(modes) / sizeof(modes[0]); ++m) {
        g_spi_mode = modes[m];
        if (camera_iom_init(&g_clock_ladder[0]) != AM_HAL_STATUS_SUCCESS) {
            return false;
        }
        /* Flush the camera controller's SPI state after boot glitches. */
        uint8_t raw[4];
        for (uint32_t flush = 0u; flush < 4u; ++flush) {
            camera_iom_probe_raw(0x55u, raw);
        }
        bool mode_ok = true;
        for (uint32_t attempt = 0u; attempt < 8u; ++attempt) {
            const uint8_t test_value = (uint8_t)(0x55u ^ (attempt & 0x2Au));
            camera_iom_probe_raw(test_value, raw);
            g_probe_value = raw[1];
            if (raw[1] != test_value) {
                mode_ok = false;
                break;
            }
        }
        if (mode_ok) {
            return true;
        }
    }
    return false;
}

/*
 * Hardware self-test run when mode negotiation fails, so the web-side
 * diagnostic pinpoints the broken signal instead of a generic failure.
 * Encoded in g_probe_value:
 *   bit0: reads of two different registers returned different data
 *         (0 => every read looks identical => MOSI/camera likely dead)
 *   bit1: MISO showed activity (any non-0x00/0xFF byte read)
 */
static void camera_iom_self_test(void) {
    uint8_t diag = 0u;

    uint8_t reg_a[4] = {0}, reg_b[4] = {0}, reg_c[4] = {0};
    (void)arducam_spi_read(reg_a, 2u, 0x00u, 1u, CAMERA_CS_CHANNEL);
    (void)arducam_spi_read(reg_b, 2u, 0x40u, 1u, CAMERA_CS_CHANNEL);
    (void)arducam_spi_read(reg_c, 2u, 0x44u, 1u, CAMERA_CS_CHANNEL);
    if (reg_a[1] != reg_b[1] || reg_b[1] != reg_c[1]) {
        diag |= 0x01u;
    }
    for (uint32_t i = 0u; i < 2u; ++i) {
        if (reg_a[i] != 0x00u && reg_a[i] != 0xffu) {
            diag |= 0x02u;
        }
    }
    g_probe_value = diag;
}

/*
 * Walk the register clock ladder from slowest to fastest, keeping the
 * fastest clock that passes loopback validation. Returns true when at least
 * the slowest clock works. Leaves the IOM configured at the selected clock.
 */
static bool camera_iom_select_clock(void) {
    g_clock_index = 0u;
    g_init_stage = CAMERA_STAGE_IOM_LOOPBACK;
    if (!camera_iom_select_mode()) {
        camera_iom_self_test();
        camera_iom_shutdown();
        return false;
    }
    bool any_passed = false;
    uint32_t best = 0u;
    for (uint32_t index = 0u; index <= CAMERA_REGISTER_CLOCK_MAX; ++index) {
        g_clock_index = index;
        g_init_stage = CAMERA_STAGE_IOM_INIT;
        if (camera_iom_init(&g_clock_ladder[index]) != AM_HAL_STATUS_SUCCESS) {
            break;
        }
        g_init_stage = CAMERA_STAGE_IOM_LOOPBACK;
        if (!camera_iom_loopback(CAMERA_LOOPBACK_PROBES)) {
            break;
        }
        any_passed = true;
        best = index;
    }
    if (!any_passed) {
        camera_iom_shutdown();
        return false;
    }
    g_clock_index = best;
    g_clock_best_index = best;
    g_clean_transfers = 0u;
    return camera_iom_init(&g_clock_ladder[best]) == AM_HAL_STATUS_SUCCESS;
}

/* Sensor (I2C) register access through the Arducam debug passthrough. */
static uint32_t camera_read_sensor_reg(uint16_t reg) {
    writeReg(&g_camera, CAMERA_REG_DEBUG_ADDR_HIGH, (uint8_t)(reg >> 8));
    (void)waitI2cIdle(&g_camera);
    writeReg(&g_camera, CAMERA_REG_DEBUG_ADDR_LOW, (uint8_t)(reg & 0xFFu));
    (void)waitI2cIdle(&g_camera);
    writeReg(&g_camera, CAMERA_REG_SENSOR_CTRL, CAMERA_I2C_READ_MODE);
    (void)waitI2cIdle(&g_camera);
    nsx_delay_us(5000u);
    return getBit(&g_camera, CAMERA_REG_SENSOR_DATA, 0xFFu);
}

static bool camera_write_sensor_reg(uint16_t reg, uint8_t value) {
    writeReg(&g_camera, CAMERA_REG_DEBUG_ADDR_HIGH, (uint8_t)(reg >> 8));
    writeReg(&g_camera, CAMERA_REG_DEBUG_ADDR_LOW, (uint8_t)(reg & 0xFFu));
    writeReg(&g_camera, CAMERA_REG_DEBUG_VALUE, value);
    return waitI2cIdle(&g_camera) == 0u;
}

/* ---------------------------------------------------------------------- */
/* Batch capture                                                          */
/* ---------------------------------------------------------------------- */

static uint32_t camera_batch_timeout_us(void) {
    return CAMERA_CAPTURE_TIMEOUT_US + g_batch_trigger_frames * 100000u;
}

static bool camera_capture_done(void) {
    return getBit(&g_camera, CAMERA_REG_TRIG, CAMERA_CAP_DONE_MASK) != 0u;
}

static void camera_batch_arm_frames(uint32_t frames) {
#if CAMERA_JIT_TRIGGER
    g_jit_arm_pending = false;
#endif
    g_batch_trigger_frames = frames;
    flushFifo(&g_camera);
    clearFifoFlag(&g_camera);
    writeReg(&g_camera, CAMERA_REG_FRAMES, (uint8_t)(frames - 1u));
    startCapture(&g_camera);
    g_batch_arm_cycles = camera_now_cycles();
    g_batch_done_cycles = 0u;
    g_batch_armed = true;
}

/* Frames per trigger, bounded so a batch of this scene fits the buffer. */
static void camera_batch_arm(void) {
    uint32_t frames = CAMERA_BATCH_BYTES / (g_batch_span_estimate * 5u / 4u);
    if (frames > CAMERA_BATCH_FRAMES) {
        frames = CAMERA_BATCH_FRAMES;
    }
    camera_batch_arm_frames(frames == 0u ? 1u : frames);
}

/* Blocking read of a completed FIFO (boot-time validation only; the
 * streaming path reads over DMA, below). */
static bool camera_batch_read(uint8_t *data, uint32_t length, uint32_t *wire_us) {
    static uint8_t dummy[4] __attribute__((aligned(4)));
    const uint32_t start = camera_now_cycles();
    camera_iom_use_bulk_clock(true);
    bool ok = camera_iom_reg_transfer(AM_HAL_IOM_RX, (uint32_t *)dummy, 1u,
                                      CAMERA_FIFO_BURST_READ, 1u) ==
              AM_HAL_STATUS_SUCCESS;
    for (uint32_t offset = 0u; ok && offset < length; offset += CAMERA_READ_CHUNK) {
        const uint32_t chunk = length - offset > CAMERA_READ_CHUNK
                                   ? CAMERA_READ_CHUNK : length - offset;
        ok = camera_iom_reg_transfer(AM_HAL_IOM_RX, (uint32_t *)(data + offset),
                                     chunk, CAMERA_FIFO_BURST_READ, 1u) ==
             AM_HAL_STATUS_SUCCESS;
    }
    camera_iom_use_bulk_clock(false);
    *wire_us = camera_elapsed_us(start);
    return ok;
}

static uint32_t g_dma_offset;

/* Issue the next DMA chunk of the in-flight read (ISR or thread context). */
static uint32_t camera_dma_issue_chunk(void);

static void camera_dma_complete(void *context, uint32_t status) {
    (void)context;
    if (status != AM_HAL_STATUS_SUCCESS) {
        g_dma_status = status;
        g_dma_done = true;
        return;
    }
    if (g_dma_offset >= g_dma_length) {
        g_dma_status = AM_HAL_STATUS_SUCCESS;
        g_dma_done = true;
        return;
    }
    const uint32_t issued = camera_dma_issue_chunk();
    if (issued != AM_HAL_STATUS_SUCCESS) {
        g_dma_status = issued;
        g_dma_done = true;
    }
}

static uint32_t camera_dma_issue_chunk(void) {
    const uint32_t remaining = g_dma_length - g_dma_offset;
    const uint32_t chunk = remaining > CAMERA_READ_CHUNK ? CAMERA_READ_CHUNK : remaining;
    /* The burst read's dummy byte is emitted as a second instruction byte on
     * the first chunk, so the whole read is DMA with no FIFO access between. */
    const bool first = g_dma_offset == 0u;
    static am_hal_iom_transfer_t transaction;
    transaction = (am_hal_iom_transfer_t){
        .uPeerInfo.ui32SpiChipSelect = CAMERA_CS_CHANNEL,
        .ui32InstrLen = first ? 2u : 1u,
        .ui64Instr = first ? ((uint64_t)CAMERA_FIFO_BURST_READ << 8) : CAMERA_FIFO_BURST_READ,
        .ui32NumBytes = chunk,
        .eDirection = AM_HAL_IOM_RX,
        .pui32TxBuffer = NULL,
        .pui32RxBuffer = (uint32_t *)(g_dma_batch->data + g_dma_offset),
        .bContinue = false,
        .ui8RepeatCount = 0u,
        .ui8Priority = 1u,
        /* Pause the command queue at the end of the queued entries; without
         * this the IOM runs on into the unused buffer (observed as a FIFO
         * error followed by a bus fault in the HAL's error path). */
        .ui32PauseCondition = AM_HAL_IOM_PAUSE_DEFAULT,
        .ui32StatusSetClr = 0u,
    };
    g_dma_offset += chunk;
    return am_hal_iom_nonblocking_transfer(g_iom_handle, &transaction, camera_dma_complete, NULL);
}

/*
 * Start the FIFO read over DMA: the HAL runs one transaction at a time, so
 * each chunk (under the IOM transaction limit) is issued from the previous
 * chunk's completion interrupt.
 */
static bool camera_batch_read_start(camera_batch_t *batch, uint32_t length) {
    g_dma_start_cycles = camera_now_cycles();
    camera_iom_use_bulk_clock(true);
    g_dma_batch = batch;
    g_dma_length = length;
    g_dma_offset = 0u;
    g_dma_done = false;
    g_dma_status = AM_HAL_STATUS_SUCCESS;
    g_dma_active = true;
    (void)am_hal_iom_interrupt_clear(g_iom_handle, AM_HAL_IOM_INT_ALL);
    /* Only queue/DMA completion and errors: FUNDFL and IACC are raised
     * routinely by the blocking register transfers and are benign here. */
    (void)am_hal_iom_interrupt_enable(g_iom_handle, AM_HAL_IOM_INT_CQUPD | AM_HAL_IOM_INT_CQERR |
                                                        AM_HAL_IOM_INT_DCMP | AM_HAL_IOM_INT_DERR);
    NVIC_ClearPendingIRQ(CAMERA_IOM_IRQN);
    NVIC_EnableIRQ(CAMERA_IOM_IRQN);
    if (camera_dma_issue_chunk() != AM_HAL_STATUS_SUCCESS) {
        g_dma_active = false;
        NVIC_DisableIRQ(CAMERA_IOM_IRQN);
        (void)am_hal_iom_interrupt_disable(g_iom_handle, AM_HAL_IOM_INT_ALL);
        camera_iom_use_bulk_clock(false);
        return false;
    }
    return true;
}

/* Tear down the in-flight read; returns the HAL status of the transfer. */
static uint32_t camera_batch_read_finish(uint32_t *wire_us) {
    NVIC_DisableIRQ(CAMERA_IOM_IRQN);
    (void)am_hal_iom_interrupt_disable(g_iom_handle, AM_HAL_IOM_INT_ALL);
    (void)am_hal_iom_interrupt_clear(g_iom_handle, AM_HAL_IOM_INT_ALL);
    camera_iom_use_bulk_clock(false);
    /* The DMA wrote behind the cache: drop any stale lines over the batch. */
#if defined(__ARM_FEATURE_MVE)
    am_hal_cachectrl_range_t range = {
        .ui32StartAddr = (uint32_t)g_dma_batch->data,
        .ui32Size = (g_dma_length + 31u) & ~31u,
    };
    (void)am_hal_cachectrl_dcache_invalidate(&range, false);
#endif
    *wire_us = camera_elapsed_us(g_dma_start_cycles);
    g_dma_active = false;
    return g_dma_status;
}

/* Wait for an in-flight read to drain (used before IOM re-initialization). */
static void camera_dma_wait(void) {
    if (!g_dma_active) {
        return;
    }
    const uint32_t start = camera_now_cycles();
    while (!g_dma_done && camera_elapsed_us(start) < camera_batch_timeout_us()) {
        nsx_delay_us(CAMERA_BATCH_POLL_US);
    }
    uint32_t wire_us = 0u;
    (void)camera_batch_read_finish(&wire_us);
}

#if CAMERA_NEWEST_FRAME
/* True when batch a was triggered before batch b (cycle counts wrap). */
static bool camera_batch_older(const camera_batch_t *a, const camera_batch_t *b) {
    return (int32_t)(a->arm_cycles - b->arm_cycles) < 0;
}

/*
 * Where the next capture lands: a free buffer, else the one holding the older
 * frame, which is then stale. The camera keeps capturing, so the frame handed
 * out is at most about one capture cycle old instead of waiting in the FIFO.
 */
static camera_batch_t *camera_batch_read_target(void) {
    camera_batch_t *spare = &g_batches[g_deliver ^ 1u];
    camera_batch_t *current = &g_batches[g_deliver];
    if (spare->frames_left == 0u) {
        return spare;
    }
    if (current->frames_left == 0u) {
        return current;
    }
    camera_batch_t *older = camera_batch_older(current, spare) ? current : spare;
    g_stale_frames += older->frames_left;
    older->frames_left = 0u;
    return older;
}

/* Deliver from the newest ready batch; an older ready one is stale. */
static void camera_batch_select_newest(void) {
    camera_batch_t *current = &g_batches[g_deliver];
    camera_batch_t *spare = &g_batches[g_deliver ^ 1u];
    if (spare->frames_left == 0u) {
        return;
    }
    if (current->frames_left != 0u) {
        camera_batch_t *older = camera_batch_older(current, spare) ? current : spare;
        g_stale_frames += older->frames_left;
        older->frames_left = 0u;
        if (older == spare) {
            return;
        }
    }
    g_deliver ^= 1u;
    g_batch_delivered = 0u;
}
#endif

/*
 * If the in-flight trigger has completed and a buffer is free (newest-frame
 * mode: or holds an older frame), start reading the batch over DMA and re-arm
 * the camera when it lands. Errors are latched for camera_port_capture_jpeg()
 * to report.
 */
static void camera_batch_service(bool force) {
    if (g_dma_active) {
        if (!g_dma_done) {
            if (camera_elapsed_us(g_dma_start_cycles) > camera_batch_timeout_us()) {
                g_dma_done = true;
                g_dma_status = AM_HAL_STATUS_TIMEOUT;
            } else {
                return;
            }
        }
        camera_batch_t *batch = g_dma_batch;
        uint32_t wire_us = 0u;
        const uint32_t status = camera_batch_read_finish(&wire_us);
        if (status != AM_HAL_STATUS_SUCCESS) {
            camera_iom_degrade();
            g_batch_error = 4u;
            return;
        }
        const uint32_t frames = g_batch_trigger_frames;
        g_batch_span_estimate = g_dma_length / frames + 1024u;
        batch->frames = frames;
        batch->arm_cycles = g_batch_arm_cycles;
        batch->done_cycles = g_batch_done_cycles;
#if CAMERA_JIT_TRIGGER
        const uint32_t ready = camera_now_cycles();
        if (batch->done_cycles != 0u) {
            camera_jit_note_read(&g_jit, ready - batch->done_cycles);
        }
        g_jit_arm_pending = true;
#else
        camera_batch_arm();
        const uint32_t ready = camera_now_cycles();
#endif
        batch->interval_us =
            g_batch_last_ready_cycles == 0u
                ? 0u
                : (ready - g_batch_last_ready_cycles) / NSXV_CYCLES_PER_US / frames * 15u / 16u;
        g_batch_last_ready_cycles = ready;
        batch->ready_cycles = ready;
        batch->len = g_dma_length;
        batch->pos = 0u;
        batch->frames_left = frames;
        batch->wire_us = wire_us;
        return;
    }
#if CAMERA_JIT_TRIGGER
    if (g_jit_arm_pending && !g_batch_armed && !g_camera_busy &&
        camera_jit_arm_due(&g_jit, camera_now_cycles(),
                           g_batches[0].frames_left != 0u || g_batches[1].frames_left != 0u)) {
        g_camera_busy = true;
        camera_batch_arm();
        g_camera_busy = false;
        return;
    }
#endif
    if (!g_batch_armed || g_camera_busy) {
        return;
    }
    const uint32_t now = camera_now_cycles();
    if (!force && (now - g_batch_poll_cycles) < CAMERA_BATCH_POLL_US * NSXV_CYCLES_PER_US) {
        return;
    }
    g_batch_poll_cycles = now;
    g_camera_busy = true;
    /* Completion is noted even while the spare buffer is full: it dates the frames for the age report. */
    if (g_batch_done_cycles == 0u) {
        if (!camera_capture_done()) {
            if (camera_elapsed_us(g_batch_arm_cycles) > camera_batch_timeout_us()) {
                g_batch_armed = false;
                g_batch_error = 2u;
            }
            g_camera_busy = false;
            return;
        }
        g_batch_done_cycles = camera_now_cycles() | 1u;
#if CAMERA_JIT_TRIGGER
        camera_jit_note_frame_end(&g_jit, g_batch_done_cycles);
#endif
    }
#if CAMERA_NEWEST_FRAME
    camera_batch_t *target = camera_batch_read_target();
#else
    camera_batch_t *target = &g_batches[g_deliver ^ 1u];
    if (target->frames_left != 0u) {
        g_camera_busy = false;
        return;
    }
#endif
    g_batch_armed = false;
    const uint32_t length = cameraReadFifoLength(&g_camera);
    if (length < 128u || length > CAMERA_BATCH_BYTES) {
        /* Oversized (or empty) batch: shrink the next trigger. */
        g_batch_span_estimate = CAMERA_BATCH_BYTES;
        g_batch_error = 3u;
    } else if (!camera_batch_read_start(target, length)) {
        camera_iom_degrade();
        g_batch_error = 4u;
    }
    g_camera_busy = false;
}

/* Wait out any in-flight trigger and drop pending batches. */
static void camera_batch_discard(void) {
    camera_dma_wait();
    if (g_batch_armed) {
        const uint32_t start = camera_now_cycles();
        while (!camera_capture_done() &&
               camera_elapsed_us(start) < camera_batch_timeout_us()) {
            nsx_delay_us(CAMERA_BATCH_POLL_US);
        }
        g_batch_armed = false;
    }
    g_batches[0].frames_left = 0u;
    g_batches[1].frames_left = 0u;
    g_batch_last_ready_cycles = 0u;
    g_batch_error = 0u;
#if CAMERA_JIT_TRIGGER
    g_jit_arm_pending = false;
    camera_jit_reset_requests(&g_jit);
#endif
}

static bool camera_batch_next_frame(
    const camera_batch_t *batch, uint32_t *start, uint32_t *length) {
    return jpeg_scan_next(batch->data, batch->len, batch->pos, start, length);
}

/*
 * Capture one frame synchronously through the bulk path and check that it
 * parses as a complete JPEG. Leaves the batch engine idle.
 */
static bool camera_batch_validate(void) {
    camera_batch_arm_frames(1u);
    const uint32_t start = camera_now_cycles();
    while (!camera_capture_done()) {
        if (camera_elapsed_us(start) > CAMERA_CAPTURE_TIMEOUT_US) {
            g_batch_armed = false;
            return false;
        }
        nsx_delay_us(CAMERA_BATCH_POLL_US);
    }
    g_batch_armed = false;
    camera_batch_t *batch = &g_batches[0];
    const uint32_t length = cameraReadFifoLength(&g_camera);
    uint32_t wire_us = 0u;
    if (length < 128u || length > CAMERA_BATCH_BYTES ||
        !camera_batch_read(batch->data, length, &wire_us)) {
        return false;
    }
    batch->len = length;
    batch->pos = 0u;
    uint32_t frame_start = 0u;
    uint32_t frame_length = 0u;
    const bool ok = camera_batch_next_frame(batch, &frame_start, &frame_length);
    batch->len = 0u;
    return ok;
}

/* Repeated unparseable batches at the bulk clock: step the bulk clock down. */
static void camera_bulk_note_failure(void) {
    if (++g_bulk_failures < CAMERA_BULK_FAILURE_LIMIT ||
        g_bulk_clock_index <= g_clock_index) {
        return;
    }
    g_bulk_failures = 0u;
    --g_bulk_clock_index;
    (void)camera_iom_prepare_bulk_clock();
}

static void camera_batch_idle(camera_port_idle_cb_t idle_cb) {
    if (idle_cb != NULL) {
        idle_cb();
    } else {
        nsx_delay_us(CAMERA_BATCH_POLL_US);
    }
}

/* ---------------------------------------------------------------------- */
/* Sensor setup and public API                                            */
/* ---------------------------------------------------------------------- */

/* Program JPEG + resolution the way takePicture() would, minus the capture. */
static bool camera_configure_format(void) {
    if (g_camera.currentPixelFormat != CAM_IMAGE_PIX_FMT_JPG) {
        writeReg(&g_camera, CAMERA_REG_FORMAT, CAM_IMAGE_PIX_FMT_JPG);
        if (waitI2cIdle(&g_camera) != 0u) {
            return false;
        }
        g_camera.currentPixelFormat = CAM_IMAGE_PIX_FMT_JPG;
    }
    if (g_camera.currentPictureMode != CAM_IMAGE_MODE_QVGA) {
        /* Capture (not video) mode. */
        writeReg(&g_camera, CAMERA_REG_CAPTURE_RESOLUTION, CAM_IMAGE_MODE_QVGA);
        if (waitI2cIdle(&g_camera) != 0u) {
            return false;
        }
        g_camera.currentPictureMode = CAM_IMAGE_MODE_QVGA;
    }
    return true;
}

static bool camera_configure_stream(void) {
    /* Driver bookkeeping is stale after a sensor reset: force re-programming. */
    g_camera.currentPixelFormat = CAM_IMAGE_PIX_FMT_NONE;
    g_camera.currentPictureMode = CAM_IMAGE_MODE_NONE;
    if (!camera_configure_format()) {
        return false;
    }
    /* Smaller JPEGs shorten the FIFO read, which bounds the frame rate. */
    if (setImageQuality(&g_camera, LOW_QUALITY) != CAM_ERR_SUCCESS) {
        return false;
    }
    const uint32_t chip_id = (camera_read_sensor_reg(OV5640_REG_CHIP_ID_HIGH) << 8) |
                             camera_read_sensor_reg(OV5640_REG_CHIP_ID_LOW);
    if (chip_id != OV5640_CHIP_ID) {
        return true;
    }
    return camera_write_sensor_reg(OV5640_REG_SC_PLL_CTRL1,
                                   OV5640_SC_PLL_CTRL1_60FPS) &&
           camera_write_sensor_reg(OV5640_REG_VFIFO_XSIZE_HIGH,
                                   (uint8_t)(OV5640_VFIFO_XSIZE >> 8)) &&
           camera_write_sensor_reg(OV5640_REG_VFIFO_XSIZE_LOW,
                                   (uint8_t)(OV5640_VFIFO_XSIZE & 0xFFu));
}

static bool camera_sensor_begin(void) {
    g_camera = createArducamCamera(CAMERA_CS_CHANNEL);
    for (uint32_t attempt = 0u; attempt < CAMERA_BEGIN_ATTEMPTS; ++attempt) {
        nsx_delay_us(CAMERA_RETRY_DELAY_US);
        if (begin(&g_camera) == CAM_ERR_SUCCESS) {
            lowPowerOff(&g_camera);
            nsx_delay_us(10000u);
            return true;
        }
        lowPowerOff(&g_camera);
    }
    return false;
}

static void camera_batch_reset(void) {
    g_batch_armed = false;
    g_batches[0].frames_left = 0u;
    g_batches[1].frames_left = 0u;
    g_batch_last_ready_cycles = 0u;
    g_batch_error = 0u;
#if CAMERA_JIT_TRIGGER
    g_jit_arm_pending = false;
    camera_jit_reset_requests(&g_jit);
    camera_jit_reset_phase(&g_jit);
#endif
}

#if CAMERA_JIT_TRIGGER
/*
 * Measure the sensor's frame period and arm window: back-to-back one-frame captures, each armed a little later
 * after the previous one completed, polled closely. Leaves the batch engine idle; on failure the trigger stays
 * continuous (g_jit.frame_cycles == 0).
 */
static void camera_jit_setup(void) {
    camera_jit_init(&g_jit, CAMERA_JIT_SLACK_MIN_US * NSXV_CYCLES_PER_US, CAMERA_JIT_SLACK_MAX_US * NSXV_CYCLES_PER_US,
                    CAMERA_JIT_MAX_GAP_US * NSXV_CYCLES_PER_US);
    uint32_t done[CAMERA_JIT_CALIBRATION_CAPTURES];
    uint32_t armed[CAMERA_JIT_CALIBRATION_CAPTURES];
    for (uint32_t i = 0u; i < CAMERA_JIT_CALIBRATION_CAPTURES; ++i) {
        if (i > 0u) {
            const uint32_t delay_us = i * CAMERA_JIT_CALIBRATION_STEP_US;
            while (camera_elapsed_us(done[i - 1u]) < delay_us) {
            }
        }
        camera_batch_arm_frames(1u);
        armed[i] = g_batch_arm_cycles;
        while (!camera_capture_done()) {
            if (camera_elapsed_us(armed[i]) > camera_batch_timeout_us()) {
                g_batch_armed = false;
                return;
            }
        }
        done[i] = camera_now_cycles();
    }
    g_batch_armed = false;
    (void)camera_jit_calibrate(&g_jit, done, armed, CAMERA_JIT_CALIBRATION_CAPTURES,
                               CAMERA_JIT_MIN_FRAME_US * NSXV_CYCLES_PER_US,
                               CAMERA_JIT_MAX_FRAME_US * NSXV_CYCLES_PER_US);
}
#endif

uint32_t camera_port_init(void) {
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;

    camera_batch_reset();
    if (am_hal_pwrctrl_periph_enable(CAMERA_IOM_POWER) !=
        AM_HAL_STATUS_SUCCESS) {
        g_init_stage = CAMERA_STAGE_IOM_INIT;
        return 3u;
    }
    /* Let the camera module finish its own power-on before probing. */
    nsx_delay_us(100000u);
    bool clock_selected = false;
    for (uint32_t attempt = 0u; attempt < CAMERA_PROBE_ATTEMPTS; ++attempt) {
        if (camera_iom_select_clock()) {
            clock_selected = true;
            break;
        }
        nsx_delay_us(CAMERA_RETRY_DELAY_US);
    }
    if (!clock_selected) {
        /* Encode stage + last probe byte so the web log pinpoints failure. */
        return 0x03000000u | ((uint32_t)g_init_stage << 16) |
               ((uint32_t)g_clock_ladder[g_clock_index].frequency_hz /
                1000000u << 8) |
               g_probe_value;
    }

    g_init_stage = CAMERA_STAGE_SENSOR_INIT;
    if (!camera_sensor_begin()) {
        return 4u;
    }
    if (!camera_configure_stream()) {
        return 5u;
    }
    /* Faster FIFO bursts only if a real frame survives them. The first
     * capture after a warm reset occasionally fails to parse, so allow a
     * couple of attempts before settling for the register clock. */
    g_bulk_clock_index = CAMERA_BULK_CLOCK_DEFAULT;
    bool bulk_ok = false;
    for (uint32_t attempt = 0u; attempt < 3u && !bulk_ok; ++attempt) {
        bulk_ok = camera_iom_prepare_bulk_clock() && camera_batch_validate();
    }
    if (!bulk_ok) {
        g_bulk_clock_index = g_clock_index;
        (void)camera_iom_prepare_bulk_clock();
    }
#if CAMERA_JIT_TRIGGER
    camera_jit_setup();
#endif
    g_init_stage = CAMERA_STAGE_READY;
    return 0u;
}

uint32_t camera_port_recover(void) {
    camera_batch_reset();
    if (camera_iom_init(&g_clock_ladder[g_clock_index]) !=
        AM_HAL_STATUS_SUCCESS) {
        return 1u;
    }
    lowPowerOff(&g_camera);
    if (reset(&g_camera) != CAM_ERR_SUCCESS) {
        return 1u;
    }
    if (begin(&g_camera) != CAM_ERR_SUCCESS) {
        return 2u;
    }
    lowPowerOff(&g_camera);
    if (!camera_configure_stream()) {
        return 3u;
    }
    return 0u;
}

void camera_port_service(void) {
    camera_batch_service(false);
}

bool camera_port_frame_ready(void) {
    const camera_batch_t *batch = &g_batches[g_deliver];
    if (batch->frames_left != 0u) {
        return batch->interval_us == 0u ||
               camera_elapsed_us(batch->ready_cycles) >=
                   g_batch_delivered * batch->interval_us;
    }
    return g_batches[g_deliver ^ 1u].frames_left != 0u;
}

void camera_port_discard(void) {
    if (!g_camera_busy) {
        camera_batch_discard();
    }
}

uint8_t camera_port_transport(void) {
    return NSXV_CAMERA_TRANSPORT_IOM0_DMA;
}

uint32_t camera_port_bus_hz(void) {
    /* Frame data moves at the bulk clock when it is active. */
    const uint32_t index =
        g_clkcfg_bulk != 0u ? g_bulk_clock_index : g_clock_index;
    return g_clock_ladder[index].frequency_hz;
}

uint32_t camera_port_transfer_errors(void) {
    return g_transfer_errors;
}

uint32_t camera_port_last_frame_age_us(void) {
    return g_last_frame_age_us;
}

uint32_t camera_port_stale_frames(void) {
    return g_stale_frames;
}

uint8_t camera_port_init_stage(void) {
    return g_init_stage;
}

uint8_t camera_port_mapping(void) {
    return CAMERA_MAPPING_NATIVE;
}

uint8_t camera_port_probe_value(void) {
    return g_probe_value;
}

uint32_t camera_port_capture_jpeg(
    uint8_t *buffer,
    uint32_t capacity,
    uint32_t *frame_bytes,
    uint32_t *capture_us,
    uint32_t *transfer_us,
    camera_port_idle_cb_t idle_cb,
    camera_port_progress_cb_t progress_cb) {
    if (buffer == NULL || capacity == 0u || frame_bytes == NULL ||
        capture_us == NULL || transfer_us == NULL) {
        return 1u;
    }
    const uint32_t wait_start = camera_now_cycles();
    uint32_t wire_us = 0u;
    camera_batch_t *batch = &g_batches[g_deliver];
#if CAMERA_NEWEST_FRAME
    camera_batch_service(false);
    camera_batch_select_newest();
    batch = &g_batches[g_deliver];
    wire_us = batch->wire_us;
#if CAMERA_JIT_TRIGGER
    camera_jit_note_request(&g_jit, wait_start, batch->frames_left != 0u);
#endif
#else
    if (batch->frames_left != 0u && batch->interval_us != 0u) {
        /* Pace delivery across the batch period instead of bursting. */
        const uint32_t due_us = g_batch_delivered * batch->interval_us;
        while (batch->frames_left != 0u &&
               camera_elapsed_us(batch->ready_cycles) < due_us) {
            camera_batch_service(false);
            camera_batch_idle(idle_cb);
        }
    }
#endif
    /*
     * Also reached when idle_cb discarded the batch during pacing (a stream
     * restart): its frames must not be delivered, so wait for a fresh one.
     */
    while (batch->frames_left == 0u) {
        camera_batch_t *spare = &g_batches[g_deliver ^ 1u];
        if (spare->frames_left != 0u) {
            g_deliver ^= 1u;
            batch = spare;
            g_batch_delivered = 0u;
            wire_us = batch->wire_us;
            break;
        }
        if (g_batch_error != 0u) {
            const uint32_t error = g_batch_error;
            g_batch_error = 0u;
            return error;
        }
        /* A DMA read owns the bus until it lands; re-arming happens then. */
        if (!g_batch_armed && !g_dma_active) {
            if (!camera_configure_format()) {
                return 2u;
            }
            camera_batch_arm();
        }
        camera_batch_service(true);
        if (camera_elapsed_us(wait_start) > camera_batch_timeout_us()) {
            return 2u;
        }
        camera_batch_idle(idle_cb);
    }
#if CAMERA_NEWEST_FRAME
    /* The frame may have landed in this buffer rather than the spare one. */
    wire_us = batch->wire_us;
#endif
    const uint32_t waited_us = camera_elapsed_us(wait_start);

    uint32_t start = 0u;
    uint32_t length = 0u;
    if (!camera_batch_next_frame(batch, &start, &length)) {
        batch->frames_left = 0u;
        camera_bulk_note_failure();
        return 5u;
    }
#if CAMERA_NEWEST_FRAME
    /* Skip to the batch's last (newest) frame. */
    while (batch->frames_left > 1u) {
        batch->pos = start + length;
        --batch->frames_left;
        ++g_stale_frames;
        if (!camera_batch_next_frame(batch, &start, &length)) {
            batch->frames_left = 0u;
            camera_bulk_note_failure();
            return 5u;
        }
    }
#endif
    g_bulk_failures = 0u;
    /* Frame k of n ended about (k + 1) / n of the way from the trigger to the capture's completion. */
    const uint32_t index = batch->frames - batch->frames_left;
    uint32_t captured = batch->ready_cycles;
    if (batch->done_cycles != 0u && batch->frames != 0u && index < batch->frames) {
        captured = batch->arm_cycles + (batch->done_cycles - batch->arm_cycles) / batch->frames * (index + 1u);
    }
    g_last_frame_age_us = camera_elapsed_us(captured);

    batch->pos = start + length;
    --batch->frames_left;
    ++g_batch_delivered;
    if (length > capacity) {
        return 3u;
    }
    memcpy(buffer, batch->data + start, length);
    camera_iom_promote();
    if (progress_cb != NULL) {
        progress_cb(length, length);
    }
    *frame_bytes = length;
    *capture_us = waited_us;
    *transfer_us = wire_us;
    return 0u;
}
