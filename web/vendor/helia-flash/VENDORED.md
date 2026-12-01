# helia-flash (vendored)

Browser J-Link flashing for the web page's Step 1. Built from AmbiqAI helia-flash at commit `0cb2e71`, with the
local patches below; licensed under Apache-2.0 (`LICENSE`), with the notices in `NOTICE` and
`THIRD_PARTY_NOTICES.md`.

| File | SHA-256 |
|---|---|
| `index.js` | `e06bf020fc59cafe63a0144d7d500a35733999f8242cf01c7f8f93f5907c9d96` |
| `chunks/chunk-ZHP422AV.js` | `547561004394310bc4ad93cf7f9a684d02c4dea1242485b6dc8d19d8c36d9ea2` |

## Local patches

Needed to flash the Apollo330P EVB while an application runs on it (`CmsisFlmRunner` in the chunk):

1. `prepareTarget` powers the boot ROM up on AP3* parts too (PWRCTRL at `0x4000C000`; AP5* parts use
   `0x40021000`). The application powers the ROM down, and the flash algorithm calls into it; without the ROM the
   erase hangs ("Flash algorithm timed out after 1000 ms").
2. `resetAndHalt` resets the chip and halts it in the boot ROM before the algorithm is loaded, so the algorithm does
   not inherit the application's clocks, caches and running peripherals (an intermittent HardFault inside the ROM).
   The reset drops the SWD link; the debug port is re-initialized, retrying every 5 ms.
3. After flashing, `DHCSR.C_MASKINTS` is cleared before the reset and the core is released from debug. The bit
   survives the reset, and the new firmware otherwise boots with its interrupts masked.
4. `index.js` imports the chunk with `?v=dev`, which the Pages workflow stamps with the commit, so browsers do not
   keep a stale chunk.

Tested on the Apollo330P EVB only. These patches belong upstream in AmbiqAI/helia-flash.

The device catalog in these files includes flash-algorithm data extracted from AmbiqMicro.Apollo_DFP 1.6.0;
`THIRD_PARTY_NOTICES.md` describes its provenance and redistribution terms.

To update: copy `index.js`, `chunks/`, `LICENSE`, `NOTICE` and `THIRD_PARTY_NOTICES.md` from a helia-flash build,
re-apply the patches above that upstream does not have, then update the commit and the hashes above.
