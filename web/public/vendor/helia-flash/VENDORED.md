# helia-flash (vendored)

Browser J-Link flashing for the web page's Set up board dialog. Built with `npm ci && npm run build` from AmbiqAI helia-flash at
commit `0782b74`, which includes the Apollo330P fixes (AmbiqAI/helia-flash#6); licensed under Apache-2.0
(`LICENSE`), with the notices in `NOTICE` and `THIRD_PARTY_NOTICES.md`.

| File | SHA-256 |
|---|---|
| `index.js` | `d710914e89370804a8d21d0707d807577d61e35f039e65fd5c84af5dffbf74ae` |
| `chunks/chunk-EOBTQM7Z.js` | `cbb6ab76769762530433fbbae6ec77890d380b9f213336212caf58ecbf6908f3` |

## Local patch

`index.js` imports the chunk with `?v=dev`, which the Pages workflow stamps with the commit, so browsers do not keep
a stale chunk. The chunk is the upstream build unchanged.

The device catalog in these files includes flash-algorithm data extracted from AmbiqMicro.Apollo_DFP 1.6.0;
`THIRD_PARTY_NOTICES.md` describes its provenance and redistribution terms.

To update: build helia-flash, copy `dist/index.js`, `dist/chunks/chunk-*.js`, `LICENSE`, `NOTICE` and
`THIRD_PARTY_NOTICES.md`, add `?v=dev` to the chunk import in `index.js`, then update the commit and the hashes
above.
