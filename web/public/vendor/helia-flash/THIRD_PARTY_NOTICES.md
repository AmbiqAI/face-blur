# Third-party notices

## Ambiq Apollo Device Family Pack

The generated device catalog in this package contains flash algorithm data
extracted from `AmbiqMicro.Apollo_DFP.1.6.0.pack`, published by Ambiq Micro,
Inc. The source archive SHA-256 is
`4af5ead00786b6416dff699ee62433abd7b09d12768db8735f3962abeae503f2`.

The pack's SVD files contain a BSD-3-Clause-style redistribution notice, but
the pack does not include an explicit license notice covering the FLM binary
files. Stable production publishing is therefore blocked until the package
owner records explicit redistribution approval for the generated FLM
payloads. The internal PoC prerelease proceeds at the project owner's direction
under the working assumption described in `POC_NOTICE.md`; that assumption is
not a legal determination or permission for external redistribution.

## pyOCD

Parts of the ADI and CMSIS flash algorithm design were derived from or
informed by pyOCD. pyOCD is licensed under the Apache License, Version 2.0.

## libjaylink

The J-Link USB wire protocol implementation was informed by libjaylink as a
reverse-engineered protocol reference. Consult the libjaylink project for its
license and attribution requirements.
