# Third-party notices

Mureka-Sampler's own source code is licensed under the Mozilla Public License, v. 2.0
(see `LICENSE`, which is the unmodified canonical MPL-2.0 text).

    Copyright (c) 2026 Kakaru

The copyright notice lives in the SPDX header of every file we author rather than in
`LICENSE`, so that the license text stays byte-identical to the upstream template.

The components below are third-party works vendored in this repository; each keeps its
own license, and MPL-2.0 permits distributing them together as a Larger Work
(MPL-2.0 §3.3). Files we did not author are not relicensed by us.

| component | path | license |
|---|---|---|
| ggml | `third_party/ggml/` (git submodule) | MIT |
| pocketfft | `third_party/pocketfft/` | BSD-3-Clause |
| local ggml patches | `patches/*.patch` | MPL-2.0 (they are our own diffs; the patched ggml files remain MIT) |

Not vendored, only referenced by optional benchmark tooling under `bench/` (not part of
the build): VkFFT and the SoulX-Singer reference implementation, each fetched separately
by the user under its own terms.

## ggml

`third_party/ggml/` is a git submodule of [ggml](https://github.com/ggml-org/ggml),
licensed under the MIT licence.

## pocketfft

`third_party/pocketfft/` vendors `pocketfft_hdronly.h` from
[pocketfft](https://github.com/mreineck/pocketfft), pinned at commit
`32424d2067c2e8043dc646a4e49754b2b40cc549` (`cpp` branch). It is the header-only
mixed-radix FFT used by the mel front end (`r2c`). Licensed under the 3-clause BSD
licence; the full text is in `third_party/pocketfft/LICENSE.md`.

Copyright (C) 2010-2018 Max-Planck-Society. All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this
   list of conditions and the following disclaimer in the documentation and/or
   other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors may
   be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY
EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT
NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

