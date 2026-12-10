// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The handful of places where Windows and POSIX spell the same operation differently.
// Everything here is used by code that has to build on both; the Linux CI job exists
// because development happened on MSVC first and these leaked in unnoticed
// (_fseeki64/_ftelli64 are Microsoft extensions with no POSIX equivalent by that name).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if !defined(_WIN32)
#  include <sys/types.h>   // off_t
#endif

namespace svs {

// 64-bit file positioning. Large model files rule out the 32-bit long versions.
#if defined(_WIN32)
inline int fseek64(FILE * f, int64_t offset, int whence) { return _fseeki64(f, offset, whence); }
inline int64_t ftell64(FILE * f) { return _ftelli64(f); }
#else
inline int fseek64(FILE * f, int64_t offset, int whence) {
    return fseeko(f, static_cast<off_t>(offset), whence);
}
inline int64_t ftell64(FILE * f) { return static_cast<int64_t>(ftello(f)); }
#endif

// Set an environment variable for this process. Overwrites if present.
inline void set_env(const char * key, const char * value) {
#if defined(_WIN32)
    _putenv_s(key, value);
#else
    setenv(key, value, 1);
#endif
}

} // namespace svs
