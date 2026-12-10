/* SPDX-License-Identifier: MPL-2.0
 * Copyright (c) 2026 Kakaru
 * This Source Code Form is subject to the terms of the Mozilla Public License,
 * v. 2.0. If a copy of the MPL was not distributed with this file, You can
 * obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Stable C ABI for the Mureka-Sampler inference service. See docs/API.md.
 *
 * Design note: every call crosses the boundary as a UTF-8 JSON string. Struct
 * layouts never enter the ABI, so growing the parameter set never breaks binary
 * compatibility -- only a change to this *set of functions* bumps SVS_ABI_VERSION.
 * A replacement implementation in any language only has to export the six symbols
 * below with these semantics.
 *
 * Threading: one handle allows one svs_synthesize at a time. Serialize externally or
 * open several handles. Returned strings are owned by the library until
 * svs_free_string. Input strings are never retained. No C++ exception may cross here.
 */
#ifndef SVS_CAPI_H
#define SVS_CAPI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  define SVS_API __declspec(dllexport)
#else
#  define SVS_API __attribute__((visibility("default")))
#endif

#define SVS_ABI_VERSION 1

/* ABI version compiled into the library. Compare before relying on it. */
SVS_API uint32_t svs_abi_version(void);

/* Static self-description: API version, capabilities, build info. JSON.
 * Caller must svs_free_string() the result. */
SVS_API char * svs_manifest(void);

/* Open an instance (loads the model). config_json: see docs/API.md section 3.
 * Returns NULL on failure and writes a JSON error object into *err (which the
 * caller must svs_free_string()). */
SVS_API void * svs_open(const char * config_json, char ** err);

/* Close an instance. NULL is a no-op. */
SVS_API void svs_close(void * handle);

/* Synthesize once, synchronously. request_json: docs/API.md section 4.
 * Always returns JSON ({"ok":false,...} on failure); never NULL unless out of
 * memory. Caller must svs_free_string() the result. */
SVS_API char * svs_synthesize(void * handle, const char * request_json);

/* Free any string returned by this library. NULL is a no-op. */
SVS_API void svs_free_string(char * s);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SVS_CAPI_H */
