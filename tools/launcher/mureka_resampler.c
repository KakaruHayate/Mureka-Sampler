/*
 * SPDX-License-Identifier: MPL-2.0
 * Copyright (c) 2026 Kakaru
 *
 * mureka-resampler.exe -- minimal Windows launcher for the P0 Mureka-Sampler.
 *
 * OpenUtau calls external resamplers/wavtools by absolute path with UTAU's
 * positional protocol.  The P0 sampler is a Python program, so this shim only
 * forwards the *raw, unmodified* command line to:
 *
 *     <python> "<repo>/tools/mureka_sampler.py" <original argv...>
 *
 * It is deliberately tiny and does not parse any UTAU argument: role selection
 * (13-arg resampler vs 4+11-token wavtool) happens in Python, exactly as it does
 * when you invoke `python tools/mureka_sampler.py` directly.
 *
 * The command line is taken from GetCommandLineW() and handed to
 * CreateProcessW(), so Unicode paths (CJK voicebank/song names) survive even
 * when OpenUtau's ANSI batch script would otherwise mangle them.
 *
 * Environment:
 *   MUREKA_PYTHON       python executable to use (default: "python" from PATH)
 *   MUREKA_SAMPLER_PY   path to mureka_sampler.py (default: <exe_dir>\..\mureka_sampler.py)
 *
 * Exit code = child exit code; 127 means "could not start python".
 *
 * Build with `tools/build_launcher.ps1` (gcc or MSVC).  The P0 prototype is
 * allowed to depend on a local CPython install; statically linking the Python
 * runtime is a P1/P2 decision.
 */
#define WIN32_LEAN_AND_MEAN
#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#include <windows.h>
#include <stdio.h>
#include <wchar.h>
#include <stdlib.h>

static const wchar_t *skip_argv0(const wchar_t *cmd)
{
    const wchar_t *p = cmd;
    while (*p == L' ' || *p == L'\t')
        ++p;
    if (*p == L'"') {
        ++p;
        while (*p && *p != L'"')
            ++p;
        if (*p == L'"')
            ++p;
    } else {
        while (*p && *p != L' ' && *p != L'\t')
            ++p;
    }
    while (*p == L' ' || *p == L'\t')
        ++p;
    return p;
}

static int get_exe_dir(wchar_t *buf, DWORD n)
{
    DWORD len = GetModuleFileNameW(NULL, buf, n);
    if (len == 0 || len >= n)
        return 0;
    while (len > 0 && buf[len - 1] != L'\\' && buf[len - 1] != L'/')
        --len;
    buf[len ? len - 1 : 0] = L'\0';
    return 1;
}

static const wchar_t *env_or(const wchar_t *name, const wchar_t *dflt)
{
    static wchar_t value[32768];
    DWORD n = GetEnvironmentVariableW(name, value, 32768);
    if (n == 0 || n >= 32768)
        return dflt;
    return value;
}

int wmain(int argc, wchar_t **argv)
{
    (void)argc;
    (void)argv;

    const wchar_t *rest = skip_argv0(GetCommandLineW());

    wchar_t exe_dir[MAX_PATH * 4];
    wchar_t script[MAX_PATH * 4];
    const wchar_t *python_env = env_or(L"MUREKA_PYTHON", NULL);
    const wchar_t *script_env = env_or(L"MUREKA_SAMPLER_PY", NULL);

    if (script_env) {
        wcscpy_s(script, MAX_PATH * 4, script_env);
    } else {
        if (!get_exe_dir(exe_dir, MAX_PATH * 4)) {
            fwprintf(stderr, L"mureka-resampler: cannot determine exe directory\n");
            return 127;
        }
        swprintf_s(script, MAX_PATH * 4, L"%ls\\..\\mureka_sampler.py", exe_dir);
    }

    const wchar_t *python = python_env ? python_env : L"python";

    size_t cap = wcslen(python) + wcslen(script) + wcslen(rest) + 64;
    wchar_t *cmdline = (wchar_t *)malloc(cap * sizeof(wchar_t));
    if (!cmdline) {
        fwprintf(stderr, L"mureka-resampler: out of memory\n");
        return 127;
    }
    swprintf_s(cmdline, cap, L"\"%ls\" \"%ls\" %ls", python, script, rest);

    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    si.cb = sizeof(si);
    ZeroMemory(&pi, sizeof(pi));

    if (!CreateProcessW(NULL, cmdline, NULL, NULL, TRUE, CREATE_UNICODE_ENVIRONMENT,
                        NULL, NULL, &si, &pi)) {
        fwprintf(stderr,
                 L"mureka-resampler: could not start python (%ls), GetLastError=%lu\n"
                 L"  set MUREKA_PYTHON to the full python.exe path, or run\n"
                 L"  python tools/mureka_sampler.py <args...> directly.\n",
                 python, (unsigned long)GetLastError());
        free(cmdline);
        return 127;
    }

    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 0;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    free(cmdline);
    return (int)code;
}
