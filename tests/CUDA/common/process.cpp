// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "runner.h"

#if NCNN_CUDA
#ifdef _WIN32
#include <process.h>
#include <windows.h>
#else
#include <cerrno>
#include <spawn.h>
#include <sys/wait.h>
extern char** environ;
#endif

namespace cuda_test {

// No shell interpolation. One operator per worker isolates GPU state,
// process-local options and failures from all remaining suites.
long long run_suite_process(const char* executable, const char* suite, const std::string& dir, const RunOptions& opt)
{
    const std::string mode = std::to_string(unsigned(opt.details) + 2u * unsigned(opt.strict));
    const std::string mask = std::to_string(opt.mask);
    const std::string seed = std::to_string(opt.seed);
#ifdef _WIN32
    std::wstring path(32768, L'\0');
    DWORD length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (!length || length == path.size()) return -1;
    path.resize(length);
    const std::wstring name(suite, suite + std::char_traits<char>::length(suite));
    const std::wstring folder(dir.begin(), dir.end()), rng(seed.begin(), seed.end());
    const std::wstring option_flags(mode.begin(), mode.end());
    const std::wstring flags(mask.begin(), mask.end());
    const wchar_t* args[] = {L"cuda-suite", L"--worker", name.c_str(), folder.c_str(), rng.c_str(), option_flags.c_str(), flags.c_str(), nullptr};
    return _wspawnv(_P_WAIT, path.c_str(), args);
#else
    const char* args[] = {executable, "--worker", suite, dir.c_str(), seed.c_str(), mode.c_str(), mask.c_str(), nullptr};
    pid_t child;
    if (posix_spawnp(&child, executable, nullptr, nullptr, const_cast<char**>(args), environ) != 0) return -1;
    int status;
    while (waitpid(child, &status, 0) < 0) { if (errno != EINTR) return -1; }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
#endif
}

} // namespace cuda_test
#endif // NCNN_CUDA
