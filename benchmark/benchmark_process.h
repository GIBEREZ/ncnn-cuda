// SPDX-License-Identifier: BSD-3-Clause
#ifndef NCNN_BENCHMARK_PROCESS_H
#define NCNN_BENCHMARK_PROCESS_H
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

// Keep backend failures isolated from the benchmark table.
inline bool run_benchmark_process(const std::filesystem::path& exe, const std::string& args, std::string& output)
{
    SECURITY_ATTRIBUTES security = {sizeof(security), NULL, TRUE};
    HANDLE reader, writer;
    if (!CreatePipe(&reader, &writer, &security, 0))
        return false;
    if (!SetHandleInformation(reader, HANDLE_FLAG_INHERIT, 0))
    {
        CloseHandle(reader);
        CloseHandle(writer);
        return false;
    }
    HANDLE nul = CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &security, OPEN_EXISTING, 0, NULL);
    STARTUPINFOW startup = {};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = startup.hStdError = nul;
    startup.hStdOutput = writer;
    PROCESS_INFORMATION proc = {};
    std::wstring command = L"\"" + exe.wstring() + L"\" " + std::wstring(args.begin(), args.end());
    BOOL started = CreateProcessW(exe.c_str(), command.data(), NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &startup, &proc);
    CloseHandle(writer);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (started)
    {
        char buffer[1024];
        DWORD count;
        while (ReadFile(reader, buffer, sizeof(buffer), &count, NULL) && count)
            output.append(buffer, count);
    }
    CloseHandle(reader);
    if (!started) return false;
    WaitForSingleObject(proc.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(proc.hProcess, &code);
    CloseHandle(proc.hThread);
    CloseHandle(proc.hProcess);
    return code == 0;
}
#endif
