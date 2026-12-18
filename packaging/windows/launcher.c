/* "OCR Manager.exe": starts the bundled interpreter on the bundled sources.
 *
 * A GUI-subsystem program, so no console window opens. It sets what every
 * launcher sets (see packaging/build.py): OCR_MANAGER_BUNDLE=<its folder>,
 * <its folder>\bin first on PATH (ffmpeg, ffprobe), then runs
 *
 *     python\pythonw.exe -s -E -B -X utf8 src\main.py <arguments>
 *
 * The arguments are passed through exactly as they were given: the rest of
 * the command line after the program name, so no re-quoting can go wrong.
 * It waits for the app and returns its exit code.
 *
 * The same executable is copied outside the bundle and started with
 *
 *     update-helper.exe --apply <new bundle> <installed bundle> <parent pid>
 *                       <log file> [--no-launch]
 *
 * as the silent self-update helper. The app starts it while the old bundle is
 * still installed; it waits for that process to exit, renames the installed
 * folder aside, renames the complete staged bundle into its place, and starts
 * the new OCR Manager.exe. All of it is Win32 file and process work, so there
 * is no PowerShell window, installer window or console to flash up. A failed
 * swap puts the old folder back and starts it again.
 *
 * Built by packaging/build.py with MSVC:
 *     rc launcher.rc && cl /DUNICODE launcher.c launcher.res /link /SUBSYSTEM:WINDOWS
 *         user32.lib shell32.lib
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <wchar.h>

#define NO_CONSOLE_WINDOW 0x08000000u
#define HELPER_WAIT_MS 180000u
#define SWAP_RETRY_MS 10000u
#define MAX_TEXT 32768

static int fail(const wchar_t *what, const wchar_t *detail)
{
    wchar_t text[2048];
    DWORD code = GetLastError();
    _snwprintf_s(text, _countof(text), _TRUNCATE,
                 L"%s\n\n%s\n\n(Windows error %lu)", what, detail ? detail : L"", code);
    MessageBoxW(NULL, text, L"OCR Manager", MB_ICONERROR | MB_OK);
    return 1;
}

/* The command line after argv[0], by CommandLineToArgvW's rule for the
 * program name: a quoted run up to the closing quote, else up to whitespace. */
static const wchar_t *arguments(const wchar_t *cmd)
{
    if (*cmd == L'"') {
        for (cmd++; *cmd && *cmd != L'"'; cmd++)
            ;
        if (*cmd)
            cmd++;
    } else {
        while (*cmd && *cmd != L' ' && *cmd != L'\t')
            cmd++;
    }
    while (*cmd == L' ' || *cmd == L'\t')
        cmd++;
    return cmd;
}

static void write_log(const wchar_t *path, const wchar_t *format, ...)
{
    HANDLE file;
    wchar_t text[2048];
    char utf8[6144];
    int wide_length, bytes;
    DWORD written;
    va_list args;

    if (!path || !*path)
        return;
    va_start(args, format);
    _vsnwprintf_s(text, _countof(text), _TRUNCATE, format, args);
    va_end(args);
    wide_length = (int)wcslen(text);
    if (wide_length > 0 && wide_length + 2 < (int)_countof(text)) {
        text[wide_length] = L'\r';
        text[wide_length + 1] = L'\n';
        text[wide_length + 2] = L'\0';
    }
    bytes = WideCharToMultiByte(CP_UTF8, 0, text, -1, utf8, (int)sizeof(utf8), NULL, NULL);
    if (bytes <= 1)
        return;
    file = CreateFileW(path, FILE_APPEND_DATA,
                       FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                       NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (file == INVALID_HANDLE_VALUE)
        return;
    WriteFile(file, utf8, (DWORD)(bytes - 1), &written, NULL);
    CloseHandle(file);
}

static int join_path(wchar_t *out, size_t size, const wchar_t *folder, const wchar_t *leaf)
{
    return _snwprintf_s(out, size, _TRUNCATE, L"%s\\%s", folder, leaf) < 0 ? 0 : 1;
}

static int wait_for_parent(DWORD pid, const wchar_t *log)
{
    HANDLE process;
    DWORD waited;
    DWORD error;

    process = OpenProcess(SYNCHRONIZE, FALSE, pid);
    if (process == NULL) {
        error = GetLastError();
        if (error == ERROR_INVALID_PARAMETER) {
            write_log(log, L"update helper: parent process %lu had already exited", (unsigned long)pid);
            return 1;
        }
        write_log(log, L"update helper: cannot watch parent process %lu (Windows error %lu)",
                  (unsigned long)pid, (unsigned long)error);
        return 0;
    }
    waited = WaitForSingleObject(process, HELPER_WAIT_MS);
    CloseHandle(process);
    if (waited == WAIT_OBJECT_0)
        return 1;
    write_log(log, L"update helper: parent process %lu did not exit in time (wait %lu)",
              (unsigned long)pid, (unsigned long)waited);
    return 0;
}

static int move_with_retry(const wchar_t *from, const wchar_t *to, const wchar_t *log,
                           const wchar_t *what)
{
    DWORD started = GetTickCount();
    DWORD error = 0;
    for (;;) {
        if (MoveFileExW(from, to, MOVEFILE_WRITE_THROUGH))
            return 1;
        error = GetLastError();
        if (error != ERROR_ACCESS_DENIED && error != ERROR_SHARING_VIOLATION
                && error != ERROR_LOCK_VIOLATION && error != ERROR_NOT_READY) {
            write_log(log, L"update helper: %s failed (Windows error %lu): %s",
                      what, (unsigned long)error, from);
            return 0;
        }
        if (GetTickCount() - started >= SWAP_RETRY_MS) {
            write_log(log, L"update helper: %s still blocked after %lu ms (Windows error %lu): %s",
                      what, (unsigned long)SWAP_RETRY_MS, (unsigned long)error, from);
            return 0;
        }
        Sleep(100);
    }
}

static int launch_app(const wchar_t *target, const wchar_t *log)
{
    wchar_t executable[MAX_TEXT];
    wchar_t command[MAX_TEXT + 4];
    STARTUPINFOW startup;
    PROCESS_INFORMATION process;
    DWORD error;

    if (!join_path(executable, _countof(executable), target, L"OCR Manager.exe")) {
        write_log(log, L"update helper: the new application path is too long");
        return 0;
    }
    _snwprintf_s(command, _countof(command), _TRUNCATE, L"\"%s\"", executable);
    ZeroMemory(&startup, sizeof(startup));
    startup.cb = sizeof(startup);
    ZeroMemory(&process, sizeof(process));
    /* The launcher is a GUI executable; CREATE_NO_WINDOW makes sure neither
     * it nor any console program it might start can produce a console flash. */
    if (!CreateProcessW(executable, command, NULL, NULL, FALSE, NO_CONSOLE_WINDOW,
                        NULL, target, &startup, &process)) {
        error = GetLastError();
        write_log(log, L"update helper: could not start %s (Windows error %lu)",
                  executable, (unsigned long)error);
        return 0;
    }
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return 1;
}

static int apply_update(const wchar_t *staged, const wchar_t *target, DWORD pid,
                        const wchar_t *log, int launch)
{
    wchar_t backup[MAX_TEXT];
    wchar_t backup_exe[MAX_TEXT];
    DWORD error;

    write_log(log, L"update helper: waiting for pid %lu", (unsigned long)pid);
    write_log(log, L"update helper: staged=%s", staged);
    write_log(log, L"update helper: target=%s", target);
    if (!wait_for_parent(pid, log))
        return 1;
    /* The launcher that waited for pythonw exits at nearly the same moment;
     * give it a moment to release its own executable before the rename. */
    Sleep(350);
    _snwprintf_s(backup, _countof(backup), _TRUNCATE, L"%s.ocr-old-%lu", target,
                 (unsigned long)pid);
    if (!move_with_retry(target, backup, log, L"moving the installed bundle aside")) {
        launch_app(target, log);
        return 1;
    }
    if (!move_with_retry(staged, target, log, L"installing the staged bundle")) {
        error = GetLastError();
        write_log(log, L"update helper: staging move failed (Windows error %lu); restoring old bundle",
                  (unsigned long)error);
        if (move_with_retry(backup, target, log, L"restoring the old bundle")) {
            launch_app(target, log);
        } else if (launch_app(backup, log)) {
            write_log(log, L"update helper: old bundle restored beside its usual path only");
        }
        return 1;
    }
    if (!launch) {
        write_log(log, L"update helper: swap complete (launch suppressed)");
        return 0;
    }
    if (launch_app(target, log)) {
        write_log(log, L"update helper: update installed and new launcher started");
        return 0;
    }
    /* A bundle that cannot start must not strand the user: put the old one
     * back. The previous log line says why the new one was not started. */
    if (move_with_retry(target, staged, log, L"moving the unusable new bundle back")) {
        if (move_with_retry(backup, target, log, L"restoring the old bundle")) {
            launch_app(target, log);
            return 1;
        }
    }
    if (!join_path(backup_exe, _countof(backup_exe), backup, L"OCR Manager.exe")) {
        write_log(log, L"update helper: could not form fallback launcher path");
        return 1;
    }
    {
        wchar_t command[MAX_TEXT + 4];
        STARTUPINFOW startup;
        PROCESS_INFORMATION process;
        _snwprintf_s(command, _countof(command), _TRUNCATE, L"\"%s\"", backup_exe);
        ZeroMemory(&startup, sizeof(startup));
        startup.cb = sizeof(startup);
        ZeroMemory(&process, sizeof(process));
        if (!CreateProcessW(backup_exe, command, NULL, NULL, FALSE, NO_CONSOLE_WINDOW,
                            NULL, backup, &startup, &process))
            write_log(log, L"update helper: could not start old bundle from backup either");
        else {
            CloseHandle(process.hThread);
            CloseHandle(process.hProcess);
        }
    }
    return 1;
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE previous, PWSTR cmdline, int show)
{
    wchar_t root[32768];
    DWORD n = GetModuleFileNameW(NULL, root, _countof(root));
    wchar_t *slash;
    int argc = 0;
    wchar_t **argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    (void)instance; (void)previous; (void)cmdline; (void)show;

    if (argv != NULL && argc >= 5 && wcscmp(argv[1], L"--apply") == 0) {
        wchar_t *end = NULL;
        unsigned long pid_value = wcstoul(argv[4], &end, 10);
        int launch = !(argc >= 7 && wcscmp(argv[6], L"--no-launch") == 0);
        int code;
        const wchar_t *log_path = argc >= 6 ? argv[5] : L"";
        if (pid_value == 0 || end == argv[4] || *end != L'\0') {
            write_log(log_path, L"update helper: invalid parent pid: %s", argv[4]);
            LocalFree(argv);
            return 1;
        }
        code = apply_update(argv[2], argv[3], (DWORD)pid_value, log_path, launch);
        LocalFree(argv);
        return code;
    }
    if (argv != NULL)
        LocalFree(argv);

    if (n == 0 || n >= _countof(root))
        return fail(L"Cannot find the application's folder.", NULL);
    slash = wcsrchr(root, L'\\');
    if (slash)
        *slash = L'\0';

    SetEnvironmentVariableW(L"OCR_MANAGER_BUNDLE", root);

    {   /* PATH = <root>\bin;<PATH> */
        DWORD old = GetEnvironmentVariableW(L"PATH", NULL, 0);
        size_t size = wcslen(root) + 6 + old + 1;
        wchar_t *path = (wchar_t *)malloc(size * sizeof(wchar_t));
        if (!path)
            return fail(L"Out of memory.", NULL);
        _snwprintf_s(path, size, _TRUNCATE, L"%s\\bin;", root);
        if (old)
            GetEnvironmentVariableW(L"PATH", path + wcslen(path), old);
        SetEnvironmentVariableW(L"PATH", path);
        free(path);
    }

    {
        const wchar_t *args = arguments(GetCommandLineW());
        size_t size = 3 * wcslen(root) + wcslen(args) + 128;
        wchar_t *python = (wchar_t *)malloc(size * sizeof(wchar_t));
        wchar_t *command = (wchar_t *)malloc(size * sizeof(wchar_t));
        STARTUPINFOW si;
        PROCESS_INFORMATION pi;
        DWORD code = 1;

        if (!python || !command)
            return fail(L"Out of memory.", NULL);
        _snwprintf_s(python, size, _TRUNCATE, L"%s\\python\\pythonw.exe", root);
        _snwprintf_s(command, size, _TRUNCATE,
                     L"\"%s\" -s -E -B -X utf8 \"%s\\src\\main.py\" %s", python, root, args);

        ZeroMemory(&si, sizeof(si));
        si.cb = sizeof(si);
        ZeroMemory(&pi, sizeof(pi));
        /* Let the app's window take the foreground this launcher was given. */
        AllowSetForegroundWindow(ASFW_ANY);
        if (!CreateProcessW(python, command, NULL, NULL, FALSE, 0, NULL, NULL, &si, &pi))
            return fail(L"Cannot start the bundled Python interpreter.", python);
        WaitForSingleObject(pi.hProcess, INFINITE);
        GetExitCodeProcess(pi.hProcess, &code);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        free(python);
        free(command);
        return (int)code;
    }
}
