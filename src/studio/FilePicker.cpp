#include "FilePicker.hpp"

#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace genalgo::studio {
namespace {
constexpr char separator = '\x1f';
}

FilePicker::~FilePicker() {
    if (child < 0)
        return;
    close(reader);
    kill(child, SIGKILL);
    while (waitpid(child, nullptr, 0) < 0 && errno == EINTR) {}
}

bool FilePicker::open() {
    if (child >= 0)
        return true;

    int pipeEnds[2];
    if (pipe2(pipeEnds, O_CLOEXEC) < 0)
        return false;
    auto [readEnd, writeEnd] = pipeEnds;
    if (fcntl(readEnd, F_SETFL, O_NONBLOCK) < 0) {
        close(readEnd);
        close(writeEnd);
        return false;
    }

    char executable[] = "zenity";
    char chooser[] = "--file-selection";
    char multiple[] = "--multiple";
    char join[] = "--separator=\x1f";
    char title[] = "--title=Import images";
    char filter[] = "--file-filter=Images | *.[pP][nN][gG] *.[jJ][pP][gG] *.[jJ][pP][eE][gG] "
                    "*.[bB][mM][pP] *.[gG][iI][fF] *.[tT][gG][aA] *.[pP][sS][dD] "
                    "*.[pP][pP][mM] *.[pP][gG][mM] *.[hH][dD][rR] *.[pP][iI][cC]";
    char all[] = "--file-filter=All files | *";
    char* argv[] = {executable, chooser, multiple, join, title, filter, all, nullptr};

    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions) != 0) {
        close(readEnd);
        close(writeEnd);
        return false;
    }
    auto error = posix_spawn_file_actions_addclose(&actions, readEnd);
    if (!error)
        error = posix_spawn_file_actions_adddup2(&actions, writeEnd, STDOUT_FILENO);
    pid_t process;
    if (!error)
        error = posix_spawnp(&process, executable, &actions, nullptr, argv, environ);
    posix_spawn_file_actions_destroy(&actions);
    close(writeEnd);
    if (error) {
        close(readEnd);
        return false;
    }
    reader = readEnd;
    child = process;
    paths.clear();
    return true;
}

void FilePicker::readPaths() {
    char buffer[4096];
    for (;;) {
        auto count = read(reader, buffer, sizeof(buffer));
        if (count > 0)
            paths.append(buffer, count);
        else if (count == 0 || errno != EINTR)
            return;
    }
}

std::optional<FilePicker::Selection> FilePicker::poll() {
    if (child < 0)
        return {};
    readPaths();
    int status = 0;
    auto exited = waitpid(child, &status, WNOHANG);
    if (!exited || (exited < 0 && errno == EINTR))
        return {};
    readPaths();
    close(reader);
    child = reader = -1;

    Selection selection;
    if (exited < 0 || !WIFEXITED(status) || WEXITSTATUS(status) > 1) {
        selection.failed = true;
    } else if (WEXITSTATUS(status) == 0) {
        if (!paths.empty() && paths.back() == '\n')
            paths.pop_back();
        for (std::size_t start = 0; start < paths.size();) {
            auto end = paths.find(separator, start);
            selection.files.emplace_back(paths.substr(start, end - start));
            if (end == std::string::npos)
                break;
            start = end + 1;
        }
    }
    paths.clear();
    return selection;
}

} // namespace genalgo::studio
