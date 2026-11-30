#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <X11/Xlib.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void *(*resolve_fn)(void *, const char *);
typedef int (*signal_fn)(void *, const char *, const char *);
typedef int (*args_fn)(void *, void *, int, ...);
typedef int (*append_fn)(void *, int, ...);
typedef int (*append_valist_fn)(void *, int, va_list);
static signal_fn real_signal;
static args_fn real_args;
static signal_fn real_is_method;
static append_fn real_append;
static append_valist_fn real_append_valist;
static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
static Display *cursor_display;
static int active;
static char *commits[64];
static size_t lengths[64], head, count, bytes;
static const size_t byte_limit = 65535;

static int is_fcitx_context(const char *interface) {
    return strcmp(interface, "org.fcitx.Fcitx.InputContext1") == 0 ||
        strcmp(interface, "org.fcitx.Fcitx.InputContext") == 0;
}

static void diagnostic(const char *event, const char *interface, int value) {
    const char *path = getenv("AGRIBOT_IME_TRACE_PATH");
    if (!path) return;
    FILE *file = fopen(path, "a");
    if (file) { fprintf(file, "%s interface=%s value=%d\n", event, interface ? interface : "", value); fclose(file); }
}

int agribot_ime_available(void) { return real_signal != NULL && real_args != NULL; }

void agribot_ime_set_active(int value) {
    pthread_mutex_lock(&mutex);
    if (active != (value != 0)) diagnostic("focus", NULL, value);
    active = value != 0;
    if (!active) {
        while (count) {
            free(commits[head]);
            head = (head + 1) % 64;
            --count;
        }
        bytes = 0;
    }
    pthread_mutex_unlock(&mutex);
}

static int enqueue(const char *text) {
    size_t length = strlen(text);
    if (!length || length > byte_limit) return 0;
    pthread_mutex_lock(&mutex);
    if (!active || count == 64 || bytes + length > byte_limit) {
        pthread_mutex_unlock(&mutex);
        return 0;
    }
    char *copy = malloc(length + 1);
    if (!copy) { pthread_mutex_unlock(&mutex); return 0; }
    memcpy(copy, text, length + 1);
    size_t tail = (head + count) % 64;
    commits[tail] = copy;
    lengths[tail] = length;
    bytes += length;
    ++count;
    pthread_mutex_unlock(&mutex);
    return 1;
}

int agribot_ime_pop(char *buffer, int capacity) {
    pthread_mutex_lock(&mutex);
    if (!count) { pthread_mutex_unlock(&mutex); return 0; }
    size_t length = lengths[head];
    if (!buffer || capacity <= (int)length) {
        pthread_mutex_unlock(&mutex);
        return -(int)(length + 1);
    }
    memcpy(buffer, commits[head], length + 1);
    free(commits[head]);
    head = (head + 1) % 64;
    --count;
    bytes -= length;
    pthread_mutex_unlock(&mutex);
    return (int)length;
}

int dbus_message_is_signal(void *message, const char *interface, const char *member) {
    if (!real_signal) {
        resolve_fn resolve = (resolve_fn)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
        void *handle = dlopen("libdbus-1.so.3", RTLD_LAZY | RTLD_NOLOAD);
        if (handle) {
            real_signal = (signal_fn)resolve(handle, "dbus_message_is_signal");
            real_args = (args_fn)resolve(handle, "dbus_message_get_args");
            dlclose(handle);
        }
    }
    if (!real_signal) return 0;
    int result = real_signal(message, interface, member);
    if (result && strcmp(member, "CommitString") == 0) diagnostic("commit", interface, active);
    // Only this process's focused text field consumes Fcitx commits. All other
    // D-Bus traffic and unfocused/disabled fields keep Unity's normal handling.
    if (result && real_args && is_fcitx_context(interface) && strcmp(member, "CommitString") == 0) {
        const char *text = NULL;
        if (real_args(message, NULL, 's', &text, 0) && text && enqueue(text)) {
            if (getenv("AGRIBOT_IME_DIAGNOSTICS"))
                fprintf(stderr, "AGRIBOT_IME_NATIVE_COMMIT bytes=%zu\n", strlen(text));
            return 0;
        }
    }
    return result;
}

static int cursor_is_visible(int x, int y, int width, int height) {
    return x >= 0 && x < width && y >= 0 && y < height;
}

static int bounded_position(int value, int maximum) {
    return value < 0 ? 0 : value > maximum ? maximum : value;
}

static void restore_visible_cursor(int rect[4], int width, int height, int pointer_x, int pointer_y) {
    const int space_x = width / 4 < 480 ? width / 4 : 480;
    const int space_y = height / 5 < 96 ? height / 5 : 96;
    rect[0] = bounded_position(pointer_x, width - 1 - space_x);
    rect[1] = bounded_position(pointer_y, height - 1 - space_y);
    rect[2] = rect[3] = 0;
}

static int correct_cursor(int rect[4]) {
    int changed = 0;
    pthread_mutex_lock(&mutex);
    if (active) {
        if (!cursor_display) cursor_display = XOpenDisplay(NULL);
        if (cursor_display) {
            const int screen = DefaultScreen(cursor_display);
            const int width = DisplayWidth(cursor_display, screen);
            const int height = DisplayHeight(cursor_display, screen);
            if (width > 0 && height > 0 && !cursor_is_visible(rect[0], rect[1], width, height)) {
                Window root, child;
                int root_x, root_y, window_x, window_y;
                unsigned int mask;
                // Unity can send a point below the desktop instead of the caret.
                // Use the mouse position when available and leave room for candidates.
                if (XQueryPointer(cursor_display, RootWindow(cursor_display, screen), &root, &child,
                    &root_x, &root_y, &window_x, &window_y, &mask)) {
                    restore_visible_cursor(rect, width, height, root_x, root_y);
                } else {
                    restore_visible_cursor(rect, width, height, rect[0], rect[1]);
                }
                diagnostic("cursor_corrected", NULL, rect[1]);
                changed = 1;
            }
        }
    }
    pthread_mutex_unlock(&mutex);
    return changed;
}

static int read_cursor_arguments(int type, va_list args, int rect[4]) {
    va_list copy;
    va_copy(copy, args);
    int valid = 1;
    for (int i = 0; i < 4; ++i) {
        if (type != 'i') { valid = 0; break; }
        const int *value = va_arg(copy, const int *);
        if (!value) { valid = 0; break; }
        rect[i] = *value;
        type = va_arg(copy, int);
    }
    va_end(copy);
    return valid && type == 0;
}

int dbus_message_append_args_valist(void *message, int type, va_list args) {
    if (!real_append_valist) {
        resolve_fn resolve = (resolve_fn)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
        real_append_valist = (append_valist_fn)resolve(RTLD_NEXT, "dbus_message_append_args_valist");
    }
    if (!real_append_valist) return 0;
    int rect[4];
    if (type == 'i' && real_append && real_is_method &&
        (real_is_method(message, "org.fcitx.Fcitx.InputContext1", "SetCursorRect") ||
         real_is_method(message, "org.fcitx.Fcitx.InputContext", "SetCursorRect")) &&
        read_cursor_arguments(type, args, rect) && correct_cursor(rect)) {
        return real_append(message, 'i', &rect[0], 'i', &rect[1], 'i', &rect[2], 'i', &rect[3], 0);
    }
    return real_append_valist(message, type, args);
}

int dbus_message_append_args(void *message, int type, ...) {
    va_list args;
    va_start(args, type);
    int result = dbus_message_append_args_valist(message, type, args);
    va_end(args);
    return result;
}

void *dlsym(void *handle, const char *name) {
    resolve_fn resolve = (resolve_fn)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    void *symbol = resolve(handle, name);
    if (symbol && strcmp(name, "dbus_message_is_signal") == 0) {
        real_signal = (signal_fn)symbol;
        real_args = (args_fn)resolve(handle, "dbus_message_get_args");
        return (void *)dbus_message_is_signal;
    }
    if (symbol && (strcmp(name, "dbus_message_append_args") == 0 ||
        strcmp(name, "dbus_message_append_args_valist") == 0)) {
        real_append = (append_fn)resolve(handle, "dbus_message_append_args");
        real_append_valist = (append_valist_fn)resolve(handle, "dbus_message_append_args_valist");
        real_is_method = (signal_fn)resolve(handle, "dbus_message_is_method_call");
        return strcmp(name, "dbus_message_append_args") == 0 ?
            (void *)dbus_message_append_args : (void *)dbus_message_append_args_valist;
    }
    return symbol;
}
