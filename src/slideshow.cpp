// Main-menu slideshow background.
//
// The image list is the PNG files in <executable dir>/config/slideshow, so a
// player can drop their own pictures there and press RESCAN. Decoding a
// 2560x1334 screenshot takes long enough to be visible, so the next image is
// decoded on a worker thread while the current one is on screen; the switch
// itself happens at the black point of the fade, where a short stall cannot
// be seen.

#include "slideshow.h"
#include "config.h"
#include "platform.h"

#include "platform/gl.h"
#include <png.h>

#include <algorithm>
#include <cctype>
#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <string>
#include <utility>
#include <vector>

#ifndef GL_CLAMP_TO_EDGE
#define GL_CLAMP_TO_EDGE 0x812F
#endif

namespace {

struct SlideImage {
    int w = 0;
    int h = 0;
    std::vector<unsigned char> rgba;
};

struct SlideshowState {
    std::vector<std::string> files;
    int current = -1;       // index of the image on screen
    int nextIndex = -1;     // index held in nextImage
    bool hasNext = false;
    SlideImage nextImage;

    std::future<SlideImage> pending;
    bool hasPending = false;
    int failures = 0;

    GLuint tex = 0;
    int tw = 0, th = 0;

    double elapsed = 0.0;    // seconds the current image has been shown
    double transition = 0.0; // 0..0.5 fade cycle
    bool switching = false;
    bool swapped = false;
    unsigned rng = 0x9e3779b9u;
};

SlideshowState g;

bool loadPng(const std::string& path, SlideImage& img) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;

    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr,
                                             nullptr, nullptr);
    if (!png) { fclose(f); return false; }
    png_infop info = png_create_info_struct(png);
    if (!info) { png_destroy_read_struct(&png, nullptr, nullptr); fclose(f); return false; }

    png_bytep* rows = nullptr;
    if (setjmp(png_jmpbuf(png))) {
        free(rows);
        png_destroy_read_struct(&png, &info, nullptr);
        fclose(f);
        img = SlideImage{};
        return false;
    }

    png_init_io(png, f);
    png_read_info(png, info);

    const int w = (int)png_get_image_width(png, info);
    const int h = (int)png_get_image_height(png, info);
    const png_byte color = png_get_color_type(png, info);
    const png_byte depth = png_get_bit_depth(png, info);
    if (w <= 0 || h <= 0) {
        png_destroy_read_struct(&png, &info, nullptr);
        fclose(f);
        return false;
    }

    if (depth == 16) png_set_strip_16(png);
    if (color == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (color == PNG_COLOR_TYPE_GRAY && depth < 8)
        png_set_expand_gray_1_2_4_to_8(png);
    if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
    if (color == PNG_COLOR_TYPE_GRAY || color == PNG_COLOR_TYPE_GRAY_ALPHA)
        png_set_gray_to_rgb(png);
    if (color == PNG_COLOR_TYPE_RGB || color == PNG_COLOR_TYPE_GRAY ||
        color == PNG_COLOR_TYPE_PALETTE)
        png_set_filler(png, 0xFF, PNG_FILLER_AFTER);
    png_read_update_info(png, info);

    img.w = w;
    img.h = h;
    img.rgba.resize((size_t)w * h * 4);
    rows = (png_bytep*)malloc((size_t)h * sizeof(png_bytep));
    if (!rows) {
        png_destroy_read_struct(&png, &info, nullptr);
        fclose(f);
        img = SlideImage{};
        return false;
    }
    for (int y = 0; y < h; ++y)
        rows[y] = img.rgba.data() + (size_t)y * (size_t)w * 4;
    png_read_image(png, rows);
    png_read_end(png, nullptr);
    free(rows);

    png_destroy_read_struct(&png, &info, nullptr);
    fclose(f);
    return true;
}

void scanFiles() {
    g.files.clear();
    std::error_code ec;
    const std::filesystem::path dir =
        std::filesystem::path(platExecutableDir()) / "config" / "slideshow";
    if (!std::filesystem::is_directory(dir, ec)) return;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        std::string ext = entry.path().extension().string();
        for (char& c : ext) c = (char)std::tolower((unsigned char)c);
        if (ext == ".png") g.files.push_back(entry.path().string());
    }
    std::sort(g.files.begin(), g.files.end());
}

void startPrefetch() {
    if (g.hasPending || g.hasNext || g.files.empty()) return;
    const int n = (int)g.files.size();
    int idx;
    if (g_cfg.slideshowRandom) {
        do {
            g.rng = g.rng * 1664525u + 1013904223u;
            idx = (int)(g.rng % (unsigned)n);
        } while (n > 1 && idx == g.current);
    } else {
        idx = (g.current + 1) % n;
    }
    const std::string path = g.files[(size_t)idx];
    g.nextIndex = idx;
    g.pending = std::async(std::launch::async, [path]() {
        SlideImage im;
        loadPng(path, im);
        return im;
    });
    g.hasPending = true;
}

// Wait for the worker (the screen is black at the switch) and move the image
// into the staging slot. A broken file is skipped.
bool takePending() {
    if (!g.hasPending) return false;
    SlideImage im = g.pending.get();
    g.hasPending = false;
    if (im.w <= 0 || im.h <= 0) {
        g.current = g.nextIndex; // skip forward, never retry the same file
        if (++g.failures > (int)g.files.size()) return false;
        startPrefetch();
        return false;
    }
    g.failures = 0;
    g.nextImage = std::move(im);
    g.hasNext = true;
    return true;
}

void uploadImage(const SlideImage& im) {
    if (!g.tex) glGenTextures(1, &g.tex);
    glBindTexture(GL_TEXTURE_2D, g.tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, im.w, im.h, 0, GL_RGBA,
                 GL_UNSIGNED_BYTE, im.rgba.data());
    g.tw = im.w;
    g.th = im.h;
}

void fullQuad() {
    glBegin(GL_QUADS);
    glVertex2f(0.f, 1.f);
    glVertex2f(1.f, 1.f);
    glVertex2f(1.f, 0.f);
    glVertex2f(0.f, 0.f);
    glEnd();
}

// Load the first image synchronously. Only used when nothing is staged yet
// (first entry into slideshow mode, or a reload).
bool loadFirstSync() {
    for (int i = 0; i < (int)g.files.size(); ++i) {
        SlideImage im;
        if (loadPng(g.files[(size_t)i], im)) {
            g.nextImage = std::move(im);
            g.nextIndex = i;
            g.hasNext = true;
            return true;
        }
    }
    return false;
}

} // namespace

void slideshowInit() {
    static bool done = false;
    if (done) return;
    done = true;
    scanFiles();
}

void slideshowReload() {
    if (g.hasPending) {
        g.pending.wait();
        g.hasPending = false;
    }
    g.hasNext = false;
    g.current = -1;
    g.elapsed = 0.0;
    g.transition = 0.0;
    g.switching = false;
    g.swapped = false;
    g.failures = 0;
    scanFiles();
    if (!g.files.empty()) loadFirstSync();
}

int slideshowCount() { return (int)g.files.size(); }

void slideshowDraw(int winW, int winH, float dt) {
    if (winW <= 0 || winH <= 0) return;
    if (dt < 0.f) dt = 0.f;

    if (g.files.empty()) {
        scanFiles();
        if (!g.files.empty()) loadFirstSync();
    }
    if (g.files.empty()) {
        glDisable(GL_SCISSOR_TEST);
        glClearColor(0.f, 0.f, 0.f, 1.f);
        glClear(GL_COLOR_BUFFER_BIT);
        return;
    }

    // first image on screen
    if (g.current < 0) {
        if (!g.hasNext && !loadFirstSync()) return;
        if (g.hasNext) {
            uploadImage(g.nextImage);
            g.hasNext = false;
            g.current = g.nextIndex;
            g.elapsed = 0.0;
            g.switching = false;
            g.swapped = false;
            startPrefetch();
        }
    }

    // timing: `interval` on screen, then a 0.5 s fade through black
    const double interval = (double)(g_cfg.slideshowSeconds < 1.f ? 1.f
                                                             : g_cfg.slideshowSeconds);
    const double half = 0.25;
    if (!g.switching) {
        g.elapsed += dt;
        if (g.elapsed >= interval) {
            g.switching = true;
            g.transition = 0.0;
            g.swapped = false;
        }
    } else {
        g.transition += dt;
        if (!g.swapped && g.transition >= half) {
            if (!g.hasNext) takePending();
            if (g.hasNext) {
                uploadImage(g.nextImage);
                g.hasNext = false;
                g.current = g.nextIndex;
                startPrefetch();
            }
            g.swapped = true;
        }
        if (g.transition >= 0.5) {
            g.switching = false;
            g.transition = 0.0;
            g.elapsed = 0.0;
        }
    }

    float fade = 0.f;   // black overlay
    float flash = 0.f;  // brief white lift when the next image arrives
    if (g.switching) {
        if (g.transition < half) {
            fade = (float)(g.transition / half);
        } else {
            const float u = (float)((g.transition - half) / half);
            fade = 1.f - u;
            flash = (1.f - u) * 0.10f;
        }
    }

    glDisable(GL_SCISSOR_TEST);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0.0, 1.0, 0.0, 1.0, -1.0, 1.0);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glDisable(GL_DEPTH_TEST);
    glClearColor(0.f, 0.f, 0.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT);

    // cover fit: the image fills the window, the overflow is cropped
    float u0 = 0.f, u1 = 1.f, v0 = 0.f, v1 = 1.f;
    if (g.tw > 0 && g.th > 0) {
        const float screenAspect = (float)winW / (float)winH;
        const float imageAspect = (float)g.tw / (float)g.th;
        if (imageAspect > screenAspect) {
            const float f = screenAspect / imageAspect;
            u0 = (1.f - f) * 0.5f;
            u1 = 1.f - u0;
        } else {
            const float f = imageAspect / screenAspect;
            v0 = (1.f - f) * 0.5f;
            v1 = 1.f - v0;
        }
    }

    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, g.tex);
    glColor4f(1.f, 1.f, 1.f, 1.f);
    glBegin(GL_QUADS);
    glTexCoord2f(u0, v0); glVertex2f(0.f, 1.f);
    glTexCoord2f(u1, v0); glVertex2f(1.f, 1.f);
    glTexCoord2f(u1, v1); glVertex2f(1.f, 0.f);
    glTexCoord2f(u0, v1); glVertex2f(0.f, 0.f);
    glEnd();
    glDisable(GL_TEXTURE_2D);

    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    if (flash > 0.f) {
        glColor4f(1.f, 1.f, 1.f, flash);
        fullQuad();
    }
    if (fade > 0.f) {
        glColor4f(0.f, 0.f, 0.f, fade);
        fullQuad();
    }
    glColor4f(1.f, 1.f, 1.f, 1.f);
}
