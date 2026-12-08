#include "textures.h"
#include "renderer.h"
#include "platform.h"   // platCaseInsensitiveEqual
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>

namespace {

std::vector<VoxelTexture> g_tex;

// ------------------------------------------------------------------ PPM
// Minimal PPM reader (P3 ASCII / P6 binary, comments + arbitrary whitespace).
// Returns true and fills w/h/rgb on success.
bool readPpm(const std::string& path, VoxelTexture& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    int magic = 0;
    if (fscanf(f, "P%d", &magic) != 1 || (magic != 3 && magic != 6)) {
        fclose(f);
        return false;
    }
    // skip whitespace/comments, read width & height
    auto skipWs = [&]() {
        int c;
        do {
            c = fgetc(f);
            if (c == '#') {
                while ((c = fgetc(f)) != EOF && c != '\n') {}
            }
        } while (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '#');
        if (c != EOF) ungetc(c, f);
    };
    skipWs();
    int w = 0, h = 0;
    if (fscanf(f, "%d", &w) != 1) { fclose(f); return false; }
    skipWs();
    if (fscanf(f, "%d", &h) != 1) { fclose(f); return false; }
    skipWs();
    int maxval = 0;
    if (fscanf(f, "%d", &maxval) != 1 || maxval <= 0 || maxval > 65535) {
        fclose(f); return false;
    }
    // single whitespace char separates the header from the raster
    int c = fgetc(f);
    (void)c;

    if (w <= 0 || h <= 0 || w > 1024 || h > 1024) { fclose(f); return false; }
    out.w = w;
    out.h = h;
    out.rgb.assign((size_t)w * h * 3, 0);

    auto scale = [&](int v) -> unsigned char {
        if (maxval == 255) return (unsigned char)v;
        // normalize 16-bit (or other) maxvals to 8-bit
        return (unsigned char)((v * 255 + maxval / 2) / maxval);
    };

    if (magic == 3) { // ASCII
        for (size_t i = 0; i < out.rgb.size(); ++i) {
            int v = 0;
            if (fscanf(f, "%d", &v) != 1) { fclose(f); return false; }
            out.rgb[i] = scale(v);
        }
    } else { // P6 binary
        if (maxval <= 255) {
            for (size_t i = 0; i < out.rgb.size(); ++i) {
                int v = fgetc(f);
                if (v == EOF) { fclose(f); return false; }
                out.rgb[i] = (unsigned char)v;
            }
        } else {
            for (size_t i = 0; i < out.rgb.size(); ++i) {
                int hi = fgetc(f), lo = fgetc(f);
                if (hi == EOF || lo == EOF) { fclose(f); return false; }
                out.rgb[i] = scale((hi << 8) | lo);
            }
        }
    }
    fclose(f);
    return true;
}

} // namespace

void tex_load_all() {
    g_tex.clear();
    std::vector<std::string> names;
    std::error_code ec;
    std::filesystem::directory_iterator it("textures", ec);
    if (ec) return;
    for (const std::filesystem::directory_entry& e : it) {
        const std::string n = e.path().filename().string();
        size_t len = n.size();
        if (len < 5) continue;
        const char* ext = n.c_str() + len - 4;
        if (!platCaseInsensitiveEqual(ext, ".ppm")) continue;
        names.emplace_back(n);
    }
    std::sort(names.begin(), names.end());

    for (const std::string& fn : names) {
        VoxelTexture t;
        if (!readPpm("textures/" + fn, t)) {
            fprintf(stderr, "textures: failed to load %s\n", fn.c_str());
            continue;
        }
        t.name = fn.substr(0, fn.size() - 4);
        double r = 0, g = 0, b = 0;
        size_t n = t.rgb.size() / 3;
        for (size_t i = 0; i < n; ++i) {
            r += t.rgb[i * 3 + 0];
            g += t.rgb[i * 3 + 1];
            b += t.rgb[i * 3 + 2];
        }
        if (n) {
            t.avgR = (float)(r / n / 255.0);
            t.avgG = (float)(g / n / 255.0);
            t.avgB = (float)(b / n / 255.0);
        }
        g_tex.push_back(std::move(t));
        if ((int)g_tex.size() >= MAX_TEX) break;
    }
}

int tex_count() { return (int)g_tex.size(); }

const VoxelTexture* tex_get(int i) {
    return (i >= 0 && i < (int)g_tex.size()) ? &g_tex[i] : nullptr;
}

bool tex_is_texture(uint8_t mat) { return matIsTexture(mat); }

int tex_index(uint8_t mat) {
    if (!matIsTexture(mat)) return -1;
    int i = matTexId(mat);
    return (i < (int)g_tex.size()) ? i : -1;
}

void tex_color(uint8_t mat, float& r, float& g, float& b) {
    int i = tex_index(mat);
    const VoxelTexture* t = (i >= 0) ? &g_tex[i] : nullptr;
    if (t) {
        r = t->avgR; g = t->avgG; b = t->avgB;
    } else {
        r = g = b = 0.5f;
    }
}

void tex_build_gpu(std::vector<unsigned char>& data,
                   std::vector<int>& offset, std::vector<int>& size) {
    offset.assign((size_t)tex_count() + 1, 0);
    size.assign(tex_count(), 0);
    size_t total = 0;
    for (int i = 0; i < tex_count(); ++i) {
        const VoxelTexture& t = g_tex[i];
        offset[i] = (int)total;
        size[i] = t.w | (t.h << 16);
        total += (size_t)t.w * t.h;
    }
    offset[tex_count()] = (int)total;

    data.assign(total * 4, 0);
    for (int i = 0; i < tex_count(); ++i) {
        const VoxelTexture& t = g_tex[i];
        size_t px = (size_t)t.w * t.h;
        unsigned char* dst = data.data() + (size_t)offset[i] * 4;
        for (size_t p = 0; p < px; ++p) {
            dst[p * 4 + 0] = t.rgb[p * 3 + 0];
            dst[p * 4 + 1] = t.rgb[p * 3 + 1];
            dst[p * 4 + 2] = t.rgb[p * 3 + 2];
            dst[p * 4 + 3] = 255;
        }
    }
}

void tex_upload_gpu() {
    std::vector<unsigned char> data;
    std::vector<int> offset, size;
    tex_build_gpu(data, offset, size);
    rt_upload_textures(data.data(), offset.data(), size.data(), tex_count());
}
