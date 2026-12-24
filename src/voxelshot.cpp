// voxelshot - offline renderer for a voxelRT2 save.
//
// Loads a scene straight out of saves/<scene>/ (the same code path the game
// uses: set snapshots + journal replay), places a camera and renders one or
// more views to PPM.  No X11, no GL, no running game.
//
//   voxelshot --scene 2 --pos 64 4 88 --target 52 2 40 --out /tmp/shot.ppm
//
// The camera coordinates are ABSOLUTE block coordinates, so an agent can
// point the camera at any place in the world without knowing about the
// internal window origin.
//
// Writes a JSON summary on stdout so a caller can parse the result.

#include "materials.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <limits.h>
#include <filesystem>

#include "renderer.h"
#include "world.h"
#include "savegame.h"
#include "textures.h"
#include "physics.h"

namespace {

struct Shot {
    double  pos[3] = {0, 0, 0};
    double  target[3] = {0, 0, 0};
    bool    hasTarget = false;
    bool    hasYawPitch = false;
    float   yaw = 0.f, pitch = 0.f;
    std::string name;
};

void writePPM(const char* path, const unsigned char* px, int w, int h) {
    FILE* f = fopen(path, "wb");
    if (!f) { perror(path); return; }
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (int i = 0; i < w * h; ++i)
        fwrite(px + i * 4, 1, 3, f);   // drop alpha
    fclose(f);
}

bool parseTriple(const char* s, double* out) {
    char* end = nullptr;
    for (int i = 0; i < 3; ++i) {
        out[i] = strtod(s, &end);
        if (end == s) return false;
        s = end;
        if (i < 2) {
            while (*s == ',' || *s == ' ' || *s == ':') ++s;
        }
    }
    return true;
}

std::string basenameOf(const std::string& p) {
    size_t slash = p.find_last_of('/');
    return slash == std::string::npos ? p : p.substr(slash + 1);
}

// does this saves directory hold at least one scene?
bool dirHasScene(const std::string& dir) {
    std::error_code ec;
    std::filesystem::directory_iterator it(dir, ec);
    if (ec) return false;
    for (const std::filesystem::directory_entry& e : it) {
        const std::string name = e.path().filename().string();
        if (name.empty() || name[0] == '.') continue;
        std::string meta = dir + "/" + name + "/meta.bin";
        std::error_code metaEc;
        if (std::filesystem::exists(meta, metaEc) && !metaEc) return true;
    }
    return false;
}

} // namespace

int main(int argc, char** argv) {
    std::string savesDir, scene, outPath = "/tmp/voxelshot.ppm";
    std::vector<Shot> shots;
    double pos[3] = {0, 0, 0};
    double target[3] = {0, 0, 0};
    bool hasPos = false, hasTarget = false, usePlayer = false;
    float yaw = 0.f, pitch = 0.f;
    bool hasYawPitch = false;
    bool materialize = false;
    int64_t matBox[6] = {0, 0, 0, 0, 0, 0};
    int width = 960, height = 540, frames = 64, spp = 1, dist = 32;
    int winX = 0, winY = 0, winZ = 0;
    bool hasWindow = false;
    int64_t winOX = 0, winOY = 0, winOZ = 0;
    bool hasWindowOrigin = false;
    float fov = 70.f, exposure = 1.15f, contrast = 1.2f;
    float traceDist = 2048.f;
    float cloudCover = -1.f, cloudTowers = -1.f, overcast = -1.f, cloudDensity = -1.f;
    float cloudHeight = -1.f;
    float daytime = 210.f;
    bool daytimeSet = false;
    int backend = RT_BACKEND_DDA;
    bool infoOnly = false;
    int lowSpec = 0;

    for (int i = 1; i < argc; ++i) {
        const char* key = argv[i];
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", name);
                exit(2);
            }
            return argv[++i];
        };
        // a triple is either "x y z" (three arguments) or "x,y,z" (one)
        auto readTriple = [&](double* out, const char* name) -> bool {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", name); return false; }
            if (strchr(argv[i + 1], ',')) {
                if (!parseTriple(argv[i + 1], out)) { fprintf(stderr, "bad %s\n", name); return false; }
                i += 1;
                return true;
            }
            if (i + 3 >= argc) { fprintf(stderr, "%s needs three numbers\n", name); return false; }
            out[0] = atof(argv[i + 1]);
            out[1] = atof(argv[i + 2]);
            out[2] = atof(argv[i + 3]);
            i += 3;
            return true;
        };
        if (!strcmp(key, "--saves")) savesDir = need("--saves");
        else if (!strcmp(key, "--scene")) scene = need("--scene");
        else if (!strcmp(key, "--out")) outPath = need("--out");
        else if (!strcmp(key, "--pos")) {
            if (!readTriple(pos, "--pos")) return 2;
            hasPos = true;
        } else if (!strcmp(key, "--target")) {
            if (!readTriple(target, "--target")) return 2;
            hasTarget = true;
        } else if (!strcmp(key, "--yaw")) { yaw = float(atof(need("--yaw"))); hasYawPitch = true; }
        else if (!strcmp(key, "--pitch")) { pitch = float(atof(need("--pitch"))); hasYawPitch = true; }
        else if (!strcmp(key, "--player")) usePlayer = true;
        else if (!strcmp(key, "--fov")) fov = float(atof(need("--fov")));
        else if (!strcmp(key, "--width")) width = atoi(need("--width"));
        else if (!strcmp(key, "--height")) height = atoi(need("--height"));
        else if (!strcmp(key, "--frames")) frames = atoi(need("--frames"));
        else if (!strcmp(key, "--spp")) spp = atoi(need("--spp"));
        else if (!strcmp(key, "--lowspec")) lowSpec = atoi(need("--lowspec"));
        else if (!strcmp(key, "--dist")) dist = atoi(need("--dist"));
        else if (!strcmp(key, "--win-chunks")) {
            const char* spec = need("--win-chunks");
            if (sscanf(spec, "%d,%d,%d", &winX, &winY, &winZ) != 3) {
                fprintf(stderr, "bad --win-chunks (want CX,CY,CZ)\n");
                return 2;
            }
            hasWindow = true;
        }
        else if (!strcmp(key, "--win-origin")) {
            const char* spec = need("--win-origin");
            long long a = 0, b = 0, c = 0;
            if (sscanf(spec, "%lld,%lld,%lld", &a, &b, &c) != 3) {
                fprintf(stderr, "bad --win-origin (want CX,CY,CZ)\n");
                return 2;
            }
            winOX = a; winOY = b; winOZ = c;
            hasWindowOrigin = true;
        }
        else if (!strcmp(key, "--exposure")) exposure = float(atof(need("--exposure")));
        else if (!strcmp(key, "--contrast")) contrast = float(atof(need("--contrast")));
        else if (!strcmp(key, "--trace-dist")) traceDist = float(atof(need("--trace-dist")));
        else if (!strcmp(key, "--cloud-cover")) cloudCover = float(atof(need("--cloud-cover")));
        else if (!strcmp(key, "--cloud-towers")) cloudTowers = float(atof(need("--cloud-towers")));
        else if (!strcmp(key, "--cloud-density")) cloudDensity = float(atof(need("--cloud-density")));
        else if (!strcmp(key, "--cloud-height")) cloudHeight = float(atof(need("--cloud-height")));
        else if (!strcmp(key, "--overcast")) overcast = float(atof(need("--overcast")));
        else if (!strcmp(key, "--daytime")) { daytime = float(atof(need("--daytime"))); daytimeSet = true; }
        else if (!strcmp(key, "--backend")) {
            const char* b = need("--backend");
            if (!strcmp(b, "optix")) backend = RT_BACKEND_OPTIX;
            else if (!strcmp(b, "rt3")) backend = RT_BACKEND_RT3;
            else backend = RT_BACKEND_DDA;
        }
        else if (!strcmp(key, "--info")) infoOnly = true;
        else if (!strcmp(key, "--materialize")) {
            materialize = true;
            for (int k = 0; k < 6; ++k) {
                if (++i >= argc) { fprintf(stderr, "--materialize needs 6 coords\n"); return 2; }
                matBox[k] = strtoll(argv[i], nullptr, 0);
            }
        }
        else if (!strcmp(key, "--shot")) {
            // "px,py,pz,tx,ty,tz" - repeatable
            const char* spec = need("--shot");
            double v[6];
            if (sscanf(spec, "%lf,%lf,%lf,%lf,%lf,%lf", &v[0], &v[1], &v[2],
                       &v[3], &v[4], &v[5]) != 6) {
                fprintf(stderr, "bad --shot (want px,py,pz,tx,ty,tz)\n");
                return 2;
            }
            Shot s;
            for (int k = 0; k < 3; ++k) s.pos[k] = v[k];
            for (int k = 0; k < 3; ++k) s.target[k] = v[3 + k];
            s.hasTarget = true;
            shots.push_back(s);
        }
        else if (!strcmp(key, "--help")) {
            printf("voxelshot --scene NAME [--pos X Y Z --target X Y Z | --player]\n"
                   "          [--shot px,py,pz,tx,ty,tz]... [--out FILE.ppm]\n"
                   "          [--width N --height N --frames N --spp N --dist N]\n"
                   "          [--fov DEG --exposure F --contrast F --daytime S]\n"
                   "          [--backend dda|optix|rt3] [--saves DIR] [--info]\n"
                   "          [--materialize x0 y0 z0 x1 y1 z1]  generate and save chunks\n"
                   "          [--lowspec 0|1]  low-spec route (no traced GI, bloom)\n");
            return 0;
        } else {
            fprintf(stderr, "unknown option: %s\n", key);
            return 2;
        }
    }

    (void)infoOnly; // --info is accepted but has no effect yet

    if (width < 16 || width > 4096 || height < 16 || height > 2160 ||
        frames < 1 || frames > 4096 || spp < 1 || spp > 64 ||
        dist < 4 || dist > 128) {
        fprintf(stderr, "out of range\n");
        return 2;
    }

    // The save code resolves "saves" relative to the working directory, so
    // run from the directory that holds it.
    if (savesDir.empty()) {
        // auto-detect: ./saves, then ./build/saves - a directory that
        // actually holds a scene wins over an empty leftover one
        const char* candidates[] = {"saves", "build/saves"};
        std::string emptyDir;
        for (const char* candidate : candidates) {
            std::error_code ec;
            if (!std::filesystem::is_directory(candidate, ec) || ec) continue;
            if (dirHasScene(candidate)) { savesDir = candidate; break; }
            if (emptyDir.empty()) emptyDir = candidate;
        }
        if (savesDir.empty() && !emptyDir.empty()) savesDir = emptyDir;
    }
    if (!savesDir.empty()) {
        std::string dir = savesDir;
        while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
        if (basenameOf(dir) != "saves") {
            fprintf(stderr, "note: the save code looks for a directory named "
                            "'saves'; using %s anyway\n", dir.c_str());
        }
        // run from the directory that holds "saves"
        size_t slash = dir.find_last_of('/');
        std::string parent = slash == std::string::npos ? std::string()
                                                        : dir.substr(0, slash);
        if (!parent.empty()) {
            std::error_code ec;
            std::filesystem::current_path(parent, ec);
            if (ec) {
                fprintf(stderr, "cannot chdir to %s\n", parent.c_str());
                return 2;
            }
        }
    }

    if (scene.empty()) {
        char last[64] = {};
        if (!save_last_scene(last, sizeof(last))) {
            fprintf(stderr, "no scene given and no last scene found\n");
            return 2;
        }
        scene = last;
    }

    materials_load();   // keep the offline renderer on the game's table
    rt_set_backend(backend);
    if (!rt_init(width, height)) { fprintf(stderr, "rt_init failed\n"); return 1; }
    rt_set_trace_dist(traceDist);

    // save_set_scene() refreshes the scene's lastOpened stamp; a render
    // must not change the save, so the meta file is restored afterwards.
    std::string metaPath = std::string("saves/") + scene + "/meta.bin";
    std::vector<unsigned char> metaBackup;
    {
        FILE* mf = fopen(metaPath.c_str(), "rb");
        if (mf) {
            unsigned char buf[512];
            size_t n;
            while ((n = fread(buf, 1, sizeof(buf), mf)) > 0)
                metaBackup.insert(metaBackup.end(), buf, buf + n);
            fclose(mf);
        }
    }

    // check before save_set_scene(): that call creates the scene
    // directory, and a failed run must not litter the save root
    if (!save_scene_exists(scene.c_str())) {
        fprintf(stderr, "scene %s does not exist in %s\n", scene.c_str(),
                savesDir.empty() ? "." : savesDir.c_str());
        return 2;
    }
    save_set_scene(scene.c_str());

    World w;
    w.init();
    const int preset = save_scene_preset(scene.c_str());
    w.setTerrainEnabled(preset != SCENE_PRESET_VOID);
    if (hasWindow) w.setWindowChunks3(winX, winY, winZ);
    else w.setWindowChunks(dist);
    // an explicit window origin has to be set before the save is replayed:
    // the first window pack then maps every chunk of the save to its slot
    // directly (a later origin change would rotate the ring step by step)
    if (hasWindowOrigin) {
        w.winCX = winOX; w.winCY = winOY; w.winCZ = winOZ;
        w.windowDirty = true;
    }

    // the journal is replayed over the set snapshots, exactly like a load
    if (save_world_exists()) {
        save_load_world(w);
    } else {
        if (preset == SCENE_PRESET_VOID) w.setLargeAbs(0, 0, 0, MAT_LIGHT);
        else if (preset == SCENE_PRESET_DEMO) w.buildDemo();
        // A fresh demo/void scene may still carry MCP edits (atmo entities,
        // blocks): seed first, then replay the journal over it.
        save_vol_entities_load(w);
        JournalReader jr;
        if (save_journal_begin(jr)) {
            bool done = false;
            while (!done) save_journal_step(w, jr, (size_t)1 << 20, done);
        }
    }

    // the world state carries the player position and the world clock
    WorldState st;
    bool haveState = save_state_load(st);
    if (haveState) {
        if (!daytimeSet) daytime = float(st.dayTime);
        if (usePlayer) {
            // the stored position is window-local to the stored window origin
            pos[0] = double(st.winCX) * 8.0 + st.px;
            pos[1] = double(st.winCY) * 8.0 + st.py;
            pos[2] = double(st.winCZ) * 8.0 + st.pz;
            yaw = st.yaw;
            pitch = st.pitch;
            hasYawPitch = true;
            hasPos = true;
        }
    }

    if (materialize) {
        auto fdiv = [](int64_t v, int64_t d) {
            return v >= 0 ? v / d : -(((-v) + d - 1) / d);
        };
        int64_t x0 = std::min(matBox[0], matBox[3]);
        int64_t y0 = std::min(matBox[1], matBox[4]);
        int64_t z0 = std::min(matBox[2], matBox[5]);
        int64_t x1 = std::max(matBox[0], matBox[3]);
        int64_t y1 = std::max(matBox[1], matBox[4]);
        int64_t z1 = std::max(matBox[2], matBox[5]);
        int64_t cx0 = fdiv(x0, 8), cy0 = fdiv(y0, 8), cz0 = fdiv(z0, 8);
        int64_t cx1 = fdiv(x1, 8), cy1 = fdiv(y1, 8), cz1 = fdiv(z1, 8);
        int64_t chunks = 0;
        for (int64_t cz = cz0; cz <= cz1; ++cz)
            for (int64_t cy = cy0; cy <= cy1; ++cy)
                for (int64_t cx = cx0; cx <= cx1; ++cx) {
                    w.ensureChunk(cx, cy, cz);
                    ++chunks;
                }
        WorldState flushState;
        save_state_load(flushState);
        save_flush(w, flushState);
        if (!metaBackup.empty()) {
            // materialize must not change the scene's lastOpened stamp
            FILE* mf = fopen(metaPath.c_str(), "wb");
            if (mf) {
                fwrite(metaBackup.data(), 1, metaBackup.size(), mf);
                fclose(mf);
            }
        }
        printf("{\n  \"scene\": \"%s\",\n  \"materialized_chunks\": %lld,\n"
               "  \"bounds\": [%lld, %lld, %lld, %lld, %lld, %lld]\n}\n",
               scene.c_str(), (long long)chunks,
               (long long)x0, (long long)y0, (long long)z0,
               (long long)x1, (long long)y1, (long long)z1);
        return 0;
    }

    if (!hasPos) {
        fprintf(stderr, "no camera position: pass --pos or --player\n");
        return 2;
    }

    // A single camera given on the command line becomes one shot.
    if (shots.empty()) {
        Shot s;
        for (int k = 0; k < 3; ++k) s.pos[k] = pos[k];
        for (int k = 0; k < 3; ++k) s.target[k] = target[k];
        s.hasTarget = hasTarget;
        s.hasYawPitch = hasYawPitch;
        s.yaw = yaw;
        s.pitch = pitch;
        shots.push_back(s);
    }

    // Centre the render window on the first camera, so every shot stays in
    // the loaded region.
    {
        int64_t camCX = (int64_t)floor(shots[0].pos[0] / 8.0);
        int64_t camCY = (int64_t)floor(shots[0].pos[1] / 8.0);
        int64_t camCZ = (int64_t)floor(shots[0].pos[2] / 8.0);
        w.winCX = camCX - w.winChunksX / 2;
        w.winCY = camCY - w.winChunksY / 2;
        w.winCZ = camCZ - w.winChunksZ / 2;
        if (hasWindowOrigin) {
            w.winCX = winOX;
            w.winCY = winOY;
            w.winCZ = winOZ;
        }
        w.windowDirty = true;
    }
    w.setLOD(true, 12, 96);
    w.beginFarLOD();
    w.waitFarLOD();
    w.syncGPU();

    tex_load_all();
    tex_upload_gpu();

    printf("{\n");
    printf("  \"scene\": \"%s\",\n", scene.c_str());
    printf("  \"directory\": \"%s\",\n", save_scene_directory().c_str());
    printf("  \"window_chunk_origin\": [%lld, %lld, %lld],\n",
           (long long)w.winCX, (long long)w.winCY, (long long)w.winCZ);
    printf("  \"render_distance_chunks\": %d,\n", dist);
    printf("  \"daytime\": %.3f,\n", daytime);
    printf("  \"images\": [\n");

    bool first = true;
    for (size_t si = 0; si < shots.size(); ++si) {
        const Shot& s = shots[si];
        // The renderer works in window-local coordinates; the caller (an
        // agent) thinks in absolute block coordinates.  The window origin
        // was set above, so this is a plain offset.
        float3 campos = f3(float(s.pos[0] - w.originX()),
                           float(s.pos[1] - w.originY()),
                           float(s.pos[2] - w.originZ()));
        float3 fwd;
        if (s.hasYawPitch && !s.hasTarget) {
            Player p;
            p.yaw = s.yaw;
            p.pitch = s.pitch;
            fwd = playerForward(p);
        } else {
            float3 t = f3(float(s.target[0] - w.originX()),
                          float(s.target[1] - w.originY()),
                          float(s.target[2] - w.originZ()));
            float3 d = t - campos;
            if (len3(d) < 1e-6f) d = f3(0.f, 0.f, -1.f);
            fwd = norm3(d);
        }
        float3 right = norm3(cross3(fwd, f3(0.f, 1.f, 0.f)));
        float3 up = norm3(cross3(right, fwd));

        CamParams cam{};
        cam.pos = campos;
        cam.fwd = fwd;
        cam.right = right;
        cam.up = up;
        cam.tanHalfFov = tanf(fov * 0.5f * 3.14159265f / 180.f);
        cam.aspect = float(width) / float(height);
        cam.exposure = exposure;
        cam.contrast = contrast;
        cam.dayTime = daytime;
        cam.blend = 1.f;
        cam.originX = float(w.originX());
        cam.originY = float(w.originY());
        cam.originZ = float(w.originZ());
        cam.width = width;
        cam.height = height;
        cam.spp = spp;
        cam.bounces = 6;
        cam.gi = 1;
        cam.shadows = 1;
        cam.cloudQuality = 2;
        cam.tonemapCurve = 0;
        if (cloudCover >= 0.f) {
            cam.atmo.cloudL0Coverage *= cloudCover;
            cam.atmo.cloudL1Coverage *= cloudCover;
            cam.atmo.cloudL2Coverage *= cloudCover;
            cam.atmo.cloudL3Coverage *= cloudCover;
        }
        if (cloudTowers >= 0.f) cam.cloudTowers = cloudTowers;
        if (overcast >= 0.f) cam.overcast = overcast;
        if (cloudDensity >= 0.f) cam.cloudDensity = cloudDensity;
        if (cloudHeight > 0.f) {
            cam.atmo.cloudL0Height *= cloudHeight;
            cam.atmo.cloudL1Height *= cloudHeight;
            cam.atmo.cloudL2Height *= cloudHeight;
            cam.atmo.cloudL3Height *= cloudHeight;
        }
        cam.rngSeed = 123;
        cam.frame = 1;
        if (lowSpec) {
            // one deterministic frame is complete as drawn, so the whole
            // accumulation loop collapses to a single render
            rt_apply_low_spec(cam);
            rt_set_trace_dist(160.f);
        }

        for (int f = 1; f <= frames; ++f) {
            cam.frame = f;
            cam.blend = lowSpec ? 1.f : 1.f / float(f);
            cam.accumSamples = lowSpec ? 1.f : float(f);
            rt_render(cam);
        }

        std::string path = outPath;
        if (shots.size() > 1) {
            size_t dot = outPath.find_last_of('.');
            size_t slash = outPath.find_last_of('/');
            std::string stem = outPath;
            std::string ext = ".ppm";
            if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
                stem = outPath.substr(0, dot);
                ext = outPath.substr(dot);
            }
            char suffix[32];
            snprintf(suffix, sizeof(suffix), "_%02zu", si);
            path = stem + suffix + ext;
        }
        writePPM(path.c_str(), rt_pixels(), width, height);

        if (!first) printf(",\n");
        first = false;
        printf("    {\"file\": \"%s\", \"width\": %d, \"height\": %d, "
               "\"pos\": [%.3f, %.3f, %.3f], \"fwd\": [%.4f, %.4f, %.4f], "
               "\"fov\": %.1f, \"frames\": %d, \"spp\": %d}",
               path.c_str(), width, height, s.pos[0], s.pos[1], s.pos[2],
               fwd.x, fwd.y, fwd.z, fov, frames, spp);
        fflush(stdout);
    }
    printf("\n  ]\n}\n");

    rt_shutdown();

    // put the scene metadata back the way we found it
    if (!metaBackup.empty()) {
        FILE* mf = fopen(metaPath.c_str(), "wb");
        if (mf) {
            fwrite(metaBackup.data(), 1, metaBackup.size(), mf);
            fclose(mf);
        }
    }
    return 0;
}
