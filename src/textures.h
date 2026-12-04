#pragma once
// Per-voxel textures ("体素贴图"): one file per texture material.
//
// Phase 1 uses color matrices encoded as standard PPM images (P3 ASCII or P6
// binary). Every *.ppm file under textures/ becomes one texture material with
// material id MAT_TEX_BASE + i (files sorted by name for a stable mapping).
// The texture is sampled by the path tracer as a diffuse surface: per-face UV
// for large/small blocks and spherical UV for spheres. A later phase can add
// real image formats (PNG/JPEG) through the same loader/upload path.
//
// The CPU keeps the source pixels for UI (representative colour = the matrix
// average) and packs them into a concatenated RGBA8 buffer that is uploaded to
// every GPU device (see rt_upload_textures).

#include "core_types.h"

#include <cstdint>
#include <string>
#include <vector>

struct VoxelTexture {
    std::string name;            // file name without extension
    int         w = 0, h = 0;
    std::vector<unsigned char> rgb; // w * h * 3 bytes
    float       avgR = 0.5f, avgG = 0.5f, avgB = 0.5f;
};

// load all textures/*.ppm (sorted by name); call once at startup
void tex_load_all();

int  tex_count();                 // number of loaded textures
const VoxelTexture* tex_get(int i);

// material id / index helpers
inline uint8_t tex_mat(int i) { return (uint8_t)(MAT_TEX_BASE + i); }
bool tex_is_texture(uint8_t mat);       // mat >= MAT_TEX_BASE
int  tex_index(uint8_t mat);            // -1 if not a texture material

// representative colour of a material (texture average; builtins use their
// own tables in the caller, so this is only meaningful for texture materials)
void tex_color(uint8_t mat, float& r, float& g, float& b);

// pack every texture into a concatenated RGBA8 buffer + offset/size tables
// (offset has count + 1 entries) ready for rt_upload_textures
void tex_build_gpu(std::vector<unsigned char>& data,
                   std::vector<int>& offset, std::vector<int>& size);

// build the packed buffers and upload them to every GPU device
void tex_upload_gpu();
