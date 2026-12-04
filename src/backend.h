#pragma once
// Renderer backend identifiers and names.
//
// This is the one part of the backend contract the UI needs: which engine is
// selected and what to call it. Keeping it out of rt_api.h lets screens show
// the active engine without pulling the whole renderer interface.

// 0 = software DDA path (default), 1 = OptiX (per-chunk BLAS + TLAS),
// 2 = VoxelRT3 (cell GAS -> cluster IAS -> TLAS)
#define RT_BACKEND_DDA   0
#define RT_BACKEND_OPTIX 1
#define RT_BACKEND_RT3   2

// Human-readable name for logs, the debug panel and the options screen.
const char* rt_backend_name(int backend);
