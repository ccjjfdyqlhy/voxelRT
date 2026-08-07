#pragma once
// Player physics: gravity, jumping, AABB collision against the voxel world
// (both large and small blocks, sampled at small-block resolution) and spheres.

#include "renderer.h"
#include "world.h"

struct Player {
    float3 pos { 0, 0, 0 };   // feet center
    float3 vel { 0, 0, 0 };
    float  yaw = 0.f, pitch = 0.f;
    bool   onGround = false;
    bool   fly = false;

    static constexpr float HALF_W = 0.30f;  // half width  -> 0.6 wide
    static constexpr float HEIGHT = 2.0f;   // exactly 2 large blocks tall
    static constexpr float EYE    = 1.7f;   // eye height above feet
};

// view basis from yaw/pitch
inline float3 playerForward(const Player& p) {
    float cp = cosf(p.pitch);
    return f3(sinf(p.yaw) * cp, sinf(p.pitch), -cosf(p.yaw) * cp);
}
inline float3 playerRight(const Player& p) {
    return norm3(cross3(playerForward(p), f3(0, 1, 0)));
}

// integrate one step: applies gravity (unless flying), moves with collision.
// Player position is in window-local coordinates (see world.h); the world
// is non-const because collision queries may generate chunks on demand.
void playerStep(Player& p, World& w, float dt);

// does a large-block AABB at cell (x,y,z) overlap the player?
bool blockOverlapsPlayer(const Player& p, float minx, float miny, float minz,
                         float maxx, float maxy, float maxz);
