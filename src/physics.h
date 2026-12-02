#pragma once
// Player physics: gravity, jumping, AABB collision against the voxel world
// (both large and small blocks, sampled at small-block resolution) and spheres.

#include "core_types.h"
#include "world.h"

struct Player {
    float3 pos { 0, 0, 0 };   // feet center
    float3 vel { 0, 0, 0 };
    float  yaw = 0.f, pitch = 0.f;
    bool   onGround = false;
    bool   fly = false;

    // ---- water
    // The player is a 0.6 x 2.0 x 0.6 box. The physics samples the voxel
    // field around it to find out how much of that box is in water, and the
    // buoyancy, the drag and the swim controls all work off that number.
    bool   inWater   = false; // part of the body is submerged
    bool   headUnder = false; // the eye is below the surface
    float  submerged = 0.f;    // 0..1 fraction of the body in water

    // Horizontal intent. The game loop resolves the camera direction into a
    // direction and a speed; the physics applies it, because swimming needs
    // its own acceleration and drag instead of the instant velocity the
    // dry-land movement uses.
    float3 wishDir   { 0, 0, 0 };
    float  wishSpeed = 0.f;
    float  waterInput = 0.f;   // -1 = swim down, +1 = swim up

    static constexpr float HALF_W = 0.30f;  // half width  -> 0.6 wide
    static constexpr float HEIGHT = 2.0f;   // exactly 2 large blocks tall
    static constexpr float EYE    = 1.7f;   // eye height above feet
    // inertial mass in the same unit the rigid bodies use (one large block
    // of average density = 1.0): the player exchanges momentum with bodies
    // through this, so shoving a light crate barely slows you and a body
    // slamming into you carries real momentum
    static constexpr float MASS = 2.0f;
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
