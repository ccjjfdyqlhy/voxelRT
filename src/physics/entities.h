#pragma once
// Voxel rigid bodies ("enhanced physics"): a region the HAND tool
// physicalizes becomes one rigid body. Its voxels leave the world mirror
// (the save keeps the originals until the body settles), the simulation
// owns them, and every frame they are re-stamped into the mirror at the
// body's position so the renderer and the player collision see them.
//
// Dynamics: mass from the voxel count, centre of mass from the voxel
// distribution, box-model inertia about the COM, quaternion orientation.
// Collisions against the voxel world and the player resolve with impulses
// applied at the contact point, so linear AND angular momentum respond
// correctly (a corner hit spins the body). Between bodies the impulse
// exchange conserves momentum exactly.

#include "world.h"
#include "physics.h"
#include "tools.h"

#include <vector>
#include <unordered_set>
#include <climits>

inline float4 f4q(float x, float y, float z, float w) {
    float4 q; q.x = x; q.y = y; q.z = z; q.w = w; return q;
}

struct VoxelBody {
    // body-local small-cell grid, x-fastest idx=(z*ey+y)*ex+x
    std::vector<uint8_t> cells;
    int ex = 0, ey = 0, ez = 0;
    // occupied AABB inside the grid (small cells, inclusive min / max+1)
    int ox0 = 0, oy0 = 0, oz0 = 0, ox1 = 0, oy1 = 0, oz1 = 0;
    // where the voxels came from (absolute LARGE coords, for bake-out)
    int64_t srcX0 = 0, srcY0 = 0, srcZ0 = 0, srcX1 = 0, srcY1 = 0, srcZ1 = 0;

    // dynamics: p is the WORLD (absolute) position of the centre of mass
    double px = 0, py = 0, pz = 0;
    float3 vel{};
    float4 q = f4q(0.f, 0.f, 0.f, 1.f); // orientation quaternion (x,y,z,w)
    float3 angvel{};
    float mass = 1.f, invMass = 1.f;
    float3 comLocal{};              // COM in body-local block coords
    float3 inertia{}, invInertia{}; // diagonal, body frame (about the COM)
    uint8_t surfaceMat = MAT_STONE; // dominant material: friction/drag source

    bool asleep = false;
    // A body the player created (the DEFINE tool's HAND, the console's
    // `bodies spawn`) stays physical: it is never baked back into static
    // terrain, it keeps its cells in the world mirror and it can be grabbed
    // and shoved again at any time.
    bool keepPhysical = false;
    double restX = 1e30, restY = 1e30, restZ = 1e30; // last-frame COM (rest check)
    float warmup = 0.f;   // counts down; the rest check is off while > 0
    float sleepTimer = 0.f;
    bool grabbed = false;
    bool dead = false;              // baked back into the save

    // the mirror cells this body stamped last frame (absolute small coords)
    std::vector<int64_t> stamped;
    std::unordered_set<int64_t> stampedSet;
    // the window origin the stamps belong to: when the window slides the
    // mirror is rebuilt and the stamps have to be written again
    int64_t stampOX = INT64_MIN, stampOY = INT64_MIN, stampOZ = INT64_MIN;
};

void entitiesClear();
// clear the bodies and remove the transient voxel stamps they left in `w`
void entitiesClearInWorld(World& w);
size_t entityCount();
VoxelBody* entityGet(size_t i);

// physicalize the selection: capture voxels, clear them from the mirror
// (journal untouched - the save keeps the originals until bake), spawn the
// body with its real mass/COM. Returns the body index or -1.
//
// keepPhysical = true keeps the body a physical entity forever: it is
// never baked into static terrain when it comes to rest.
int entityPhysicalize(World& w, const BoxSel& sel, bool keepPhysical = false);

// per-frame simulation + mirror stamping. eye/fwd drive the grab target.
void entitiesTick(World& w, const Player& p, float dt, float3 eye, float3 fwd);

// which live body stamped this absolute small cell (-1 = none)
int entityAtCell(int64_t x, int64_t y, int64_t z);
// the body that stamped this cell (nullptr = none); the player physics
// uses it to exchange momentum with the body it walks into
VoxelBody* entityAtCellBody(int64_t x, int64_t y, int64_t z);

// an impulse J at a world point (absolute blocks): dv = J/m,
// dw = I^-1 ((r x J)) - the "tap it and it spins" shove
void entityImpulse(int idx, double wx, double wy, double wz, float3 J);
void entityImpulse(VoxelBody* b, double wx, double wy, double wz, float3 J);

// grab/drag: the body springs towards eye + fwd * holdDist while held
void entitySetGrab(int idx, bool grab);
bool entityIsGrabbed(int idx);

// the body whose AABB the point is inside of (-1 = none); point absolute
int entityAtPoint(double x, double y, double z);
