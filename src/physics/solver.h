#pragma once
// Shared impulse solver for the unified particle physics.
//
// Every dynamic thing in the game is a particle entity: the player is a
// capsule-shaped particle body, a physicalized build is a voxel-shaped
// particle body, break debris and fluid cells are point particles. They all
// hand their contacts to the same solver here, so the momentum bookkeeping
// (equal and opposite impulses, plus a ledger for the static world) is
// written once instead of four times.
//
// The solver is deliberately small: a contact is a point, a normal, and two
// body states. The caller (player/rigid/debris/fluid) owns the shapes and
// broadphase; the solver owns the impulse maths.

#include "core_types.h"

namespace phys {

// Material properties that every particle entity reads.
struct MaterialPhysics {
    float friction    = 0.5f;  // 0 = ice, 1 = full grip
    float restitution = 0.12f; // normal bounce
    float drag        = 0.08f; // linear air drag per second
    float density     = 1.f;   // relative mass per unit volume
};
MaterialPhysics materialPhysics(uint8_t mat);

// A body state as the solver sees it: COM, linear/angular velocity,
// orientation, inverse mass and body-frame inverse inertia. A point
// particle uses invInertia = 0 and a fixed orientation.
struct BodyState {
    double px = 0, py = 0, pz = 0; // absolute block coordinates of the COM
    float3 vel{};
    float3 angvel{};
    float4 q{0.f, 0.f, 0.f, 1.f};
    float  invMass = 0.f;
    float3 invInertia{};
    uint8_t mat = MAT_STONE;
    bool active = false;
    bool asleep = false;

    float3 pointVelocity(float3 r) const;
    // apply an impulse J at offset r from the COM (absolute world frame)
    void applyImpulse(float3 r, float3 J);
    void wake();
};

// A resolved contact. n points from A toward B; B == nullptr means the
// static voxel world (infinite mass).
struct Contact {
    BodyState* a = nullptr;
    BodyState* b = nullptr;
    double px = 0, py = 0, pz = 0; // contact point, absolute blocks
    float3 n{0.f, 1.f, 0.f};
    float  restitution = 0.f;
    float  friction    = 0.5f;
};

// Momentum accounts. Dynamic momentum is sampled by the owner; the ledger
// records what the solver gives to the immovable world and what external
// forces (gravity, player input) add, so the total can be checked.
struct MomentumLedger {
    double world[3] = {0, 0, 0};
    double external[3] = {0, 0, 0};
    void clear();
    void addWorld(float3 J);
    void addExternal(float3 J);
};

// The ledger the current fixed step is recording into. PhysicsWorld sets it
// while it runs the player/rigid/debris steppers, so their static contacts
// land in one place instead of vanishing.
void setActiveLedger(MomentumLedger* ledger);
MomentumLedger* activeLedger();

// Solve one contact with a sequential impulse. Returns the normal impulse
// magnitude (0 when the bodies are separating).
float solveContact(Contact& c, MomentumLedger* ledger = nullptr);

// ---- small rigid-body helpers shared by the player/rigid/debris code ----
struct Mat3 { float m[3][3]; };
Mat3 quatMatrix(float4 q);
float3 mul(const Mat3& m, float3 v);
float3 mulTranspose(const Mat3& m, float3 v);
float4 quatMul(float4 a, float4 b);
float4 quatNormalize(float4 q);

// Effective inverse mass along n for a body at offset r.
float effectiveMass(const BodyState& body, float3 r, float3 n,
                    float3* rxn = nullptr);

} // namespace phys
