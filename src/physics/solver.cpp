#include "solver.h"
#include "materials.h"

#include <cmath>

namespace phys {

Mat3 quatMatrix(float4 q) {
    float x = q.x, y = q.y, z = q.z, w = q.w;
    return { { { 1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y) },
               { 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x) },
               { 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y) } } };
}
float3 mul(const Mat3& m, float3 v) {
    return f3(m.m[0][0] * v.x + m.m[0][1] * v.y + m.m[0][2] * v.z,
              m.m[1][0] * v.x + m.m[1][1] * v.y + m.m[1][2] * v.z,
              m.m[2][0] * v.x + m.m[2][1] * v.y + m.m[2][2] * v.z);
}
float3 mulTranspose(const Mat3& m, float3 v) {
    return f3(m.m[0][0] * v.x + m.m[1][0] * v.y + m.m[2][0] * v.z,
              m.m[0][1] * v.x + m.m[1][1] * v.y + m.m[2][1] * v.z,
              m.m[0][2] * v.x + m.m[1][2] * v.y + m.m[2][2] * v.z);
}
float4 quatMul(float4 a, float4 b) {
    return float4{a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
                  a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                  a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
                  a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
float4 quatNormalize(float4 q) {
    float l = sqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    return l > 1e-9f ? float4{q.x / l, q.y / l, q.z / l, q.w / l}
                     : float4{0.f, 0.f, 0.f, 1.f};
}

MaterialPhysics materialPhysics(uint8_t mat) {
    MaterialPhysics m;
    m.friction = matFriction(mat);
    m.drag = matDrag(mat);
    // A little bounce is enough for voxel bodies; liquids and foliage absorb
    // the impact instead of ringing.
    if (matIsLiquid(mat)) m.restitution = 0.f;
    else if (matIsPlant(mat)) m.restitution = 0.04f;
    else m.restitution = 0.12f;
    m.density = matIsLiquid(mat) ? 1.f : 2.0f;
    return m;
}

float3 BodyState::pointVelocity(float3 r) const {
    return vel + cross3(angvel, r);
}

void BodyState::applyImpulse(float3 r, float3 J) {
    vel = vel + J * invMass;
    if (invInertia.x == 0.f && invInertia.y == 0.f && invInertia.z == 0.f)
        return;
    Mat3 R = quatMatrix(q);
    float3 rJ = cross3(r, J);
    float3 rl = mulTranspose(R, rJ);
    angvel = angvel + mul(R, f3(rl.x * invInertia.x, rl.y * invInertia.y,
                               rl.z * invInertia.z));
}

void BodyState::wake() {
    active = true;
    asleep = false;
}

float effectiveMass(const BodyState& body, float3 r, float3 n, float3* rxnOut) {
    if (body.invMass <= 0.f) return 0.f;
    float3 rxn = cross3(r, n);
    if (rxnOut) *rxnOut = rxn;
    float ang = 0.f;
    if (body.invInertia.x != 0.f || body.invInertia.y != 0.f ||
        body.invInertia.z != 0.f) {
        Mat3 R = quatMatrix(body.q);
        float3 rl = mulTranspose(R, rxn);
        float3 iw = mul(R, f3(rl.x * body.invInertia.x,
                              rl.y * body.invInertia.y,
                              rl.z * body.invInertia.z));
        // k = 1/m + (r x n)^T I^-1 (r x n)
        ang = dot3(rxn, iw);
    }
    return body.invMass + ang;
}

void MomentumLedger::clear() {
    for (int i = 0; i < 3; ++i) { world[i] = 0; external[i] = 0; }
}
void MomentumLedger::addWorld(float3 J) {
    world[0] += J.x; world[1] += J.y; world[2] += J.z;
}
void MomentumLedger::addExternal(float3 J) {
    external[0] += J.x; external[1] += J.y; external[2] += J.z;
}

namespace { MomentumLedger* g_ledger = nullptr; }
void setActiveLedger(MomentumLedger* ledger) { g_ledger = ledger; }
MomentumLedger* activeLedger() { return g_ledger; }

float solveContact(Contact& c, MomentumLedger* ledger) {
    if (!c.a || !c.a->active || c.a->invMass <= 0.f) return 0.f;
    BodyState& A = *c.a;
    BodyState* B = c.b;
    if (B && (!B->active || B->invMass <= 0.f)) B = nullptr;

    float3 rA = f3((float)(c.px - A.px), (float)(c.py - A.py),
                   (float)(c.pz - A.pz));
    float3 vA = A.pointVelocity(rA);
    float3 rB{}, vB{};
    if (B) {
        rB = f3((float)(c.px - B->px), (float)(c.py - B->py),
                (float)(c.pz - B->pz));
        vB = B->pointVelocity(rB);
    }
    const float vn = dot3(vA - vB, c.n);
    if (vn <= 0.f) return 0.f; // separating

    float k = effectiveMass(A, rA, c.n);
    if (B) k += effectiveMass(*B, rB, c.n);
    if (k <= 1e-9f) return 0.f;

    const float jn = (1.f + c.restitution) * vn / k; // impulse on A is -n*jn
    A.applyImpulse(rA, -c.n * jn);
    if (B) B->applyImpulse(rB, c.n * jn);
    else if (ledger) ledger->addWorld(c.n * jn);
    A.wake();
    if (B) B->wake();

    // ---- Coulomb friction along the post-normal relative slip
    float3 vA2 = A.pointVelocity(rA);
    float3 vB2 = B ? B->pointVelocity(rB) : f3(0.f, 0.f, 0.f);
    float3 rel = vA2 - vB2;
    float3 vt = rel - c.n * dot3(rel, c.n);
    const float vtLen = len3(vt);
    if (vtLen > 1e-5f && c.friction > 0.f && jn > 0.f) {
        float3 t = vt / vtLen;
        float kt = effectiveMass(A, rA, t);
        if (B) kt += effectiveMass(*B, rB, t);
        if (kt > 1e-9f) {
            float jt = vtLen / kt;
            const float jtMax = c.friction * jn;
            if (jt > jtMax) jt = jtMax;
            A.applyImpulse(rA, -t * jt);
            if (B) B->applyImpulse(rB, t * jt);
            else if (ledger) ledger->addWorld(t * jt);
        }
    }
    return jn;
}

} // namespace phys
