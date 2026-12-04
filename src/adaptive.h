#pragma once
// Adaptive internal resolution: the frame budget, the learned cost model and
// the controller state machine. The state lives in adaptive.cpp; main.cpp,
// the debug panel and the `perf` command read it through this header.

struct FrameCostModel {
    float a = -1.f;  // scale-independent part (ms); < 0 = not learned yet
    float b = -1.f;  // part proportional to the pixel count (ms)
    float at(float s) const { return a < 0.f ? -1.f : a + b * s * s; }
    // true when even the smallest supported scale cannot reach the budget,
    // i.e. the remaining excess is not something the resolution owns
    bool unreachable(float budget, float lo) const {
        return a >= 0.f && at(lo) > budget * 1.05f;
    }
};

extern float          g_adaptiveScale;  // extra multiplier on the render scale
extern int            g_adaptiveParked; // settled: no fresh measurement needed
extern FrameCostModel g_costModel;
extern float          g_costFloor;

float adaptiveBudgetMs();
void  stepAdaptiveResolution(bool rendering, bool converged, bool viewMoving,
                             float frameMs, float frameDt = 1.f / 60.f);

// Test hook: replay a scripted timeline and return the final scale, or -1 if
// the controller ever left the supported range.
float adaptiveSimulate(const int* rendered, const int* converged,
                       const int* moving, const float* frameMs, int frames);
