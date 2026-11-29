#pragma once
// The maps: a corner minimap and a fullscreen map (Enter toggles it).
//
// Both are top-down colour views of the world built from the same sampler:
//   - far columns come from the procedural generator (terrainLODColumn,
//     pure and deterministic - same terrain the chunks generate from), and
//   - columns inside the fine render window are overlaid with what is
//     actually in the chunk cache, so player edits and flowing water show
//     up near the player.
// The overlay is snapshotted on the MAIN thread (the chunk cache is not
// safe to read from a worker while the window streams); the per-pixel
// sampling and the hillshading run on a worker thread so a big fullscreen
// refresh never stalls a frame. The result uploads to one GL texture per
// map and is drawn with the UI's ortho 2D pass.
//
// Orientation: north-up (north = -Z, the yaw-0 look direction), so screen
// right = +X (east) and screen up = -Z (north).
//
//   minimap    always-on corner view (M toggles it): 1 block/px around the
//              player, north-up, rotating heading arrow.
//   fullscreen Enter opens/closes. Wheel zooms (1..16 blocks/px), WASD /
//              arrows / left-drag pan, R recenters on the player.

#include <cstdint>

struct World;

void mapInit(int winW, int winH);
void mapShutdown();

bool mapFullscreenOpen();
void mapSetFullscreen(bool open);
bool mapMinimapEnabled();
void mapToggleMinimap();
// drop the sampled images (a new scene was opened; the old ones show the
// previous world) - the next tick resamples around the player
void mapReset();

// Per-frame upkeep (main thread): schedules minimap refreshes, polls the
// background samplers and swaps in finished images. absX/absZ/absY is the
// player's exact absolute position (window origin + local float).
void mapTick(World& w, double absX, double absY, double absZ, float yaw, float dt);

// Keys while the fullscreen map is open (called instead of the game keys).
void mapKey(int keysym);
// Mouse: X11 top-left origin, like processEvents delivers them.
void mapClick(int x, int y);
void mapMotion(int x, int y);
void mapRelease(int x, int y);
void mapWheel(int dir);
// the window lost the pointer (FocusOut): drop a hanging map drag
void mapFocusOut();

// Drawing (UI ortho space, bottom-left origin). No-ops when closed/hidden.
void mapDrawMinimap();
void mapDrawFullscreen();

// true while a fullscreen-map refresh is in flight (for tests / smoke)
bool mapSamplingBusy();
