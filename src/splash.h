#pragma once
// Startup splash: the studio card shown between window creation and the
// first frame of the game. It covers the seconds the CUDA device needs to
// initialise, which used to be a black window.
//
// The logo is baked into the binary (src/studio_logo.h, generated from
// studio-logo.png), so no image file is loaded at runtime or shipped.
void splashInitGL();              // after the GL context exists
// t     = seconds since the splash appeared (drives the fade in)
// close = 0 while it should stay, rising to 1 to dissolve it away
void splashDraw(float t, float close);
