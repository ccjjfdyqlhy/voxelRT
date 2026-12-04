#pragma once
// Main-menu slideshow background. Scans <executable dir>/config/slideshow for
// PNG files, decodes the next one on a worker thread and draws the current
// one with a fade-to-black transition. The mode and timing come from the
// config: menu_mode, slideshow_seconds and slideshow_random.

void slideshowInit();   // scan the directory once (no images decoded)
void slideshowReload(); // rescan and restart (user pressed RESCAN)
void slideshowDraw(int winW, int winH, float dt);
int  slideshowCount();  // number of PNGs found by the last scan
