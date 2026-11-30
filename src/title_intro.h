#pragma once
// Startup title sequence: the opening animation shown once, before the main
// menu. It is drawn over the blitted ray-traced menu frame.
//
//  1. the full name, one word per line, fades in centred on the screen
//  2. the first letter of every word is emphasised in turn
//  3. the four letters fly together into "V2RT", re-centred in the middle
//  4. the mark glides into the menu column, where it becomes the menu title
//  5. the buttons and the hint line then fade in under it
//
// The background arrives at the same time: the title scene (the ray-traced
// demo world behind the menu) is revealed from an opaque deep grey.
//
// Everything is driven by elapsed time and eased with damped-spring curves
// (closed form, so the motion is identical at any frame rate and survives a
// dropped frame). This module only decides where and how visible things are;
// the glyphs are drawn in ui.cpp, where the font lives.

// Lasts 5.6 s: words 0.1-2.4, letters pop 1.0-2.6, gather 2.4-3.4,
// hold 3.4-3.85, glide to the menu 3.85-5.0, chrome 4.85-5.6.
// Kept in sync with the constants in title_intro.cpp.
constexpr float TITLE_INTRO_DURATION = 5.60f;

void  titleIntroStart();               // (re)start the sequence from t = 0
void  titleIntroUpdate(float dt);      // advance the clock (called every frame)
float titleIntroTime();                // seconds since start
bool  titleIntroRunning();             // false once the sequence has finished
void  titleIntroSkip();                // start a short cross-fade to the menu
// 0..1 progress of the skip cross-fade (0 while the sequence plays normally).
// The intro keeps drawing its current frame and fades it out over this, while
// the resting menu fades in underneath.
float titleIntroSkipFade();

// The full name, one word per line (index 0 = topmost word). The first
// letter of each word spells the mark, "V2RT".
const char* titleIntroWord(int i);
int         titleIntroWordCount();
extern const char* const TITLE_INTRO_MARK;

// The menu geometry the sequence has to land on, in pixels (y up from the
// bottom edge, the ui.cpp drawing space).
struct TitleIntroAnchor {
    float winW, winH;       // the window
    float markLeft, markY;  // the resting menu title's left edge / em-box bottom
    float markScale;        // the resting menu title's font scale
};
void titleIntroSetAnchor(const TitleIntroAnchor& a);

// Everything the drawing code needs, in the same pixel space.
struct TitleIntroLayout {
    // the four words before the letters leave them
    float wordX[4];       // left edge of the word (centred on the screen)
    float wordY[4];       // baseline of the word (em-box bottom)
    float wordAlpha[4];   // 0..1
    float wordRise[4];    // vertical offset already applied, + is up
    // the four first letters while they pop and gather
    float letterCx[4];    // centre of the glyph
    float letterCy[4];
    float letterScale[4]; // multiplier on the big scale
    float letterAlpha[4];
    float letterGlow[4];  // 0..1 emphasis (tint + halo)
    // the merged mark "V2RT"
    float markCx, markCy;     // centre of its em box
    float markScale;          // font scale
    float markAlpha;          // 0..1 (fades in as the letters become it)
    float markPop;            // 0..1 inflate/deflate when it forms
    float glide;              // 0..1 progress of the glide into the menu
    float dim;                // 0..1 dark veil over the title scene
    float chrome;             // 0..1 menu buttons + hint line
    float blinds;             // 0..1 progress of the louver wipe into the menu
    float bigScale;           // the big font scale used for the words
};
TitleIntroLayout titleIntroLayout();

// Glyph metrics the composition needs (the baked font lives in ui.cpp).
struct TitleIntroMetrics {
    float em;                                   // font em at scale 1 (12 px)
    int   adv[4];                               // advance of each mark char
    int   wordAdv[4];                           // advance of each whole word
};
void titleIntroSetMetrics(const TitleIntroMetrics& m);
