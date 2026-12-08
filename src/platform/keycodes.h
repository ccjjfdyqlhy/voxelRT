#pragma once
// ---------------------------------------------------------------- keycodes
// Neutral key ids.
//
// config.cfg stores the key of every binding as a raw integer ("bind_forward
// 119"). Those integers used to be X11 keysyms, so the KEY_* ids below keep
// the X11 values: a config written on Linux keeps working on Windows and the
// other way round, no migration needed.
//
// The X11 backend passes the keysym through unchanged; the Win32 backend maps
// the virtual-key code of WM_KEYDOWN/WM_KEYUP onto the same ids.
//
// The names returned by keyName() are the X11 ones (XKeysymToString), so the
// key-bind labels in the options panel do not change when the port lands.

#include <cstdint>

using KeyId = int32_t;

// --- the ids (values are the X11 keysyms) --------------------------------
constexpr KeyId KEY_SPACE       = 0x0020;
constexpr KeyId KEY_PLUS        = 0x002B;
constexpr KeyId KEY_MINUS       = 0x002D;
constexpr KeyId KEY_SLASH       = 0x002F;
constexpr KeyId KEY_0           = 0x0030;
constexpr KeyId KEY_1           = 0x0031;
constexpr KeyId KEY_2           = 0x0032;
constexpr KeyId KEY_3           = 0x0033;
constexpr KeyId KEY_4           = 0x0034;
constexpr KeyId KEY_5           = 0x0035;
constexpr KeyId KEY_6           = 0x0036;
constexpr KeyId KEY_7           = 0x0037;
constexpr KeyId KEY_8           = 0x0038;
constexpr KeyId KEY_9           = 0x0039;
constexpr KeyId KEY_EQUAL       = 0x003D;
constexpr KeyId KEY_A           = 0x0041;
constexpr KeyId KEY_B           = 0x0042;
constexpr KeyId KEY_C           = 0x0043;
constexpr KeyId KEY_D           = 0x0044;
constexpr KeyId KEY_E           = 0x0045;
constexpr KeyId KEY_F           = 0x0046;
constexpr KeyId KEY_G           = 0x0047;
constexpr KeyId KEY_H           = 0x0048;
constexpr KeyId KEY_I           = 0x0049;
constexpr KeyId KEY_J           = 0x004A;
constexpr KeyId KEY_K           = 0x004B;
constexpr KeyId KEY_L           = 0x004C;
constexpr KeyId KEY_M           = 0x004D;
constexpr KeyId KEY_N           = 0x004E;
constexpr KeyId KEY_O           = 0x004F;
constexpr KeyId KEY_P           = 0x0050;
constexpr KeyId KEY_Q           = 0x0051;
constexpr KeyId KEY_R           = 0x0052;
constexpr KeyId KEY_S           = 0x0053;
constexpr KeyId KEY_T           = 0x0054;
constexpr KeyId KEY_U           = 0x0055;
constexpr KeyId KEY_V           = 0x0056;
constexpr KeyId KEY_W           = 0x0057;
constexpr KeyId KEY_X           = 0x0058;
constexpr KeyId KEY_Y           = 0x0059;
constexpr KeyId KEY_Z           = 0x005A;
constexpr KeyId KEY_UNDERSCORE  = 0x005F;
constexpr KeyId KEY_a           = 0x0061;
constexpr KeyId KEY_b           = 0x0062;
constexpr KeyId KEY_c           = 0x0063;
constexpr KeyId KEY_d           = 0x0064;
constexpr KeyId KEY_e           = 0x0065;
constexpr KeyId KEY_f           = 0x0066;
constexpr KeyId KEY_g           = 0x0067;
constexpr KeyId KEY_h           = 0x0068;
constexpr KeyId KEY_i           = 0x0069;
constexpr KeyId KEY_j           = 0x006A;
constexpr KeyId KEY_k           = 0x006B;
constexpr KeyId KEY_l           = 0x006C;
constexpr KeyId KEY_m           = 0x006D;
constexpr KeyId KEY_n           = 0x006E;
constexpr KeyId KEY_o           = 0x006F;
constexpr KeyId KEY_p           = 0x0070;
constexpr KeyId KEY_q           = 0x0071;
constexpr KeyId KEY_r           = 0x0072;
constexpr KeyId KEY_s           = 0x0073;
constexpr KeyId KEY_t           = 0x0074;
constexpr KeyId KEY_u           = 0x0075;
constexpr KeyId KEY_v           = 0x0076;
constexpr KeyId KEY_w           = 0x0077;
constexpr KeyId KEY_x           = 0x0078;
constexpr KeyId KEY_y           = 0x0079;
constexpr KeyId KEY_z           = 0x007A;
constexpr KeyId KEY_BACKSPACE   = 0xFF08;
constexpr KeyId KEY_TAB         = 0xFF09;
constexpr KeyId KEY_RETURN      = 0xFF0D;
constexpr KeyId KEY_ESCAPE      = 0xFF1B;
constexpr KeyId KEY_HOME        = 0xFF50;
constexpr KeyId KEY_LEFT        = 0xFF51;
constexpr KeyId KEY_UP          = 0xFF52;
constexpr KeyId KEY_RIGHT       = 0xFF53;
constexpr KeyId KEY_DOWN        = 0xFF54;
constexpr KeyId KEY_PAGE_UP     = 0xFF55;   // X11 spells it "Prior"
constexpr KeyId KEY_PAGE_DOWN   = 0xFF56;   // X11 spells it "Next"
constexpr KeyId KEY_END         = 0xFF57;
constexpr KeyId KEY_KP_ENTER    = 0xFF8D;
constexpr KeyId KEY_KP_ADD      = 0xFFAB;
constexpr KeyId KEY_KP_SUBTRACT = 0xFFAD;
constexpr KeyId KEY_F1          = 0xFFBE;
constexpr KeyId KEY_F2          = 0xFFBF;
constexpr KeyId KEY_F3          = 0xFFC0;
constexpr KeyId KEY_F4          = 0xFFC1;
constexpr KeyId KEY_F5          = 0xFFC2;
constexpr KeyId KEY_F6          = 0xFFC3;
constexpr KeyId KEY_F7          = 0xFFC4;
constexpr KeyId KEY_F8          = 0xFFC5;
constexpr KeyId KEY_F9          = 0xFFC6;
constexpr KeyId KEY_F10         = 0xFFC7;
constexpr KeyId KEY_F11         = 0xFFC8;
constexpr KeyId KEY_F12         = 0xFFC9;
constexpr KeyId KEY_SHIFT_L     = 0xFFE1;
constexpr KeyId KEY_SHIFT_R     = 0xFFE2;
constexpr KeyId KEY_CTRL_L      = 0xFFE3;
constexpr KeyId KEY_CTRL_R      = 0xFFE4;
constexpr KeyId KEY_ALT_L       = 0xFFE9;
constexpr KeyId KEY_ALT_R       = 0xFFEA;
constexpr KeyId KEY_DELETE      = 0xFFFF;

// --- the name shown in the key-bind UI ------------------------------------
// The X11 names (XKeysymToString), so the labels do not change.
inline const char* keyName(KeyId id) {
    switch (id) {
        case KEY_SPACE:       return "space";
        case KEY_RETURN:      return "Return";
        case KEY_ESCAPE:      return "Escape";
        case KEY_BACKSPACE:   return "BackSpace";
        case KEY_TAB:         return "Tab";
        case KEY_DELETE:      return "Delete";
        case KEY_LEFT:        return "Left";
        case KEY_UP:          return "Up";
        case KEY_RIGHT:       return "Right";
        case KEY_DOWN:        return "Down";
        case KEY_HOME:        return "Home";
        case KEY_END:         return "End";
        case KEY_PAGE_UP:     return "Prior";
        case KEY_PAGE_DOWN:   return "Next";
        case KEY_SHIFT_L:     return "Shift_L";
        case KEY_SHIFT_R:     return "Shift_R";
        case KEY_CTRL_L:      return "Control_L";
        case KEY_CTRL_R:      return "Control_R";
        case KEY_ALT_L:       return "Alt_L";
        case KEY_ALT_R:       return "Alt_R";
        case KEY_F1:          return "F1";
        case KEY_F2:          return "F2";
        case KEY_F3:          return "F3";
        case KEY_F4:          return "F4";
        case KEY_F5:          return "F5";
        case KEY_F6:          return "F6";
        case KEY_F7:          return "F7";
        case KEY_F8:          return "F8";
        case KEY_F9:          return "F9";
        case KEY_F10:         return "F10";
        case KEY_F11:         return "F11";
        case KEY_F12:         return "F12";
        case KEY_KP_ENTER:    return "KP_Enter";
        case KEY_KP_ADD:      return "KP_Add";
        case KEY_KP_SUBTRACT: return "KP_Subtract";
        case KEY_EQUAL:       return "equal";
        case KEY_PLUS:        return "plus";
        case KEY_MINUS:       return "minus";
        case KEY_UNDERSCORE:  return "underscore";
        case KEY_SLASH:       return "slash";
        default: break;
    }
    if (id >= KEY_0 && id <= KEY_9) {
        static const char* digits[] = {"0","1","2","3","4","5","6","7","8","9"};
        return digits[id - KEY_0];
    }
    if (id >= KEY_A && id <= KEY_Z) {
        static const char* upper[] = {"A","B","C","D","E","F","G","H","I","J",
                                      "K","L","M","N","O","P","Q","R","S","T",
                                      "U","V","W","X","Y","Z"};
        return upper[id - KEY_A];
    }
    if (id >= KEY_a && id <= KEY_z) {
        static const char* lower[] = {"a","b","c","d","e","f","g","h","i","j",
                                      "k","l","m","n","o","p","q","r","s","t",
                                      "u","v","w","x","y","z"};
        return lower[id - KEY_a];
    }
    return "?";
}

// --- Win32 virtual-key codes (kept numeric so this header stays free of
// --- <windows.h> and can be included from anywhere) ----------------------
namespace win32vk {
// The names are deliberately NOT VK_*: <windows.h> already defines the whole
// VK_* family (winuser.h) as macros, and those would replace the names
// below with their numeric value.
constexpr int kBack      = 0x08;
constexpr int kTab       = 0x09;
constexpr int kReturn    = 0x0D;
constexpr int kShift     = 0x10;
constexpr int kControl   = 0x11;
constexpr int kMenu      = 0x12;
constexpr int kEscape    = 0x1B;
constexpr int kSpace     = 0x20;
constexpr int kPrior     = 0x21;
constexpr int kNext      = 0x22;
constexpr int kEnd       = 0x23;
constexpr int kHome      = 0x24;
constexpr int kLeft      = 0x25;
constexpr int kUp        = 0x26;
constexpr int kRight     = 0x27;
constexpr int kDown      = 0x28;
constexpr int kInsert    = 0x2D;
constexpr int kDelete    = 0x2E;
constexpr int kDigit0    = 0x30;
constexpr int kDigit9    = 0x39;
constexpr int kA         = 0x41;
constexpr int kZ         = 0x5A;
constexpr int kNumpad0   = 0x60;
constexpr int kNumpad9   = 0x69;
constexpr int kMultiply  = 0x6A;
constexpr int kAdd       = 0x6B;
constexpr int kSubtract  = 0x6D;
constexpr int kDivide    = 0x6F;
constexpr int kF1        = 0x70;
constexpr int kF12       = 0x7B;
constexpr int kOem1      = 0xBA;   // ;
constexpr int kOemPlus   = 0xBB;   // =
constexpr int kOemComma  = 0xBC;   // ,
constexpr int kOemMinus  = 0xBD;   // -
constexpr int kOemPeriod = 0xBE;   // .
constexpr int kOem2      = 0xBF;   // /
constexpr int kOem3      = 0xC0;   // `
constexpr int kOem4      = 0xDB;   // [
constexpr int kOem5      = 0xDC;   // backslash
constexpr int kOem6      = 0xDD;   // ]
constexpr int kOem7      = 0xDE;   // '
constexpr int kOem8      = 0xDF;   // `
constexpr int kLShift    = 0xA0;   // the left shift / right shift ...
constexpr int kRShift    = 0xA1;
constexpr int kLCtrl     = 0xA2;
constexpr int kRCtrl     = 0xA3;
constexpr int kLMenu     = 0xA4;
constexpr int kRMenu     = 0xA5;
} // namespace win32vk

// Win32 virtual-key -> neutral id.
//
// The letter case follows the produced character, exactly like the X11
// keysym: shift (or caps lock) turns "w" into "W", so a bind on KEY_w is
// not triggered while shift is held - on both platforms.
//
// Returns 0 for a key the game does not bind.
inline KeyId keyFromWin32Vk(int vk) {
    using namespace win32vk;
    // The letters are always the lower case id: that is what the X11
    // XLookupKeysym(event, 0) returned, and the shift state shows up in the
    // text of the key press instead (the text fields need the shifted
    // character).
    if (vk >= kA && vk <= kZ) return (KeyId)(KEY_a + (vk - kA));
    // digits (the top row)
    if (vk >= kDigit0 && vk <= kDigit9) return (KeyId)(KEY_0 + (vk - kDigit0));
    // numeric keypad: the X11 keysyms have their own ids there
    if (vk >= kNumpad0 && vk <= kNumpad9) {
        switch (vk) {
            case kAdd:      return KEY_KP_ADD;
            case kSubtract: return KEY_KP_SUBTRACT;
            default: break;
        }
        return 0;
    }
    if (vk >= kF1 && vk <= kF12) return (KeyId)(KEY_F1 + (vk - kF1));
    switch (vk) {
        case kBack:      return KEY_BACKSPACE;
        case kTab:       return KEY_TAB;
        case kReturn:    return KEY_RETURN;
        case kEscape:    return KEY_ESCAPE;
        case kSpace:     return KEY_SPACE;
        case kPrior:     return KEY_PAGE_UP;
        case kNext:      return KEY_PAGE_DOWN;
        case kEnd:       return KEY_END;
        case kHome:      return KEY_HOME;
        case kLeft:      return KEY_LEFT;
        case kUp:        return KEY_UP;
        case kRight:     return KEY_RIGHT;
        case kDown:      return KEY_DOWN;
        case kDelete:    return KEY_DELETE;
        case kShift:     return KEY_SHIFT_L;
        case kLShift:    return KEY_SHIFT_L;
        case kRShift:    return KEY_SHIFT_R;
        case kControl:   return KEY_CTRL_L;
        case kLCtrl:     return KEY_CTRL_L;
        case kRCtrl:     return KEY_CTRL_R;
        case kMenu:      return KEY_ALT_L;
        case kLMenu:     return KEY_ALT_L;
        case kRMenu:     return KEY_ALT_R;
        case kDivide:    return KEY_SLASH;
        case kAdd:       return KEY_KP_ADD;
        case kSubtract:  return KEY_KP_SUBTRACT;
        case kOemPlus:   return KEY_EQUAL;
        case kOemMinus:  return KEY_MINUS;
        case kOem2:      return KEY_SLASH;
        default: break;
    }
    return 0;
}
