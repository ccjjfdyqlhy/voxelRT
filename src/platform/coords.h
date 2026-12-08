#pragma once
// ---------------------------------------------------------------- coords
// The absolute coordinate readout of the HUD.
//
// The world position is an int64 block coordinate plus a local offset. The
// integer part stays exact at any distance (it is an int64, not a double),
// so the readout needs no bignum library - which is also what made the
// Windows port possible (GMP had no Windows build, and the LGPL obligation
// went away with it).

#include <cmath>
#include <cstdint>
#include <cstdio>

// Writes the coordinate as "<block>.<two decimals>" and returns the number
// of characters written (without the terminator).
inline int formatAbsCoord(char* out, size_t n, int64_t block, double frac) {
    // the fraction into [0,1), carrying into the integer part
    if (frac >= 1.0 || frac < 0.0) {
        const double carry = std::floor(frac);
        block += (int64_t)carry;
        frac -= carry;
    }
    bool negative = false;
    int64_t ipart = block;
    double fpart = frac;
    if (ipart < 0) {                       // the magnitude of a negative value
        negative = true;
        if (fpart > 0.0) { ipart = -ipart - 1; fpart = 1.0 - fpart; }
        else             { ipart = -ipart;     fpart = -fpart; }
    }
    long centi = (long)(fpart * 100.0 + 0.5);
    if (centi >= 100) { centi -= 100; ipart += 1; }
    const int written = snprintf(out, n, "%s%lld.%02ld",
                                 negative ? "-" : "", (long long)ipart, centi);
    return written < 0 ? 0 : written;
}
