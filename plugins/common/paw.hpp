// Shared building blocks for the PawMusic sample instruments (Cedar, Willow, Maple).
// A bank is one block of mono int16 PCM at 48 kHz plus a zone table; bank.py of each instrument writes both.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace paw {
constexpr float PI = 3.14159265358979f;
constexpr double BANK_RATE = 48000.0;

// key: MIDI pitch the recording sounds at. layer and group are instrument specific
// (touch or dynamic, string or section). loop: frames from the end that repeat, 0 = one shot.
struct Zone { int start, len, key, layer, group, loop; float cents, gain; };

inline float unit(float x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }
inline float ease(float x) { x = unit(x); return x * x * (3 - 2 * x); }
inline float dbamp(float d) { return std::pow(10.f, d * .05f); }
inline float semis(float s) { return std::exp2(s / 12.f); }

// Cubic Hermite reader. The bank keeps three guard frames around every zone.
struct Tap {
  const int16_t* d = nullptr;
  int len = 0, loop = 0;
  double x = 0;
  void open(const int16_t* base, const Zone& z, double at = 0) { d = base + z.start; len = z.len; loop = z.loop; x = at; }
  bool live() const { return d != nullptr; }
  float read(double step) {
    if (!d) return 0;
    if (loop > 8) { while (x >= len) x -= loop; }
    else if (x >= len - 2) { d = nullptr; return 0; }
    int i = int(x);
    float t = float(x - i);
    float a = d[i - 1], b = d[i], c = d[i + 1], e = d[i + 2];
    x += step;
    return (b + .5f * t * (c - a + t * (2 * a - 5 * b + 4 * c - e + t * (3 * (b - c) + e - a)))) * (1.f / 32768.f);
  }
};

struct Pole {  // one-pole low-pass, k = 1 - exp(-2 pi fc / sr)
  float z = 0;
  float run(float x, float k) { z += k * (x - z); return z; }
};
inline float pole(float fc, float sr) { return 1 - std::exp(-2 * PI * std::min(fc, .45f * sr) / sr); }

struct Svf {  // zero-delay state variable filter
  float a = 0, b = 0, g = 0, k = 1;
  void set(float fc, float q, float sr) { g = std::tan(PI * std::min(fc, .45f * sr) / sr); k = 1 / q; }
  float low(float x) { float v1 = (a + g * (x - b)) / (1 + g * (g + k)), v2 = b + g * v1; a = 2 * v1 - a; b = 2 * v2 - b; return v2; }
  float band(float x) { float v1 = (a + g * (x - b)) / (1 + g * (g + k)), v2 = b + g * v1; a = 2 * v1 - a; b = 2 * v2 - b; return v1; }
  float high(float x) { float v1 = (a + g * (x - b)) / (1 + g * (g + k)), v2 = b + g * v1; a = 2 * v1 - a; b = 2 * v2 - b; return x - k * v1 - v2; }
};

struct Rand {  // small deterministic generator: renders repeat exactly
  uint32_t s = 0x2545F491u;
  float next() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return float(s & 0xFFFFFF) * (2.f / 16777216.f) - 1; }
};

// Nearest zone of one layer and group to a pitch; alt skips to the next nearest (cheap round robin).
template <int N>
inline const Zone* nearest(const Zone (&bank)[N], int key, int layer, int group, int alt = 0) {
  const Zone* best[3] = {nullptr, nullptr, nullptr};
  int err[3] = {999, 999, 999};
  for (const Zone& z : bank) {
    if (z.layer != layer || z.group != group) continue;
    int e = std::abs(z.key - key);
    for (int i = 0; i < 3; i++)
      if (e < err[i]) {
        for (int j = 2; j > i; j--) { err[j] = err[j - 1]; best[j] = best[j - 1]; }
        err[i] = e; best[i] = &z;
        break;
      }
  }
  if (alt > 0 && best[alt] && err[alt] <= err[0] + 2) return best[alt];
  return best[0];
}

struct Midi { int kind, chan, a, b; };
inline Midi decode(const uint8_t* d, uint32_t size) {
  Midi m{0, 0, 0, 0};
  if (size < 2) return m;
  m.kind = d[0] & 0xF0; m.chan = d[0] & 15; m.a = d[1] & 127; m.b = size > 2 ? d[2] : 0;
  if (m.kind == 0x90 && m.b == 0) m.kind = 0x80;
  return m;
}
// DPF can hand the top of the wheel over as high byte 128: join first, then clamp.
inline float wheel(const Midi& m) { return (std::min(16383, m.a + 128 * m.b) - 8192) / 8192.f; }
}  // namespace paw
