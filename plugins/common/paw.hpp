// Shared building blocks for the PawMusic sample instruments (Cedar, Lark, Maple, Walnut, Willow).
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

// Kaiser-windowed sinc, Z zero crossings a side, tabulated at P points per crossing for linear lookup. Its zeros fall
// on whole frames, so a read on a frame returns that frame. Two layouts of the same kernel: row j of h/dh holds it at
// m + j/P frames (m = 0..Z) and the step to row j + 1, so the weights of a read on the bank's own grid lie side by side;
// g holds it at q/P frames in order, zero padded, for a widened read whose taps fall between the rows.
struct Sinc {
  static constexpr int Z = 24, P = 512, ROW = Z + 1;
  static constexpr float WIDEST = 4;                       // stretch limit: two octaves over the bank
  static constexpr int MOST = (int(Z * WIDEST) + 8) & ~7;  // frames a side at the widest, whole lanes of 8
  float h[(P + 1) * ROW], dh[(P + 1) * ROW], g[(Z + 2) * P];
  Sinc() {
    const double pi = 3.14159265358979323846, beta = 9;
    auto i0 = [](double v) { double s = 1, t = 1; for (int k = 1; k < 64; k++) { t *= v * v / (4.0 * k * k); s += t; } return s; };
    auto at = [&](int q) {
      const double u = double(q) / P;
      if (q == 0) return 1.0;
      if (q % P == 0 || q >= Z * P) return 0.0;
      return std::sin(pi * u) / (pi * u) * i0(beta * std::sqrt(1 - u * u / (Z * Z))) / i0(beta);
    };
    for (int j = 0; j <= P; j++)
      for (int m = 0; m < ROW; m++) {
        h[j * ROW + m] = float(at(m * P + j));
        dh[j * ROW + m] = j < P ? float(at(m * P + j + 1) - at(m * P + j)) : 0.f;
      }
    for (int q = 0; q < (Z + 2) * P; q++) g[q] = float(at(q));
  }
};
inline const Sinc sinc;  // filled once when the plug-in loads, never on the audio thread

// Band-limited sample reader. Reading faster than the bank (a host under 48 kHz, a note above its sample, a bend or a
// glide) widens the kernel by the step, so what would pass the output's Nyquist is filtered out instead of folding back
// into the audible band; at a step of 1 or less it reconstructs the bank as recorded. Centred on the read position: no
// delay. The taps follow the note as played: past the end a looped zone reads its loop again and a one-shot reads
// silence, before the start silence, and once the loop has come round, the frames before it are the loop's own (back
// counts the loop lengths behind, enough for the widest kernel), however short the loop. No allocation, no lock.
struct Tap {
  const int16_t* d = nullptr;
  int len = 0, loop = 0, back = 0;
  double x = 0;
  void open(const int16_t* base, const Zone& z, double at = 0) { d = base + z.start; len = z.len; loop = z.loop; back = 0; x = at; }
  bool live() const { return d != nullptr; }
  float frame(int k) const {
    const int top = len - loop;
    if (k >= len) {
      if (loop <= 8) return 0;
      k = top + (k - len) % loop;
    } else if (back && k < top) {
      k += back;
      if (k >= top) k = top + (k - top) % loop;
    }
    return k < 0 ? 0.f : d[k];
  }
  float read(double step) {
    if (!d) return 0;
    if (loop > 8) {
      while (x >= len) {
        x -= loop;
        if (back < Sinc::MOST) back += loop;
      }
    }
    else if (x >= len - 2) { d = nullptr; return 0; }
    const int i = int(x);
    const float t = float(x - i);
    x += step;
    // w[n - 1 - m] weighs frame i - m and w[n + m] frame i + 1 + m; n frames a side, whole lanes of 8
    alignas(16) float w[2 * Sinc::MOST];
    int n = Sinc::Z;
    float gain = 1;
    if (step <= 1) {
      const float a = t * Sinc::P, b = (1 - t) * Sinc::P;
      const int ja = int(a), jb = int(b);
      const float fa = a - float(ja), fb = b - float(jb);
      const float *ha = sinc.h + ja * Sinc::ROW, *da = sinc.dh + ja * Sinc::ROW, *hb = sinc.h + jb * Sinc::ROW, *db = sinc.dh + jb * Sinc::ROW;
      for (int m = 0; m < n; m++) w[n - 1 - m] = ha[m] + fa * da[m];
      for (int m = 0; m < n; m++) w[n + m] = hb[m] + fb * db[m];
    } else {
      const float s = float(std::min(step, double(Sinc::WIDEST))), k = Sinc::P / s;
      const int reach = int(Sinc::Z * s) + 1;
      n = (reach + 7) & ~7;
      for (int m = 0; m < reach; m++) {  // both under (Z + 1) * P: m + t < Z * s + 1 and k = P / s
        const float a = (float(m) + t) * k, b = (float(m + 1) - t) * k;
        const int qa = int(a), qb = int(b);
        w[n - 1 - m] = sinc.g[qa] + (a - float(qa)) * (sinc.g[qa + 1] - sinc.g[qa]);
        w[n + m] = sinc.g[qb] + (b - float(qb)) * (sinc.g[qb + 1] - sinc.g[qb]);
      }
      for (int m = reach; m < n; m++) w[n - 1 - m] = w[n + m] = 0;
      gain = 1 / s;
    }
    float lane[8] = {};
    const int first = i - n + 1;
    if (first >= (back ? len - loop : 0) && i + n < len) {
      const int16_t* p = d + first;
      for (int a = 0; a < 2 * n; a += 8)
        for (int l = 0; l < 8; l++) lane[l] += w[a + l] * float(p[a + l]);
    } else {
      for (int a = 0; a < 2 * n; a += 8)
        for (int l = 0; l < 8; l++) lane[l] += w[a + l] * frame(first + a + l);
    }
    return (((lane[0] + lane[4]) + (lane[1] + lane[5])) + ((lane[2] + lane[6]) + (lane[3] + lane[7]))) * gain * (1.f / 32768.f);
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
