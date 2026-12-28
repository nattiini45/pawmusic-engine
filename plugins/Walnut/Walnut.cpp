// Walnut: fingered bass guitar with a hand on the sustain. Sustain holds a note level instead of
// letting it fall, Tone rolls the string back to a round fundamental, Soft rounds the pluck.
// Samples: FreePats Finger Bass YR and Picked Bass YR (CC0), see Walnut/NOTICE.txt.
#include "DistrhoPlugin.hpp"
#include "paw.hpp"
extern "C" const int16_t _binary_walnut_bin_start[];
namespace {
using namespace paw;
#include "walnut.h"
enum { LEVEL, TONE, SUSTAIN, RELEASE, SOFT, PICK, MONO, PARAMS };
constexpr float FALL = 4.5f;  // dB per second a note falls with Sustain at 0, about what the strings do
struct Voice {
  Tap tap;
  Pole f[4];
  float rate = 1, gain = 0, env = 0, comp = 0, hz = 60;
  int note = -1;
  bool live = false, gate = false, lifted = false;
};
}  // namespace
START_NAMESPACE_DISTRHO
class Walnut final : public Plugin {
  float par[PARAMS] = {.7f, .6f, 0.f, .3f, .1f, 1.f, 1.f};
  Voice v[8];
  float express = 1, expNow = 1, bend = 0, bendNow = 0;
  unsigned rolls[128] = {};
  bool pedal = false;

  void on(int n, int vel) {
    const int layer = par[PICK] < .999f && vel >= int(par[PICK] * 127 + .5f) ? 1 : 0;
    const int alt = int(rolls[n & 127]++ % 3);
    const Zone* z = nearest(bank, n, layer, 0, alt);
    if (!z) z = nearest(bank, n, 0, 0, alt);
    if (!z) return;
    for (Voice& q : v)
      if (q.live && q.gate && (par[MONO] >= .5f || q.note == n)) q.gate = false;
    Voice* nv = nullptr;
    for (Voice& q : v)
      if (!q.live) { nv = &q; break; }
    if (!nv) {
      nv = &v[0];
      for (Voice& q : v)
        if ((!q.gate && nv->gate) || (q.gate == nv->gate && q.env * q.gain < nv->env * nv->gain)) nv = &q;
    }
    *nv = Voice{};
    nv->tap.open(_binary_walnut_bin_start, *z);
    nv->rate = semis(n - z->key - z->cents * .01f);
    nv->gain = z->gain * dbamp(-15 * (1 - vel / 127.f));
    nv->hz = 440 * semis(float(n - 69));
    nv->note = n;
    nv->live = nv->gate = true;
  }
  void handle(const MidiEvent& e) {
    const Midi m = decode(e.data, e.size);
    if (m.kind == 0x90) on(m.a, m.b & 127);
    else if (m.kind == 0x80) {
      for (Voice& q : v)
        if (q.live && q.gate && q.note == m.a) {
          if (pedal) q.lifted = true;
          else q.gate = false;
        }
    } else if (m.kind == 0xE0) bend = 2 * wheel(m);
    else if (m.kind == 0xB0) {
      if (m.a == 11) express = (m.b & 127) / 127.f;
      else if (m.a == 64) {
        pedal = m.b >= 64;
        if (!pedal)
          for (Voice& q : v)
            if (q.lifted) q.gate = false;
      } else if (m.a == 120 || m.a == 123)
        for (Voice& q : v) q.gate = false;
    }
  }

 public:
  Walnut() : Plugin(PARAMS, 0, 0) {}
  const char* getLabel() const override { return "Walnut"; }
  const char* getMaker() const override { return "PawMusic"; }
  const char* getLicense() const override { return "Local use; FreePats Bass YR samples CC0; DPF ISC"; }
  uint32_t getVersion() const override { return d_version(1, 0, 0); }
  void initParameter(uint32_t i, Parameter& p) override {
    static const char* names[] = {"Level", "Tone", "Sustain", "Release", "Soft", "Pick", "Mono"};
    static const char* syms[] = {"level", "tone", "sustain", "release", "soft", "pick", "mono"};
    p.name = names[i];
    p.symbol = syms[i];
    p.hints = kParameterIsAutomatable;
    p.ranges.min = 0;
    p.ranges.max = 1;
    p.ranges.def = par[i];
  }
  float getParameterValue(uint32_t i) const override { return par[i]; }
  void setParameterValue(uint32_t i, float a) override { if (i < PARAMS) par[i] = std::clamp(a, 0.f, 1.f); }
  void activate() override {
    for (Voice& q : v) q = Voice{};
    for (auto& r : rolls) r = 0;
    pedal = false;
    express = expNow = 1;
    bend = bendNow = 0;
  }
  void run(const float**, float** out, uint32_t frames, const MidiEvent* ev, uint32_t num) override {
    const float sr = float(getSampleRate()), dt = 1 / sr;
    const double base = BANK_RATE / sr;
    const float up = 1 - std::exp(-dt / (.0008f + .05f * par[SOFT] * par[SOFT]));
    const float down = std::exp(-dt / (.012f + .7f * par[RELEASE] * par[RELEASE]));
    const float span = std::exp2(par[TONE] * 7 - .5f);
    uint32_t j = 0;
    for (uint32_t i = 0; i < frames; i++) {
      while (j < num && ev[j].frame <= i) handle(ev[j++]);
      expNow += (express - expNow) * std::min(.9f, dt * 30);
      bendNow += (bend - bendNow) * std::min(.9f, dt * 400);
      const double speed = base * semis(bendNow);
      const float colour = .45f + .55f * expNow;
      float y = 0;
      for (Voice& q : v) {
        if (!q.live) continue;
        if (q.gate) q.env += (1 - q.env) * up; else q.env *= down;
        // the bank holds every string at the level it has just after the pluck; the fall is made here,
        // so Sustain 0 is a string left to ring and Sustain 1 a note that stays
        q.comp = std::max(-150.f, q.comp - (1 - par[SUSTAIN]) * FALL * q.rate * dt);
        float s = q.tap.read(speed * q.rate);
        if (!q.tap.live() || (!q.gate && q.env < 1e-5f) || q.comp < -140) { q.live = false; continue; }
        const float k = pole(std::min(18000.f, q.hz * span * colour), sr);
        for (Pole& f : q.f) s = f.run(s, k);
        y += s * q.gain * q.env * dbamp(std::min(q.comp, 18.f));
      }
      const float g = 2.4f * par[LEVEL] * std::pow(expNow, 1.6f) * y;
      out[0][i] = out[1][i] = g;
    }
  }
};
Plugin* createPlugin() { return new Walnut(); }
END_NAMESPACE_DISTRHO
