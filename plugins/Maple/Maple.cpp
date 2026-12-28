// Maple: bowed strings. Contrabass, cello, viola and violin sections on one keyboard or one section
// per MIDI channel (2 basses, 3 celli, 4 violas, 5 violins). Expression shapes loudness and colour;
// Tone keeps as many partials as the part needs, down to a round flautando.
// Samples: VSCO 2 CE strings (CC0), see Maple/NOTICE.txt.
#include "DistrhoPlugin.hpp"
#include "paw.hpp"
extern "C" const int16_t _binary_maple_bin_start[];
namespace {
using namespace paw;
#include "maple.h"
enum { LEVEL, SECTION, TONE, ATTACK, RELEASE, FORTE, WIDTH, SOFT_FADE, PARAMS };
struct Voice {
  Tap tap;
  Pole f[4];
  float rate = 1, gain = 0, env = 0, hz = 100, gl = 1, gr = 1;
  int note = -1, chan = 0;
  bool lifted = false;
  bool live = false, gate = false;
};
}  // namespace
START_NAMESPACE_DISTRHO
class Maple final : public Plugin {
  float par[PARAMS] = {.7f, 0.f, 1.f, .25f, .35f, .75f, 0.f, 0.f};
  Voice v[14];
  // A voice taken for a new note fades out here instead of stopping at once: over 3 ms, or 20 ms for a
  // soft fade.
  struct Dying { Voice q; float level = 0; } dying[14];
  int dyingAt = 0;
  float express = 1, expNow = 1, bend = 0, bendNow = 0;
  bool pedal[16] = {};

  void on(int chan, int n, int vel) {
    int group = int(std::lround(par[SECTION])) - 1;
    if (chan >= 1 && chan <= 4) group = chan - 1;
    if (group < 0) group = n < 40 ? 0 : (n < 55 ? 1 : (n < 67 ? 2 : 3));
    const int layer = vel >= int(par[FORTE] * 127 + .5f) ? 1 : 0;
    const Zone* z = nearest(bank, n, layer, group);
    if (!z) z = nearest(bank, n, 0, group);
    if (!z) return;
    for (Voice& q : v)
      if (q.live && q.gate && q.note == n && q.chan == chan) q.gate = false;
    Voice* nv = nullptr;
    for (Voice& q : v)
      if (!q.live) { nv = &q; break; }
    if (!nv) {
      nv = &v[0];
      for (Voice& q : v)
        if ((!q.gate && nv->gate) || (q.gate == nv->gate && q.env < nv->env)) nv = &q;
    }
    if (nv->live) { dying[dyingAt] = {*nv, 1.f}; dyingAt = (dyingAt + 1) % 14; }
    *nv = Voice{};
    nv->tap.open(_binary_maple_bin_start, *z);
    nv->rate = semis(n - z->key - z->cents * .01f);
    nv->gain = z->gain * dbamp(-16 * (1 - vel / 127.f));
    nv->hz = 440 * semis(float(n - 69));
    nv->note = n;
    nv->chan = chan;
    nv->live = nv->gate = true;
    static const float seat[4] = {.5f, .25f, -.15f, -.5f};
    const float pos = seat[group] * par[WIDTH];
    nv->gl = std::cos((pos + 1) * PI / 4) * 1.41421356f;
    nv->gr = std::sin((pos + 1) * PI / 4) * 1.41421356f;
  }
  void handle(const MidiEvent& e) {
    const Midi m = decode(e.data, e.size);
    if (m.kind == 0x90) on(m.chan, m.a, m.b & 127);
    else if (m.kind == 0x80) {
      for (Voice& q : v)
        if (q.live && q.gate && q.note == m.a && q.chan == m.chan) {
          if (pedal[m.chan]) q.lifted = true;
          else q.gate = false;
        }
    } else if (m.kind == 0xE0) bend = 2 * wheel(m);
    else if (m.kind == 0xB0) {
      if (m.a == 11) express = (m.b & 127) / 127.f;
      else if (m.a == 64) {
        pedal[m.chan] = m.b >= 64;
        if (!pedal[m.chan])
          for (Voice& q : v)
            if (q.lifted && q.chan == m.chan) q.gate = false;
      } else if (m.a == 120 || m.a == 123)
        for (Voice& q : v) q.gate = false;
    }
  }

 public:
  Maple() : Plugin(PARAMS, 0, 0) {}
  const char* getLabel() const override { return "Maple"; }
  const char* getMaker() const override { return "PawMusic"; }
  const char* getLicense() const override { return "Local use; VSCO 2 CE string samples CC0; DPF ISC"; }
  uint32_t getVersion() const override { return d_version(1, 0, 0); }
  void initParameter(uint32_t i, Parameter& p) override {
    static const char* names[] = {"Level", "Section", "Tone", "Attack", "Release", "Forte", "Width", "Fade"};
    static const char* syms[] = {"level", "section", "tone", "attack", "release", "forte", "width", "fade"};
    p.name = names[i];
    p.symbol = syms[i];
    p.hints = kParameterIsAutomatable;
    p.ranges.min = 0;
    p.ranges.max = 1;
    if (i == SECTION) { p.ranges.max = 4; p.hints |= kParameterIsInteger; }
    if (i == SOFT_FADE) p.hints |= kParameterIsInteger;
    p.ranges.def = par[i];
  }
  float getParameterValue(uint32_t i) const override { return par[i]; }
  void setParameterValue(uint32_t i, float a) override {
    if (i == SECTION) par[i] = std::clamp(std::round(a), 0.f, 4.f);
    else if (i == SOFT_FADE) par[i] = a >= .5f ? 1.f : 0.f;
    else if (i < PARAMS) par[i] = std::clamp(a, 0.f, 1.f);
  }
  void activate() override {
    for (Voice& q : v) q = Voice{};
    for (Dying& d : dying) d = Dying{};
    for (bool& p : pedal) p = false;
    express = expNow = 1;
    bend = bendNow = 0;
  }
  void run(const float**, float** out, uint32_t frames, const MidiEvent* ev, uint32_t num) override {
    const float sr = float(getSampleRate()), dt = 1 / sr;
    const double base = BANK_RATE / sr;
    const float up = 1 - std::exp(-dt / (.006f + .5f * par[ATTACK] * par[ATTACK]));
    const float down = std::exp(-dt / (.02f + .9f * par[RELEASE] * par[RELEASE]));
    const float span = std::exp2(par[TONE] * 7 - .5f);  // cutoff as a multiple of the played note
    uint32_t j = 0;
    for (uint32_t i = 0; i < frames; i++) {
      while (j < num && ev[j].frame <= i) handle(ev[j++]);
      expNow += (express - expNow) * std::min(.9f, dt * 30);
      bendNow += (bend - bendNow) * std::min(.9f, dt * 400);
      const double speed = base * semis(bendNow);
      const float colour = .45f + .55f * expNow;
      float l = 0, r = 0;
      for (Voice& q : v) {
        if (!q.live) continue;
        if (q.gate) q.env += (1 - q.env) * up; else q.env *= down;
        float y = q.tap.read(speed * q.rate);
        if (!q.tap.live() || (!q.gate && q.env < 1e-5f)) { q.live = false; continue; }
        const float k = pole(std::min(18000.f, q.hz * span * colour), sr);
        for (Pole& f : q.f) y = f.run(y, k);
        y *= q.gain * q.env;
        l += y * q.gl;
        r += y * q.gr;
      }
      const float fadeTime = par[SOFT_FADE] > 0 ? .02f : .003f;
      for (Dying& d : dying) {
        if (d.level <= 0) continue;
        Voice& q = d.q;
        float y = q.tap.read(speed * q.rate);
        const float k = pole(std::min(18000.f, q.hz * span * colour), sr);
        for (Pole& f : q.f) y = f.run(y, k);
        y *= q.gain * q.env * ease(d.level);
        l += y * q.gl;
        r += y * q.gr;
        d.level -= dt / fadeTime;
        if (!q.tap.live()) d.level = 0;
      }
      const float g = 2.2f * par[LEVEL] * std::pow(expNow, 1.6f);
      out[0][i] = l * g;
      out[1][i] = r * g;
    }
  }
};
Plugin* createPlugin() { return new Maple(); }
END_NAMESPACE_DISTRHO
