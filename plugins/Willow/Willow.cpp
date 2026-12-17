// Willow: one flute, one breath. Overlapping notes slur without a new attack; vibrato, air and
// brightness follow the player (wheel, expression, breath). Two bodies: a concert flute (VSCO 2 CE)
// and a baroque tenor recorder (VCSL), both CC0, see Willow/NOTICE.txt.
#include "DistrhoPlugin.hpp"
#include "paw.hpp"
extern "C" const int16_t _binary_willow_bin_start[];
namespace {
using namespace paw;
#include "willow.h"
enum { LEVEL, TONE, AIR, VIBRATO, RATE, DELAY, ATTACK, RELEASE, GLIDE, FORTE, BODY, PARAMS };
}  // namespace
START_NAMESPACE_DISTRHO
class Willow final : public Plugin {
  float par[PARAMS] = {.7f, .8f, .3f, .25f, .5f, .4f, .15f, .3f, .2f, .8f, 0.f};
  Tap cur, old;
  float rateCur = 1, rateOld = 1, gainCur = 0, gainOld = 0, xf = 1, xfTime = .045f;
  float env = 0, age = 0, glide = 0, velAmp = 1, noteHz = 440;
  float express = 1, expNow = 1, breath = 1, mod = 0, modNow = 0, bend = 0, bendNow = 0;
  float phase = 0, drift = 0, swell = 0;
  int note = -1, lastVel = 80, held[8] = {}, count = 0;
  bool gate = false;
  Pole t1, t2, t3, t4, dr, nz, n2;
  Svf air;
  Rand rnd;

  void start(int n, int vel, bool slur) {
    const int body = std::clamp(int(std::lround(par[BODY])), 0, 2);
    const int layer = vel >= int(par[FORTE] * 127 + .5f) ? 1 : 0;
    const Zone* z = nearest(bank, n, layer, body);
    if (!z) z = nearest(bank, n, 0, body);
    if (!z) z = nearest(bank, n, 0, 0);
    if (!z) return;
    old = cur;
    rateOld = rateCur;
    gainOld = gainCur * std::sin(unit(xf) * PI / 2);
    const bool sounding = old.live() && env > .02f;
    // a slur enters past the tongued attack of the recording
    cur.open(_binary_willow_bin_start, *z, slur && sounding ? std::min(.17 * BANK_RATE, z->len * .2) : 0);
    rateCur = semis(n - z->key - z->cents * .01f);
    gainCur = z->gain;
    xf = sounding ? 0 : 1;
    xfTime = slur ? .03f : .018f;
    // a slur starts from the old pitch (all of the way at glide 1) and arrives within a few hundredths of a second
    if (slur && sounding && note >= 0) glide = std::clamp(float(note - n), -12.f, 12.f) * par[GLIDE];
    else glide = 0;
    if (slur && sounding) age = std::min(age, par[DELAY] * .8f * .45f);
    else { age = 0; if (!sounding) env = 0; swell = 1; }
    velAmp = dbamp(-13 * (1 - vel / 127.f));
    lastVel = vel;
    note = n;
    noteHz = 440 * semis(float(n - 69));
    gate = true;
  }
  void drop(int n) {
    for (int i = 0; i < count; i++)
      if (held[i] == n) { for (int k = i; k < count - 1; k++) held[k] = held[k + 1]; count--; break; }
  }
  void on(int n, int vel) {
    drop(n);
    if (count == 8) drop(held[0]);
    const bool slur = gate && count > 0;
    held[count++] = n;
    start(n, vel, slur);
  }
  void off(int n) {
    drop(n);
    if (n != note) return;
    if (count > 0) start(held[count - 1], lastVel, true);
    else gate = false;
  }
  void handle(const MidiEvent& e) {
    const Midi m = decode(e.data, e.size);
    if (m.kind == 0x90) on(m.a, m.b & 127);
    else if (m.kind == 0x80) off(m.a);
    else if (m.kind == 0xE0) bend = 2 * wheel(m);
    else if (m.kind == 0xB0) {
      const float val = (m.b & 127) / 127.f;
      if (m.a == 1) mod = val;
      else if (m.a == 11) express = val;
      else if (m.a == 2) breath = val;
      else if (m.a == 120 || m.a == 123) { gate = false; count = 0; }
    }
  }

 public:
  Willow() : Plugin(PARAMS, 0, 0) {}
  const char* getLabel() const override { return "Willow"; }
  const char* getMaker() const override { return "PawMusic"; }
  const char* getLicense() const override { return "Local use; VSCO 2 CE flute and VCSL recorder samples CC0; DPF ISC"; }
  uint32_t getVersion() const override { return d_version(1, 0, 0); }
  void initParameter(uint32_t i, Parameter& p) override {
    static const char* names[] = {"Level", "Tone", "Air", "Vibrato", "Rate", "Delay", "Attack", "Release", "Glide", "Forte", "Body"};
    static const char* syms[] = {"level", "tone", "air", "vibrato", "rate", "delay", "attack", "release", "glide", "forte", "body"};
    p.name = names[i];
    p.symbol = syms[i];
    p.hints = kParameterIsAutomatable;
    p.ranges.min = 0;
    p.ranges.max = 1;
    if (i == BODY) { p.ranges.max = 2; p.hints |= kParameterIsInteger; }
    p.ranges.def = par[i];
  }
  float getParameterValue(uint32_t i) const override { return par[i]; }
  void setParameterValue(uint32_t i, float a) override {
    if (i == BODY) par[i] = std::clamp(std::round(a), 0.f, 2.f);
    else if (i < PARAMS) par[i] = std::clamp(a, 0.f, 1.f);
  }
  void activate() override {
    cur = old = Tap{};
    env = age = glide = 0;
    express = expNow = breath = 1;
    mod = modNow = bend = bendNow = phase = drift = swell = 0;
    note = -1;
    count = 0;
    gate = false;
    xf = 1;
    t1 = t2 = t3 = t4 = dr = nz = n2 = Pole{};
    air = Svf{};
    rnd = Rand{};
  }
  void run(const float**, float** out, uint32_t frames, const MidiEvent* ev, uint32_t num) override {
    const float sr = float(getSampleRate()), dt = 1 / sr;
    const double base = BANK_RATE / sr;
    const float up = 1 - std::exp(-dt / (.004f + .16f * par[ATTACK] * par[ATTACK]));
    const float down = std::exp(-dt / (.012f + .35f * par[RELEASE] * par[RELEASE]));
    const float hz = 4.2f + 3.2f * par[RATE];
    const float wait = par[DELAY] * .8f;
    const float reach = std::exp2((par[TONE] - .8f) * 4);
    air.set(1200, .7f, sr);
    const float kd = pole(.7f, sr), kn = pole(4500, sr);
    uint32_t j = 0;
    for (uint32_t i = 0; i < frames; i++) {
      while (j < num && ev[j].frame <= i) handle(ev[j++]);
      const float want = express * breath;
      expNow += (want - expNow) * std::min(.9f, dt * 45);
      modNow += (mod - modNow) * std::min(.9f, dt * 25);
      bendNow += (bend - bendNow) * std::min(.9f, dt * 400);
      if (gate) env += (1 - env) * up; else env *= down;
      if (!gate && env < 1e-5f) { cur = old = Tap{}; env = 0; note = -1; out[0][i] = out[1][i] = 0; continue; }
      age += dt;
      glide *= 1 - std::min(.9f, dt * 60);
      swell *= 1 - std::min(.9f, dt * 16);
      // vibrato grows in after the note has settled; its rate wanders a little like a player's
      drift = dr.run(rnd.next(), kd);
      phase += 2 * PI * hz * (1 + 10 * drift) * dt;
      if (phase > 2 * PI) phase -= 2 * PI;
      const float depth = (par[VIBRATO] * 40 + modNow * 60) * ease((age - wait) / .32f);
      const float s = std::sin(phase);
      const float dyn = expNow * velAmp;
      const double step = base * semis(bendNow + glide + depth * s * .01f);
      xf = std::min(1.f, xf + dt / xfTime);
      float y = gainCur * std::sin(xf * PI / 2) * cur.read(step * rateCur);
      if (xf < 1 && old.live()) y += gainOld * std::cos(xf * PI / 2) * old.read(step * rateOld);
      // louder is brighter: the filter follows the played pitch and opens with the breath, so soft
      // notes lose their upper partials the way a flute does; from mezzo-forte up it is out of the way.
      // The vibrato moves loudness and colour with the pitch.
      const float lift = depth * (1 / 13.5f);
      const float k = pole(noteHz * reach * (2 + 90 * std::pow(unit(dyn), 1.5f)) * (1 + .1f * lift * s), sr);
      y = t4.run(t3.run(t2.run(t1.run(y, k), k), k), k) * dbamp(1.8f * lift * std::sin(phase + .5f));
      // breath: even noise from 1.2 to 4.5 kHz; it falls more slowly than the tone when the player backs off
      const float hiss = air.high(n2.run(nz.run(rnd.next(), kn), kn)) * par[AIR] * .12f * (.35f + .65f * std::sqrt(unit(dyn))) * (1 + 1.2f * swell);
      const float g = (y + hiss) * env * dyn * par[LEVEL] * 2.4f;
      out[0][i] = out[1][i] = g;
    }
  }
};
Plugin* createPlugin() { return new Willow(); }
END_NAMESPACE_DISTRHO
