// Cedar: six-string nylon guitar. One voice per string, so a new note on a string stops the old one
// while the neighbours keep ringing. Ring is what the rest of the instrument keeps of a stroke: the
// first partials are held up as the string itself dies away, softly and for seconds, until the key of
// that note is let go. Samples: Meta Nylon Guitar (CC0), see Cedar/NOTICE.txt.
#include "DistrhoPlugin.hpp"
#include "paw.hpp"
extern "C" const int16_t _binary_cedar_bin_start[];
namespace {
using namespace paw;
#include "cedar.h"
const int OPEN[6] = {40, 45, 50, 55, 59, 64};
// HUSH: the string has been stopped, but the key is still down and the instrument keeps what it took up
enum { IDLE, RING, LIFT, CHOKE, HUSH };
enum { LEVEL, TONE, DAMP, RELEASE, TOUCH, WIDTH, BODY, TUNE, THUMB, KNOCK, BASS, PLUCK, NAIL, RESON, LINGER, PARAMS };
constexpr int VOICES = 32;
constexpr float GRAB = .12f;   // seconds after a stroke at which the instrument takes the measure of its partials
constexpr float HOLD = 316;    // it can hold a fading partial up by 50 dB, not more
// What is kept of the first, second and third partial, against the level each has in the string 0.12 s
// after the stroke: a wound string sings on in its octave, a plain one in its fundamental only.
const float SHARE[2][3] = {{.28f, 1.f, .2f}, {.14f, 0.f, 0.f}};
struct Keep {  // one partial of a stroke: a narrow band of the string's own sound, lifted as the string fades
  Svf bp, bp2;  // two deep: a fading partial has neighbours 30 dB above it
  float pow = 0, gain = 0, want = 0;
};
struct Voice {
  Tap a;
  Pole p1, p2, t1, t2;
  float gain = 0, rate = 1, fade = 1, age = 0, gl = 1, gr = 1, hz = 100, bright = 1, gate = 1;
  int string = -1, note = -1, state = IDLE, w = 0, keeps = 0, from = -1;
  unsigned serial = 0, fromSerial = 0;
  bool down = false, key = false, taken = false;
  float line[1024] = {};  // the last half period and more, for Pluck
  Keep keep[3];
};
}  // namespace
START_NAMESPACE_DISTRHO
class Cedar final : public Plugin {
  Voice v[VOICES];
  float par[PARAMS] = {.7f, 1.f, 0.f, .35f, .5f, .25f, .5f, 0.f, 0.f, 0.f, .5f, 0.f, 0.f, 0.f, .35f};
  float bend = 0, target = 0, express = 1, expNow = 1;
  bool pedal = false;
  unsigned rolls[6][128] = {}, serial = 0;
  Pole bodyL, bodyR;
  Svf airMode, topMode;  // the two lowest resonances of the body: the air in it and the top plate
  float knock = 0, nail = 0, nailNow = 0, nailCtl = 1, wash = 0, nailL = 1, nailR = 1;
  Svf tick, tickR;
  Pole tickTop, tickTop2, tickTopR, tickTopR2, hand1, hand2, washHi;
  Svf washLo, washLo2;
  Rand rnd, rndR;

  float ringGain() const { return par[RESON] > .001f ? dbamp(-24 * (1 - par[RESON])) : 0; }
  static float kept(const Voice& z) {  // how much the instrument still holds of a voice
    float e = 0;
    for (int q = 0; q < z.keeps; q++) e += z.keep[q].want * z.keep[q].want;
    return e * z.gate * z.gate;
  }
  void strike(int chan, int note, int vel) {
    const int T = int(std::lround(par[TUNE]));
    // channel 1 plays in first position: the highest string at or below the pitch. Channels 2-7 name
    // the string, low E to high E, for anything a player would finger differently.
    int s = 0;
    if (chan >= 1 && chan <= 6) s = chan - 1;
    else
      for (int i = 5; i >= 0; i--)
        if (note >= OPEN[i] + T) { s = i; break; }
    // the stroke stops whatever the string was sounding. What the instrument keeps of a note stays as
    // long as its key is down; a new stroke on the same key takes it over (the latest one that holds any)
    int from = -1;
    for (int i = 0; i < VOICES; i++) {
      Voice& z = v[i];
      if (z.state == IDLE || z.string != s) continue;
      if (z.state == RING || z.state == LIFT) z.state = CHOKE;
      if (z.note == note && z.keeps > 0 && z.key) {
        if (from >= 0) {
          Voice& older = v[from].serial < z.serial ? v[from] : z;
          older.key = false;
          if (&older == &z) continue;
        }
        from = i;
      }
    }
    Voice* n = nullptr;
    for (Voice& z : v)
      if (z.state == IDLE) { n = &z; break; }
    if (!n) {  // none free: the quietest of the stopped strings goes, else the string that has faded most
      for (Voice& z : v)
        if (z.state == HUSH && &z != (from >= 0 ? &v[from] : nullptr) && (!n || kept(z) < kept(*n))) n = &z;
      if (!n) {
        n = &v[0];
        for (Voice& z : v)
          if (z.fade < n->fade) n = &z;
      }
      if (from >= 0 && n == &v[from]) from = -1;
    }
    const float vel01 = vel / 127.f;
    // touch: flesh of the finger, then a light pick, then a firm one. One recording per note: two
    // takes of the same string cancel each other's partials when mixed. So the touch moves in steps,
    // and inside a step a softer note is a darker one.
    const float p = 2 * unit(vel01 + (par[TOUCH] - .5f) * .8f);
    const int layer = p < .75f ? 0 : (p < 1.5f ? 1 : 2);
    const int alt = int(rolls[s][note & 127]++ % 3);
    const Zone* z = nearest(bank, note - T, layer, s, alt);
    if (!z) return;
    *n = Voice{};
    n->a.open(_binary_cedar_bin_start, *z);
    // Bass: how much weight the thumb gives the three wound strings, 12 dB either way
    n->gain = z->gain * dbamp(-28 * (1 - vel01) + (s < 3 ? (par[BASS] - .5f) * 24 : 0));
    n->rate = semis(note - z->key - z->cents * .01f);
    n->bright = .45f + .55f * vel01;
    n->string = s;
    n->note = note;
    n->hz = 440 * semis(float(note - 69));
    n->state = RING;
    n->down = true;
    n->serial = ++serial;
    const float pos = (s - 2.5f) / 2.5f * par[WIDTH] * .5f;
    n->gl = std::cos((pos + 1) * PI / 4) * 1.41421356f;
    n->gr = std::sin((pos + 1) * PI / 4) * 1.41421356f;
    const float land = par[KNOCK] * .18f * dbamp(-28 * (1 - vel01));  // the stroke also lands on the body, as hard as it is played
    knock += land;
    wash += land;
    nail += par[NAIL] * nailCtl * dbamp(-28 * (1 - vel01));  // and the nail brushes the string; controller 74 says how much, stroke by stroke
    nailL = n->gl;  // its hiss is heard where the string is
    nailR = n->gr;
    if (ringGain() > 0) {
      const float sr = float(getSampleRate());
      for (int k = 0; k < 3; k++) {
        if ((k + 1) * n->hz > .2f * sr || SHARE[s < 3 ? 0 : 1][k] <= 0) break;
        n->keep[k].bp.set((k + 1) * n->hz, 16, sr);
        n->keep[k].bp2.set((k + 1) * n->hz, 16, sr);
        n->keeps = k + 1;
      }
      n->key = n->keeps > 0;
      if (from >= 0 && n->keeps > 0) {
        n->from = from;
        n->fromSerial = v[from].serial;
      } else if (from >= 0) v[from].key = false;
    } else if (from >= 0) v[from].key = false;
  }
  // GRAB seconds into a stroke: the level each partial has now is the measure of what is kept of it.
  // A stroke on a key that was still down goes on where the earlier one had got to, if that is more.
  void take(Voice& z) {
    z.taken = true;
    const float g = ringGain();
    for (int q = 0; q < z.keeps; q++) z.keep[q].want = SHARE[z.string < 3 ? 0 : 1][q] * g * std::sqrt(2 * z.keep[q].pow);
    if (z.from < 0) return;
    Voice& o = v[z.from];
    if (o.serial != z.fromSerial || o.state == IDLE) return;
    for (int q = 0; q < z.keeps && q < o.keeps; q++) z.keep[q].want = std::max(z.keep[q].want, o.keep[q].want * o.gate);
    o.key = false;
  }
  void lift(int chan, int note) {
    for (Voice& z : v) {
      if (z.state == IDLE || z.note != note || !(chan == 0 || chan > 6 || z.string == chan - 1)) continue;
      // letting the key go ends the note and stills what the instrument kept of it, whichever stroke it came from
      z.down = false;
      if (pedal) continue;
      if (z.state == RING) z.state = LIFT;
      z.key = false;
    }
  }
  void handle(const MidiEvent& e) {
    const Midi m = decode(e.data, e.size);
    // channel 10: a finger or the heel of the hand landing on the instrument; velocity is how hard
    if (m.kind == 0x90) { if (m.chan == 9) { knock += (m.b & 127) / 127.f; wash += (m.b & 127) / 127.f; } else strike(m.chan, m.a, m.b & 127); }
    else if (m.kind == 0x80) { if (m.chan != 9) lift(m.chan, m.a); }
    else if (m.kind == 0xE0) target = 2 * wheel(m);
    else if (m.kind == 0xB0) {
      const int val = m.b & 127;
      if (m.a == 64) {
        pedal = val >= 64;
        if (!pedal)
          for (Voice& z : v)
            if (z.state != IDLE && !z.down) {
              if (z.state == RING) z.state = LIFT;
              z.key = false;
            }
      } else if (m.a == 11) express = val / 127.f;
      else if (m.a == 74) nailCtl = val / 64.f;  // 64 is the nail as set, 0 flesh only, 127 twice the nail
      else if (m.a == 120 || m.a == 123)
        for (Voice& z : v)
          if (z.state != IDLE) {
            if (z.state != HUSH) z.state = CHOKE;
            z.key = false;
          }
    }
  }

 public:
  Cedar() : Plugin(PARAMS, 0, 0) {}
  const char* getLabel() const override { return "Cedar"; }
  const char* getMaker() const override { return "PawMusic"; }
  const char* getLicense() const override { return "Local use; Meta Nylon Guitar samples CC0; DPF ISC"; }
  uint32_t getVersion() const override { return d_version(1, 1, 0); }
  void initParameter(uint32_t i, Parameter& p) override {
    static const char* names[] = {"Level", "Tone", "Damp", "Release", "Touch", "Width", "Body", "Tune", "Thumb", "Knock", "Bass", "Pluck", "Nail", "Ring", "Linger"};
    static const char* syms[] = {"level", "tone", "damp", "release", "touch", "width", "body", "tune", "thumb", "knock", "bass", "pluck", "nail", "ring", "linger"};
    p.name = names[i];
    p.symbol = syms[i];
    p.hints = kParameterIsAutomatable;
    p.ranges.min = 0;
    p.ranges.max = 1;
    if (i == TUNE) { p.ranges.min = -4; p.ranges.max = 2; p.hints |= kParameterIsInteger; }
    p.ranges.def = par[i];
  }
  float getParameterValue(uint32_t i) const override { return par[i]; }
  void setParameterValue(uint32_t i, float a) override {
    if (i == TUNE) par[i] = std::clamp(std::round(a), -4.f, 2.f);
    else if (i < PARAMS) par[i] = std::clamp(a, 0.f, 1.f);
  }
  void activate() override {
    for (Voice& z : v) z = Voice{};
    for (auto& r : rolls)
      for (auto& q : r) q = 0;
    serial = 0;
    bend = target = 0;
    express = expNow = 1;
    pedal = false;
    bodyL = bodyR = Pole{};
    airMode = topMode = tick = tickR = Svf{};
    tickTop = tickTop2 = tickTopR = tickTopR2 = hand1 = hand2 = washHi = Pole{};
    washLo = washLo2 = Svf{};
    rnd = rndR = Rand{};
    rndR.s = 0x9E3779B9u;
    knock = nail = nailNow = wash = 0;
    nailCtl = nailL = nailR = 1;
  }
  void run(const float**, float** out, uint32_t frames, const MidiEvent* ev, uint32_t num) override {
    const float sr = float(getSampleRate()), dt = 1 / sr;
    const float open = 350 * std::exp2(par[TONE] * 5.8f);
    const float damp = std::exp(-par[DAMP] * 40 * dt * .1151293f);
    const float rel = std::exp(-60 / (.04f * std::exp2(par[RELEASE] * 6)) * dt * .1151293f);
    const float kb = pole(140, sr), shelf = (par[BODY] - .5f) * 2.2f;
    airMode.set(102.6f, 28, sr);
    topMode.set(194, 38, sr);
    tick.set(2400, .7f, sr);
    tickR.set(2400, .7f, sr);
    // Width spreads the strings and, with them, the hiss of the nail: the two sides hear it less and less alike
    const float spread = std::min(1.f, 2 * par[WIDTH]), alike = std::sqrt(1 - spread * spread);
    const float washFall = std::exp(-dt / .09f), kwh = pole(110, sr);
    washLo.set(400, .7f, sr);
    washLo2.set(400, .7f, sr);
    const float fall = std::exp(-dt / .0025f), tickFall = std::exp(-dt / .012f), tickRise = 1 - std::exp(-dt / .0015f), kt = pole(5500, sr);
    // the thumb's flesh on the three wound strings: a low-pass that follows the note, from open to round
    const float flesh = std::exp2(.3f + 4.2f * (1 - par[THUMB]));
    // Ring: how much of a stroke the instrument keeps, from 24 dB under the shares above up to the shares
    // themselves. Linger: how slowly that falls, from 12 dB a second down to 0.75. What is kept is the
    // string's own partial, lifted as it fades: it stays in step with the string and never beats against it.
    const bool rings = ringGain() > 0;
    const float ringSlow = std::exp(-12 * std::exp2(-4 * par[LINGER]) * dt * .1151293f);
    const float kp = 1 - std::exp(-dt / .02f), kg = 1 - std::exp(-dt / .03f);
    const double base = BANK_RATE / sr;
    uint32_t j = 0;
    for (uint32_t i = 0; i < frames; i++) {
      while (j < num && ev[j].frame <= i) handle(ev[j++]);
      bend += (target - bend) * std::min(.9f, dt * 700);
      expNow += (express - expNow) * std::min(.9f, dt * 60);
      const double speed = base * semis(bend);
      float l = 0, r = 0;
      for (Voice& z : v) {
        if (z.state == IDLE) continue;
        float y = z.gain * z.a.read(speed * z.rate);
        if (!z.a.live()) { z.state = IDLE; continue; }
        z.age += dt;
        const float k = pole(open * z.bright, sr);
        y = z.p2.run(z.p1.run(y, k), k);
        if (z.string < 3 && par[THUMB] > .001f) {
          const float kt = pole(z.hz * flesh, sr);
          y = z.t2.run(z.t1.run(y, kt), kt);
        }
        // y is the string under the fingers, before the place of the stroke shapes it and before it fades.
        // What the instrument keeps is taken from it here.
        float held = 0;
        if (z.keeps > 0) {
          if (!z.key) z.gate *= rel;
          for (int q = 0; q < z.keeps; q++) {
            Keep& c = z.keep[q];
            const float b = c.bp2.band(c.bp.band(y) * c.bp.k) * c.bp2.k;
            c.pow += (b * b - c.pow) * kp;
            if (!z.taken) continue;
            c.want *= ringSlow;
            c.gain += (std::min(HOLD, c.want / (std::sqrt(2 * c.pow) + 1e-9f)) - c.gain) * kg;
            held += b * c.gain;
          }
          if (!z.taken && z.age >= GRAB) take(z);
          held *= z.gate;
        }
        if (par[PLUCK] > .001f) {
          // Pluck: the recordings are plucked near the bridge. A finger over the twelfth fret leaves the
          // even partials out; taking away the sound of half a period ago does the same, by degrees.
          z.line[z.w] = y;
          float at = z.w - std::min(1000.f, sr / (2 * z.hz * semis(bend)));
          if (at < 0) at += 1024;
          const int i0 = int(at);
          const float past = z.line[i0 & 1023] + (at - i0) * (z.line[(i0 + 1) & 1023] - z.line[i0 & 1023]);
          z.w = (z.w + 1) & 1023;
          y = (y - par[PLUCK] * past) / (1 + par[PLUCK]);
        }
        const bool keeping = rings && z.keeps > 0 && z.gate > 1e-4f;
        if (z.state != HUSH) {
          z.fade *= damp;
          if (z.state == LIFT) z.fade *= rel;
          else if (z.state == CHOKE) z.fade -= dt / .035f * std::max(z.fade, .05f);
          if (z.fade < 1e-4f) {
            if (!keeping) { z.state = IDLE; continue; }
            z.state = HUSH;
            z.fade = 0;
          }
        } else if (!keeping) { z.state = IDLE; continue; }
        y = y * z.fade + held;
        l += y * z.gl;
        r += y * z.gr;
      }
      l += shelf * bodyL.run(l, kb);
      r += shelf * bodyR.run(r, kb);
      // a landing is the flesh of the hand, a soft push of a few milliseconds; the air in the body (103 Hz)
      // and the top plate (194 Hz) ring with it for a few tenths of a second
      const float push = hand2.run(hand1.run(knock, kb), kb);
      // the rest of the body answers too: a soft rush from 110 to 400 Hz, between the two resonances and just above them,
      // gone in a tenth of a second
      const float mid = washLo2.low(washLo.low(rnd.next()));
      const float rush = (mid - washHi.run(mid, kwh)) * wash * 1.1f;
      wash *= washFall;
      const float thud = (airMode.band(push) * .65f + topMode.band(push)) * .44f + rush;
      knock *= fall;
      // the nail: a brush of hiss between 2.4 and 5.5 kHz that comes up in a millisecond or two and is gone in twelve
      nailNow += (nail - nailNow) * tickRise;
      const float tk = nailNow > 1e-6f ? tick.high(tickTop2.run(tickTop.run(rnd.next(), kt), kt)) * nailNow * .6f : 0;
      const float tkR = spread > 0 && nailNow > 1e-6f ? tickR.high(tickTopR2.run(tickTopR.run(rndR.next(), kt), kt)) * nailNow * .6f : 0;
      nail *= tickFall;
      l += thud + tk * nailL;
      r += thud + (alike * tk + spread * tkR) * nailR;
      const float g = 1.6f * par[LEVEL] * expNow;
      out[0][i] = l * g;
      out[1][i] = r * g;
    }
  }
};
Plugin* createPlugin() { return new Cedar(); }
END_NAMESPACE_DISTRHO
