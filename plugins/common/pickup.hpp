// Single physical take at all times. No oscillators, loop, old-note tail or second tap.
#pragma once
#include "paw.hpp"

namespace paw {
struct Pickup {
  Tap tap;
  Pole tone;
  unsigned rolls[128] = {};
  int key = -1;
  float rate = 1, gain = 0, bend = 0, wheelNow = 0, touch = 1, expression = 1;
  float age = 0, off = 0, palm = 0, damping = 1;
  bool held = false;

  template<int N, class Spec>
  void event(const Midi& m, const Zone (&zones)[N], const int16_t* pcm, Spec spec) {
    if (m.kind == 0x90) {
      key = m.a;
      const int layer = spec.layer(m.b);
      const Zone* z = nearest(zones, key, layer, rolls[key]++ % 4);
      if (!z) { tap = {}; return; }
      tap.open(pcm, *z);
      rate = semis(key - z->key - z->cents * .01f);
      gain = z->gain * spec.stroke(unit(m.b / 127.f));
      age = off = 0;
      tone = {};
      held = true;
      damping = 1;
    } else if (m.kind == 0x80 && m.a == key) held = false;
    else if (m.kind == 0xe0) bend = 2 * wheel(m);
    else if (m.kind == 0xb0) {
      if (m.a == 11) touch = unit(m.b / 127.f);
      if (m.a == 74) palm = unit(m.b / 127.f);
      if (m.a == 120 || m.a == 123) held = false;
    }
  }

  float tick(float dt, float lowpass, float decay, float release) {
    expression += (touch - expression) * std::min(1.f, 115 * dt);
    wheelNow += (bend - wheelNow) * std::min(1.f, 530 * dt);
    if (!tap.live()) return 0;
    age += dt;
    if (!held) off += dt / release;
    if (off >= 1) { tap = {}; return 0; }
    const float s = tap.read(BANK_RATE * dt * rate * semis(wheelNow));
    damping *= decay;
    return tone.run(s, lowpass) * gain * expression * damping * ease(age * 1800) * ease(1 - off);
  }
};
}  // namespace paw
