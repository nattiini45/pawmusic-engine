// Archtop electric, magnetic pickup; Karoryfer Shinyguitar.
#include "DistrhoPlugin.hpp"
#include "pickup.hpp"
extern "C" const int16_t _binary_breaker_bin_start[];
namespace {
using namespace paw;
#include "breaker.h"
struct Hand {
  static int layer(int v) { return (v > 54) + (v > 82) + (v > 108); }
  static float stroke(float v) { return .24f + .91f * v; }
  static constexpr float cutoff = 4200, span = 13300, choke = 14;
};
}  // namespace

START_NAMESPACE_DISTRHO
class Breaker final : public Plugin {
  paw::Pickup string;
  float par[3] = {.72f, .8f, .34f};

 public:
  Breaker() : Plugin(3, 0, 0) {}
  const char* getLabel() const override { return "Breaker"; }
  const char* getMaker() const override { return "PawMusic"; }
  const char* getLicense() const override { return "Local use; Karoryfer samples CC0; DPF ISC"; }
  uint32_t getVersion() const override { return d_version(1, 0, 0); }
  void initParameter(uint32_t i, Parameter& p) override {
    static const char* names[] = {"Level", "Tone", "Release"};
    static const char* symbols[] = {"level", "tone", "release"};
    p.name = names[i]; p.symbol = symbols[i];
    p.hints = kParameterIsAutomatable;
    p.ranges.min = 0; p.ranges.max = 1; p.ranges.def = par[i];
  }
  float getParameterValue(uint32_t i) const override { return par[i]; }
  void setParameterValue(uint32_t i, float v) override { if (i < 3) par[i] = paw::unit(v); }
  void activate() override { string = {}; }
  void run(const float**, float** out, uint32_t frames, const MidiEvent* ev, uint32_t num) override {
    const float sr = float(getSampleRate()), dt = 1 / sr;
    const float fc = Hand::cutoff + Hand::span * par[1];
    float k = 0, decay = 1;
    uint32_t j = 0;
    for (uint32_t i = 0; i < frames; i++) {
      if (i == 0 || (j < num && ev[j].frame <= i)) {
        while (j < num && ev[j].frame <= i) {
          const MidiEvent& e = ev[j++];
          string.event(paw::decode(e.data, e.size), bank, _binary_breaker_bin_start, Hand{});
        }
        const float mute = string.palm * string.palm;
        k = paw::pole(fc * (1 - .86f * mute), sr);
        decay = std::exp(-dt * Hand::choke * mute);
      }
      const float y = string.tick(dt, k, decay, .006f + .04f * par[2]);
      out[0][i] = out[1][i] = y * par[0];
    }
  }
};
Plugin* createPlugin() { return new Breaker(); }
END_NAMESPACE_DISTRHO
