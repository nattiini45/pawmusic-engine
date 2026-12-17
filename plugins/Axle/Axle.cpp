// Flatwound electric bass, neck pickup; Karoryfer Swagbass.
#include "DistrhoPlugin.hpp"
#include "pickup.hpp"
extern "C" const int16_t _binary_axle_bin_start[];
namespace {
using namespace paw;
#include "axle.h"
struct Hand {
  static int layer(int v) { return (v > 65) + (v > 103); }
  static float stroke(float v) { return .16f + .96f * std::sqrt(v) * v; }
  static constexpr float cutoff = 1650, span = 10100, choke = 10;
};
}  // namespace

START_NAMESPACE_DISTRHO
class Axle final : public Plugin {
  paw::Pickup string;
  float par[3] = {.72f, .8f, .34f};

 public:
  Axle() : Plugin(3, 0, 0) {}
  const char* getLabel() const override { return "Axle"; }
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
          string.event(paw::decode(e.data, e.size), bank, _binary_axle_bin_start, Hand{});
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
Plugin* createPlugin() { return new Axle(); }
END_NAMESPACE_DISTRHO
