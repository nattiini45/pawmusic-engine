// A tiny VST3 plug-in for tests/plugin_host.py. Own code, MIT.
// Instrument: every held note adds its velocity as a constant level, so the sample a note starts on is exact.
// Effect (-DPAWTEST_EFFECT): passes its input through. Both delay by "latency" samples and report it.
// State holds the parameters and a hidden level no parameter exposes, like a synth's patch.
// PAWTEST_FAULT names a file holding "crash process", "hang process" or "crash state", read at those points.
//
// Variants for tests/plugin_song.py:
// -DPAWTEST_SONG: the right channel carries what the host told it about the song, delayed like the left one:
//   sample n of the song holds field n % 8 (see told()). Held notes outlive a restart, as a synth's voices can.
//   It ends the process when handed more samples at once than it was set up for.
// -DPAWTEST_LATE: a restored state is taken over only by the next processed block, and the knobs do not show it.
// -DPAWTEST_RENAMED: the maker renamed the Gain knob; its number is the same.
// -DPAWTEST_BUSES: a second audio input (a sidechain) and a second output pair.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "pluginterfaces/base/ibstream.h"
#include "pluginterfaces/base/ipluginbase.h"
#include "pluginterfaces/vst/ivstaudioprocessor.h"
#include "pluginterfaces/vst/ivstcomponent.h"
#include "pluginterfaces/vst/ivsteditcontroller.h"
#include "pluginterfaces/vst/ivstevents.h"
#include "pluginterfaces/vst/ivstmidicontrollers.h"
#include "pluginterfaces/vst/ivstparameterchanges.h"
#include "pluginterfaces/vst/ivstprocesscontext.h"
#include "pluginterfaces/vst/vstspeaker.h"

using namespace Steinberg;
using namespace Steinberg::Vst;

namespace {

#ifdef PAWTEST_EFFECT
const char* const kName = "PawTestFx";
const char* const kCategory = "Fx";
const TUID kProcessor = INLINE_UID(0x50415754, 0x45535446, 0x58000000, 0x00000001);
const TUID kController = INLINE_UID(0x50415754, 0x45535446, 0x58000000, 0x00000002);
#else
const char* const kName = "PawTestSynth";
const char* const kCategory = "Instrument|Synth";
const TUID kProcessor = INLINE_UID(0x50415754, 0x45535453, 0x59000000, 0x00000001);
const TUID kController = INLINE_UID(0x50415754, 0x45535453, 0x59000000, 0x00000002);
#endif

enum { kGain = 0, kLatency, kMode, kCount };

struct State {
  double value[kCount] = {0.5, 0.0, 0.0};
  double level = 1.0;
};

bool load(IBStream* stream, State& state) {
  int32 got = 0;
  State read;
  if (!stream || stream->read(&read, sizeof read, &got) != kResultOk || got != sizeof read) return false;
  state = read;
  return true;
}

void text16(String128 out, const char* text) {
  int i = 0;
  for (; text[i] && i < 127; ++i) out[i] = static_cast<TChar>(text[i]);
  out[i] = 0;
}

void fault(const char* where) {
  const char* path = std::getenv("PAWTEST_FAULT");
  std::FILE* file = path ? std::fopen(path, "rb") : nullptr;
  if (!file) return;
  char kind[16] = {}, at[16] = {};
  const int read = std::fscanf(file, "%15s %15s", kind, at);
  std::fclose(file);
  if (read != 2 || std::strcmp(at, where) != 0) return;
  if (std::strcmp(kind, "crash") == 0) std::abort();
  std::this_thread::sleep_for(std::chrono::seconds(60));
}

int32 latency_of(const State& state) { return static_cast<int32>(std::lround(state.value[kLatency] * 1000.0)); }

#ifdef PAWTEST_SONG
// At 48 kHz only, so that a warm-up at another rate hears silence.
float told(const ProcessContext* context, int32 i) {
  if (!context || context->sampleRate != 48000.0) return 0.f;
  const int64 at = context->projectTimeSamples + i;
  const bool looping = (context->state & ProcessContext::kCycleActive) != 0;
  double value = 0;
  switch (((at % 8) + 8) % 8) {
    case 0: value = context->tempo / 1024; break;
    case 1: value = context->timeSigNumerator / 64.0 + context->timeSigDenominator / 4096.0; break;
    case 2: value = (context->state & ProcessContext::kPlaying) ? 0.5 : 0.25; break;
    case 3: value = static_cast<double>(at) / 16777216.0; break;
    case 4: value = (context->projectTimeMusic + i * context->tempo / (60.0 * context->sampleRate)) / 4096; break;
    case 5: value = context->barPositionMusic / 4096; break;
    case 6: value = looping ? context->cycleStartMusic / 4096 + 1.0 / 8192 : 0; break;
    case 7: value = looping ? context->cycleEndMusic / 4096 : 0; break;
  }
  return static_cast<float>(value);
}
#endif

#define REFCOUNTED                                        \
  uint32 refs = 1;                                        \
  uint32 PLUGIN_API addRef() override { return ++refs; }  \
  uint32 PLUGIN_API release() override {                  \
    const uint32 left = --refs;                           \
    if (!left) delete this;                               \
    return left;                                          \
  }
#define OFFER(Interface, Cast)                           \
  if (FUnknownPrivate::iidEqual(iid, Interface::iid)) {  \
    addRef();                                            \
    *obj = static_cast<Cast*>(this);                     \
    return kResultOk;                                    \
  }

class Processor : public IComponent, public IAudioProcessor {
 public:
  REFCOUNTED
  State state;
#ifdef PAWTEST_LATE
  State incoming;
  bool arrived = false;
#endif
  int32 longest = 0;
  double held[128] = {};
  std::vector<float> line[2];
  size_t at = 0;
  virtual ~Processor() = default;
  tresult PLUGIN_API queryInterface(const TUID iid, void** obj) override {
    OFFER(IComponent, IComponent)
    OFFER(IPluginBase, IComponent)
    OFFER(FUnknown, IComponent)
    OFFER(IAudioProcessor, IAudioProcessor)
    *obj = nullptr;
    return kNoInterface;
  }
  tresult PLUGIN_API initialize(FUnknown*) override { return kResultOk; }
  tresult PLUGIN_API terminate() override { return kResultOk; }
  tresult PLUGIN_API getControllerClassId(TUID cid) override {
    std::memcpy(cid, kController, sizeof(TUID));
    return kResultOk;
  }
  tresult PLUGIN_API setIoMode(IoMode) override { return kResultOk; }
  int32 PLUGIN_API getBusCount(MediaType type, BusDirection direction) override {
#if defined(PAWTEST_BUSES)
    return type == kAudio ? 2 : 0;
#elif defined(PAWTEST_EFFECT)
    return type == kAudio ? 1 : 0;
#else
    return type == kAudio ? (direction == kOutput ? 1 : 0) : (direction == kInput ? 1 : 0);
#endif
  }
  tresult PLUGIN_API getBusInfo(MediaType type, BusDirection direction, int32 index, BusInfo& bus) override {
    if (index < 0 || index >= getBusCount(type, direction)) return kResultFalse;
    bus = {};
    bus.mediaType = type;
    bus.direction = direction;
    bus.channelCount = type == kAudio ? 2 : 16;
    text16(bus.name, index ? "extra" : "main");
    bus.busType = index ? kAux : kMain;
    bus.flags = index ? 0 : BusInfo::kDefaultActive;
    return kResultOk;
  }
  tresult PLUGIN_API getRoutingInfo(RoutingInfo&, RoutingInfo&) override { return kNotImplemented; }
  tresult PLUGIN_API activateBus(MediaType, BusDirection, int32, TBool) override { return kResultOk; }
  tresult PLUGIN_API setActive(TBool) override {
#ifndef PAWTEST_SONG
    std::memset(held, 0, sizeof held);
#endif
    for (auto& channel : line) channel.assign(1001, 0.f);
    at = 0;
    return kResultOk;
  }
  tresult PLUGIN_API setState(IBStream* stream) override {
#ifdef PAWTEST_LATE
    arrived = load(stream, incoming) || arrived;
    return arrived ? kResultOk : kResultFalse;
#else
    return load(stream, state) ? kResultOk : kResultFalse;
#endif
  }
  tresult PLUGIN_API getState(IBStream* stream) override {
    fault("state");
    return stream->write(&state, sizeof state, nullptr);
  }
  tresult PLUGIN_API setBusArrangements(SpeakerArrangement*, int32, SpeakerArrangement*, int32) override { return kResultOk; }
  tresult PLUGIN_API getBusArrangement(BusDirection, int32, SpeakerArrangement& arrangement) override {
    arrangement = SpeakerArr::kStereo;
    return kResultOk;
  }
  tresult PLUGIN_API canProcessSampleSize(int32 size) override { return size == kSample32 ? kResultOk : kResultFalse; }
  uint32 PLUGIN_API getLatencySamples() override { return static_cast<uint32>(latency_of(state)); }
  tresult PLUGIN_API setupProcessing(ProcessSetup& setup) override {
    longest = setup.maxSamplesPerBlock;
    return kResultOk;
  }
  tresult PLUGIN_API setProcessing(TBool) override { return kResultOk; }
  uint32 PLUGIN_API getTailSamples() override { return 0; }

  tresult PLUGIN_API process(ProcessData& data) override {
    fault("process");
#ifdef PAWTEST_SONG
    if (data.numSamples > longest) std::abort();
#endif
#ifdef PAWTEST_LATE
    if (arrived) state = incoming;
    arrived = false;
#endif
    if (IParameterChanges* changes = data.inputParameterChanges)
      for (int32 i = 0; i < changes->getParameterCount(); ++i) {
        IParamValueQueue* queue = changes->getParameterData(i);
        int32 offset = 0;
        ParamValue value = 0;
        if (queue->getPoint(queue->getPointCount() - 1, offset, value) == kResultOk && queue->getParameterId() < kCount)
          state.value[queue->getParameterId()] = value;
      }
    if (!data.numOutputs) return kResultOk;
    const double gain = std::pow(10.0, (state.value[kGain] * 24.0 - 12.0) / 20.0) * state.level;
    const int32 late = latency_of(state);
    const int32 count = data.inputEvents ? data.inputEvents->getEventCount() : 0;
    int32 next = 0;
    for (int32 i = 0; i < data.numSamples; ++i) {
      for (Event event{}; next < count && data.inputEvents->getEvent(next, event) == kResultOk && event.sampleOffset <= i; ++next) {
        if (event.type == Event::kNoteOnEvent) held[event.noteOn.pitch & 127] = event.noteOn.velocity;
        if (event.type == Event::kNoteOffEvent) held[event.noteOff.pitch & 127] = 0;
      }
      double sum = 0;
      for (double one : held) sum += one;
      for (int channel = 0; channel < 2; ++channel) {
        float in = data.numInputs ? data.inputs[0].channelBuffers32[channel][i]
                                  : static_cast<float>(sum * 0.1 * (channel ? 0.5 : 1.0));
#ifdef PAWTEST_SONG
        if (channel) in = told(data.processContext, i);
#endif
        line[channel][at] = in;
        data.outputs[0].channelBuffers32[channel][i] =
            static_cast<float>(line[channel][(at + 1001 - static_cast<size_t>(late)) % 1001] * gain);
      }
      at = (at + 1) % 1001;
    }
    return kResultOk;
  }
};

const char* const kModes[] = {"Sine", "Square", "Saw"};

class Controller : public IEditController, public IMidiMapping {
 public:
  REFCOUNTED
  State state;
  virtual ~Controller() = default;
  tresult PLUGIN_API queryInterface(const TUID iid, void** obj) override {
    OFFER(IEditController, IEditController)
    OFFER(IPluginBase, IEditController)
    OFFER(FUnknown, IEditController)
    OFFER(IMidiMapping, IMidiMapping)
    *obj = nullptr;
    return kNoInterface;
  }
  tresult PLUGIN_API initialize(FUnknown*) override { return kResultOk; }
  tresult PLUGIN_API terminate() override { return kResultOk; }
  IComponentHandler* handler = nullptr;
  tresult PLUGIN_API setComponentState(IBStream* stream) override {
#ifdef PAWTEST_LATE
    return stream ? kResultOk : kResultFalse;
#endif
    if (!load(stream, state)) return kResultFalse;
    // Real plug-ins announce a loaded state; without it a host keeps sending the values it had before.
    if (handler) handler->restartComponent(kParamValuesChanged);
    return kResultOk;
  }
  tresult PLUGIN_API setState(IBStream*) override { return kResultOk; }
  tresult PLUGIN_API getState(IBStream*) override { return kResultOk; }
  int32 PLUGIN_API getParameterCount() override { return kCount; }
  tresult PLUGIN_API getParameterInfo(int32 index, ParameterInfo& info) override {
#ifdef PAWTEST_RENAMED
    static const char* const titles[] = {"Output", "Latency", "Mode"};
#else
    static const char* const titles[] = {"Gain", "Latency", "Mode"};
#endif
    static const char* const units[] = {"dB", "samples", ""};
    if (index < 0 || index >= kCount) return kResultFalse;
    info = {};
    info.id = static_cast<ParamID>(index);
    text16(info.title, titles[index]);
    text16(info.units, units[index]);
    info.stepCount = index == kMode ? 2 : 0;
    info.flags = ParameterInfo::kCanAutomate;
    return kResultOk;
  }
  tresult PLUGIN_API getParamStringByValue(ParamID id, ParamValue value, String128 out) override {
    char text[64];
    if (id == kGain) std::snprintf(text, sizeof text, "%.1f", value * 24.0 - 12.0);
    else if (id == kLatency) std::snprintf(text, sizeof text, "%.0f", value * 1000.0);
    else std::snprintf(text, sizeof text, "%s", kModes[static_cast<int>(value * 2.0 + 0.5)]);
    text16(out, text);
    return kResultOk;
  }
  tresult PLUGIN_API getParamValueByString(ParamID, TChar*, ParamValue&) override { return kResultFalse; }
  ParamValue PLUGIN_API normalizedParamToPlain(ParamID, ParamValue value) override { return value; }
  ParamValue PLUGIN_API plainParamToNormalized(ParamID, ParamValue value) override { return value; }
  ParamValue PLUGIN_API getParamNormalized(ParamID id) override { return id < kCount ? state.value[id] : 0; }
  tresult PLUGIN_API setParamNormalized(ParamID id, ParamValue value) override {
    if (id < kCount) state.value[id] = value;
    return kResultOk;
  }
  tresult PLUGIN_API setComponentHandler(IComponentHandler* given) override {
    handler = given;
    return kResultOk;
  }
  IPlugView* PLUGIN_API createView(FIDString) override { return nullptr; }
  tresult PLUGIN_API getMidiControllerAssignment(int32, int16, CtrlNumber number, ParamID& id) override {
    if (number != kCtrlVolume) return kResultFalse;
    id = kGain;
    return kResultTrue;
  }
};

class Factory : public IPluginFactory2 {
 public:
  uint32 PLUGIN_API addRef() override { return 100; }
  uint32 PLUGIN_API release() override { return 100; }
  tresult PLUGIN_API queryInterface(const TUID iid, void** obj) override {
    OFFER(IPluginFactory, IPluginFactory2)
    OFFER(IPluginFactory2, IPluginFactory2)
    OFFER(FUnknown, IPluginFactory2)
    *obj = nullptr;
    return kNoInterface;
  }
  tresult PLUGIN_API getFactoryInfo(PFactoryInfo* info) override {
    *info = PFactoryInfo("PawMusic tests", "", "", PFactoryInfo::kUnicode);
    return kResultOk;
  }
  int32 PLUGIN_API countClasses() override { return 2; }
  tresult PLUGIN_API getClassInfo(int32 index, PClassInfo* info) override {
    if (index < 0 || index > 1) return kResultFalse;
    *info = PClassInfo(index ? kController : kProcessor, PClassInfo::kManyInstances,
                       index ? "Component Controller Class" : kVstAudioEffectClass, kName);
    return kResultOk;
  }
  tresult PLUGIN_API getClassInfo2(int32 index, PClassInfo2* info) override {
    if (index < 0 || index > 1) return kResultFalse;
    *info = PClassInfo2(index ? kController : kProcessor, PClassInfo::kManyInstances,
                        index ? "Component Controller Class" : kVstAudioEffectClass, kName, 0, kCategory, "PawMusic tests",
                        "1.0.0", "VST 3");
    return kResultOk;
  }
  tresult PLUGIN_API createInstance(FIDString cid, FIDString iid, void** obj) override {
    FUnknown* made = nullptr;
    if (FUnknownPrivate::iidEqual(cid, kProcessor)) made = static_cast<IComponent*>(new Processor);
    else if (FUnknownPrivate::iidEqual(cid, kController)) made = static_cast<IEditController*>(new Controller);
    else return kResultFalse;
    const tresult result = made->queryInterface(*reinterpret_cast<const TUID*>(iid), obj);
    made->release();
    return result;
  }
};

}  // namespace

namespace Steinberg {
namespace Vst {
DEF_CLASS_IID(IAudioProcessor)
DEF_CLASS_IID(IComponent)
DEF_CLASS_IID(IEditController)
DEF_CLASS_IID(IMidiMapping)
}
}


#if defined(_WIN32)
#define PAWTEST_EXPORT extern "C" __declspec(dllexport)
PAWTEST_EXPORT bool InitDll() { return true; }
PAWTEST_EXPORT bool ExitDll() { return true; }
#else
#define PAWTEST_EXPORT extern "C" __attribute__((visibility("default")))
PAWTEST_EXPORT bool ModuleEntry(void*) { return true; }
PAWTEST_EXPORT bool ModuleExit() { return true; }
#endif

PAWTEST_EXPORT IPluginFactory* PLUGIN_API GetPluginFactory() {
  static Factory factory;
  return &factory;
}
