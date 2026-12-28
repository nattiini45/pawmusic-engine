// A second test plug-in for tests/plugin_host.py, behaving the way plug-ins from other makers do. Own code, MIT.
// - Several knobs answer a text query with the text of the value they hold, whatever value was asked.
// - Changing the sync or note knob rewrites the delay time, so probing knobs can move other knobs.
// - The controller knows the values only once it is connected to its processor, which shares them.
// - It has read-only and hidden parameters, units, a program list, a bypass, a title used twice, a
//   tempo-dependent default, and a side-chain input and a second output a host must leave silent and ignore.
// Built with -DPAWTEST_INSTRUMENT it is an instrument: each note puts one impulse into the delay.
// PAWTEST_LOG names a file that gets one line for every call a host makes that could change the sound.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "pluginterfaces/base/ibstream.h"
#include "pluginterfaces/base/ipluginbase.h"
#include "pluginterfaces/vst/ivstaudioprocessor.h"
#include "pluginterfaces/vst/ivstcomponent.h"
#include "pluginterfaces/vst/ivsteditcontroller.h"
#include "pluginterfaces/vst/ivsthostapplication.h"
#include "pluginterfaces/vst/ivstmessage.h"
#include "pluginterfaces/vst/ivstparameterchanges.h"
#include "pluginterfaces/vst/ivstevents.h"
#include "pluginterfaces/vst/ivstprocesscontext.h"
#include "pluginterfaces/vst/ivstunits.h"
#include "pluginterfaces/vst/vstspeaker.h"

using namespace Steinberg;
using namespace Steinberg::Vst;

namespace {

const TUID kProcessor = INLINE_UID(0x50415754, 0x45535451, 0x55000000, 0x00000001);
const TUID kController = INLINE_UID(0x50415754, 0x45535451, 0x55000000, 0x00000002);
#ifdef PAWTEST_INSTRUMENT
constexpr bool kInstrument = true;
const char* const kName = "PawTestQuirkSynth";
const char* const kCategories = "Instrument|Synth";
#else
constexpr bool kInstrument = false;
const char* const kName = "PawTestQuirks";
const char* const kCategories = "Fx";
#endif
const char* const kProgramNames[] = {"Init", "Warm", "Bright"};

enum { kMix, kDelay, kSync, kNote, kGain, kMeter, kSecret, kProgram, kBypass, kTwin, kBeat, kCount };
constexpr ParamID kFirstId = 100;  // identifiers are not positions

struct Shared {
  double value[kCount] = {0.5, 0.5, 0.0, 0.0, 0.5, 0.0, 0.25, 0.0, 0.0, 0.5, 0.0};
};

void note_call(const char* format, double a = 0, double b = 0) {
  const char* path = std::getenv("PAWTEST_LOG");
  std::FILE* file = path ? std::fopen(path, "ab") : nullptr;
  if (!file) return;
  std::fprintf(file, format, a, b);
  std::fputc('\n', file);
  std::fclose(file);
}

void text16(String128 out, const char* text) {
  int i = 0;
  for (; text[i] && i < 127; ++i) out[i] = static_cast<TChar>(text[i]);
  out[i] = 0;
}

int choice(double value, int count) { return std::min(count - 1, std::max(0, static_cast<int>(value * (count - 1) + 0.5))); }

double delay_ms(double value) { return 2000.0 * value * value * value; }
double delay_position(double ms) { return std::cbrt(ms / 2000.0); }

// A knob that moves takes the others that follow it along.
bool apply(Shared& shared, int index, double value) {
  shared.value[index] = value;
  if ((index != kSync && index != kNote) || choice(shared.value[kSync], 2) != 1) return false;
  static const double ms[] = {500.0, 250.0, 250.0 / 3.0};
  shared.value[kDelay] = delay_position(ms[choice(shared.value[kNote], 3)]);
  return true;
}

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

class Processor : public IComponent, public IAudioProcessor, public IConnectionPoint {
 public:
  REFCOUNTED
  Shared shared;
  IHostApplication* host = nullptr;
  std::vector<float> line[2];
  size_t at = 0;
  double rate = 48000;
  virtual ~Processor() = default;
  tresult PLUGIN_API queryInterface(const TUID iid, void** obj) override {
    OFFER(IComponent, IComponent)
    OFFER(IPluginBase, IComponent)
    OFFER(FUnknown, IComponent)
    OFFER(IAudioProcessor, IAudioProcessor)
    OFFER(IConnectionPoint, IConnectionPoint)
    *obj = nullptr;
    return kNoInterface;
  }
  tresult PLUGIN_API initialize(FUnknown* context) override {
    note_call("create");
    if (context) context->queryInterface(IHostApplication::iid, reinterpret_cast<void**>(&host));
    return kResultOk;
  }
  tresult PLUGIN_API terminate() override { return kResultOk; }
  tresult PLUGIN_API connect(IConnectionPoint* other) override {
    IMessage* message = nullptr;
    TUID id;
    std::memcpy(id, IMessage::iid, sizeof(TUID));
    if (!host || host->createInstance(id, id, reinterpret_cast<void**>(&message)) != kResultOk || !message) return kResultFalse;
    message->setMessageID("shared");
    Shared* pointer = &shared;
    message->getAttributes()->setBinary("at", &pointer, sizeof pointer);
    other->notify(message);
    message->release();
    return kResultOk;
  }
  tresult PLUGIN_API disconnect(IConnectionPoint*) override { return kResultOk; }
  tresult PLUGIN_API notify(IMessage*) override { return kResultOk; }
  tresult PLUGIN_API getControllerClassId(TUID cid) override {
    std::memcpy(cid, kController, sizeof(TUID));
    return kResultOk;
  }
  tresult PLUGIN_API setIoMode(IoMode) override { return kResultOk; }
  int32 PLUGIN_API getBusCount(MediaType type, BusDirection direction) override {
    if (type == kEvent) return kInstrument && direction == kInput ? 1 : 0;
    return kInstrument && direction == kInput ? 0 : 2;
  }
  tresult PLUGIN_API getBusInfo(MediaType type, BusDirection direction, int32 index, BusInfo& bus) override {
    if (index < 0 || index >= getBusCount(type, direction)) return kResultFalse;
    bus = {};
    if (type == kEvent) {
      bus.mediaType = type;
      bus.direction = direction;
      bus.channelCount = 1;
      text16(bus.name, "notes");
      bus.flags = BusInfo::kDefaultActive;
      return kResultOk;
    }
    bus.mediaType = type;
    bus.direction = direction;
    bus.channelCount = index ? 1 : 2;
    text16(bus.name, index ? "side" : "main");
    bus.busType = index ? kAux : kMain;
    bus.flags = index ? 0 : BusInfo::kDefaultActive;
    return kResultOk;
  }
  tresult PLUGIN_API getRoutingInfo(RoutingInfo&, RoutingInfo&) override { return kNotImplemented; }
  tresult PLUGIN_API activateBus(MediaType, BusDirection direction, int32 index, TBool on) override {
    note_call("bus %g %g", direction * 10 + index, on);
    return kResultOk;
  }
  tresult PLUGIN_API setActive(TBool on) override {
    note_call("active %g", on);
    for (auto& channel : line) channel.assign(1 << 19, 0.f);
    at = 0;
    return kResultOk;
  }
  tresult PLUGIN_API setState(IBStream* stream) override {
    note_call("setState");
    int32 got = 0;
    Shared read;
    if (stream->read(&read, sizeof read, &got) != kResultOk || got != sizeof read) return kResultFalse;
    shared = read;
    return kResultOk;
  }
  tresult PLUGIN_API getState(IBStream* stream) override { return stream->write(&shared, sizeof shared, nullptr); }
  tresult PLUGIN_API setBusArrangements(SpeakerArrangement*, int32, SpeakerArrangement*, int32) override {
    note_call("arrange");
    return kResultOk;
  }
  tresult PLUGIN_API getBusArrangement(BusDirection, int32 index, SpeakerArrangement& arrangement) override {
    arrangement = index ? SpeakerArr::kMono : SpeakerArr::kStereo;
    return kResultOk;
  }
  tresult PLUGIN_API canProcessSampleSize(int32 size) override { return size == kSample32 ? kResultOk : kResultFalse; }
  uint32 PLUGIN_API getLatencySamples() override { return 0; }
  tresult PLUGIN_API setupProcessing(ProcessSetup& setup) override {
    rate = setup.sampleRate;
    note_call("setup %g %g", setup.sampleRate, setup.maxSamplesPerBlock);
    return kResultOk;
  }
  tresult PLUGIN_API setProcessing(TBool) override { return kResultOk; }
  uint32 PLUGIN_API getTailSamples() override { return 0; }

  tresult PLUGIN_API process(ProcessData& data) override {
    if (IParameterChanges* changes = data.inputParameterChanges)
      for (int32 i = 0; i < changes->getParameterCount(); ++i) {
        IParamValueQueue* queue = changes->getParameterData(i);
        int32 offset = 0;
        ParamValue value = 0;
        const int index = static_cast<int>(queue->getParameterId() - kFirstId);
        if (index >= 0 && index < kCount && queue->getPoint(queue->getPointCount() - 1, offset, value) == kResultOk) {
          note_call("change %g %.6f", index, value);
          apply(shared, index, value);
        }
      }
    if (data.processContext && (data.processContext->state & ProcessContext::kTempoValid))
      shared.value[kBeat] = 60.0 / data.processContext->tempo;  // one beat in seconds, up to one
    if (!data.numOutputs) return kResultOk;
    std::vector<float> struck(static_cast<size_t>(data.numSamples), 0.f);
    if (kInstrument && data.inputEvents)
      for (int32 i = 0; i < data.inputEvents->getEventCount(); ++i) {
        Event event{};
        if (data.inputEvents->getEvent(i, event) == kResultOk && event.type == Event::kNoteOnEvent &&
            event.sampleOffset < data.numSamples)
          struck[static_cast<size_t>(event.sampleOffset)] = event.noteOn.velocity;
      }
    const bool bypass = shared.value[kBypass] >= 0.5;
    const float gain = static_cast<float>(std::pow(10.0, (shared.value[kGain] * 24.0 - 12.0) / 20.0));
    const float mix = static_cast<float>(shared.value[kMix]);
    const size_t late = static_cast<size_t>(std::lround(delay_ms(shared.value[kDelay]) * rate / 1000.0));
    const size_t size = line[0].size();
    for (int32 i = 0; i < data.numSamples; ++i) {
      const float side = data.numInputs > 1 && data.inputs[1].numChannels > 0 && data.inputs[1].channelBuffers32
                             ? data.inputs[1].channelBuffers32[0][i]
                             : 0.f;
      for (int channel = 0; channel < 2; ++channel) {
        const float in = kInstrument ? struck[static_cast<size_t>(i)]
                         : data.numInputs ? data.inputs[0].channelBuffers32[channel][i]
                                          : 0.f;
        line[channel][at] = in;
        const float delayed = line[channel][(at + size - std::min(late, size - 1)) % size];
        data.outputs[0].channelBuffers32[channel][i] = bypass ? in : gain * (in + mix * (delayed - in)) + side;
      }
      at = (at + 1) % size;
    }
    return kResultOk;
  }
};

struct Knob {
  const char* title;
  const char* units;
  int32 steps, flags;
};
const Knob kKnobs[kCount] = {
    {"Mix", "%", 0, ParameterInfo::kCanAutomate},
    {"Delay", "ms", 0, ParameterInfo::kCanAutomate},
    {"Sync", "", 1, ParameterInfo::kCanAutomate | ParameterInfo::kIsList},
    {"Note", "", 2, ParameterInfo::kCanAutomate | ParameterInfo::kIsList},
    {"Gain", "dB", 0, ParameterInfo::kCanAutomate},
    {"Meter", "", 0, ParameterInfo::kIsReadOnly},
    {"Secret", "", 0, ParameterInfo::kIsHidden},
    {"Program", "", 2, ParameterInfo::kIsProgramChange | ParameterInfo::kIsList},
    {"Bypass", "", 1, ParameterInfo::kCanAutomate | ParameterInfo::kIsBypass},
    {"Gain", "dB", 0, ParameterInfo::kCanAutomate},
    {"Beat", "s", 0, ParameterInfo::kCanAutomate},
};

// The text of a position, for the knobs that answer properly.
bool answers(int index) { return index == kGain || index == kTwin || index == kProgram || index == kBypass; }

void describe_value(int index, double value, char* text, size_t room) {
  static const char* const syncs[] = {"Msec", "Note"};
  static const char* const notes[] = {"1/4", "1/8", "1/16T"};
  switch (index) {
    case kMix: std::snprintf(text, room, "%.1f%%", value * 100.0); break;
    case kDelay: std::snprintf(text, room, "%.1fms", delay_ms(value)); break;
    case kSync: std::snprintf(text, room, "%s", syncs[choice(value, 2)]); break;
    case kNote: std::snprintf(text, room, "%s", notes[choice(value, 3)]); break;
    case kGain:
    case kTwin: std::snprintf(text, room, "%.1f", value * 24.0 - 12.0); break;
    case kProgram: std::snprintf(text, room, "%s", kProgramNames[choice(value, 3)]); break;
    case kBypass: std::snprintf(text, room, "%s", value >= 0.5 ? "On" : "Off"); break;
    default: std::snprintf(text, room, "%.2f", value); break;
  }
}

class Controller : public IEditController, public IConnectionPoint, public IUnitInfo {
 public:
  REFCOUNTED
  Shared* shared = nullptr;  // the processor's, once connected
  Shared alone;
  IComponentHandler* handler = nullptr;
  virtual ~Controller() = default;
  Shared& values() { return shared ? *shared : alone; }
  tresult PLUGIN_API queryInterface(const TUID iid, void** obj) override {
    OFFER(IEditController, IEditController)
    OFFER(IPluginBase, IEditController)
    OFFER(FUnknown, IEditController)
    OFFER(IConnectionPoint, IConnectionPoint)
    OFFER(IUnitInfo, IUnitInfo)
    *obj = nullptr;
    return kNoInterface;
  }
  tresult PLUGIN_API initialize(FUnknown*) override { return kResultOk; }
  int32 PLUGIN_API getUnitCount() override { return 2; }
  tresult PLUGIN_API getUnitInfo(int32 index, UnitInfo& unit) override {
    if (index < 0 || index > 1) return kResultFalse;
    unit = {};
    unit.id = index;
    unit.parentUnitId = index ? kRootUnitId : kNoParentUnitId;
    unit.programListId = index ? kNoProgramListId : static_cast<ProgramListID>(kFirstId + kProgram);
    text16(unit.name, index ? "Echo" : "Root");
    return kResultOk;
  }
  int32 PLUGIN_API getProgramListCount() override { return 1; }
  tresult PLUGIN_API getProgramListInfo(int32 index, ProgramListInfo& list) override {
    if (index != 0) return kResultFalse;
    list = {};
    list.id = static_cast<ProgramListID>(kFirstId + kProgram);
    list.programCount = 3;
    text16(list.name, "Factory");
    return kResultOk;
  }
  tresult PLUGIN_API getProgramName(ProgramListID, int32 index, String128 name) override {
    if (index < 0 || index > 2) return kResultFalse;
    text16(name, kProgramNames[index]);
    return kResultOk;
  }
  tresult PLUGIN_API getProgramInfo(ProgramListID, int32, Vst::CString, String128) override { return kResultFalse; }
  tresult PLUGIN_API hasProgramPitchNames(ProgramListID, int32) override { return kResultFalse; }
  tresult PLUGIN_API getProgramPitchName(ProgramListID, int32, int16, String128) override { return kResultFalse; }
  UnitID PLUGIN_API getSelectedUnit() override { return kRootUnitId; }
  tresult PLUGIN_API selectUnit(UnitID) override { return kResultOk; }
  tresult PLUGIN_API getUnitByBus(MediaType, BusDirection, int32, int32, UnitID&) override { return kResultFalse; }
  tresult PLUGIN_API setUnitProgramData(int32, int32, IBStream*) override { return kResultFalse; }
  tresult PLUGIN_API terminate() override { return kResultOk; }
  tresult PLUGIN_API connect(IConnectionPoint*) override { return kResultOk; }
  tresult PLUGIN_API disconnect(IConnectionPoint*) override {
    shared = nullptr;
    return kResultOk;
  }
  tresult PLUGIN_API notify(IMessage* message) override {
    const void* bytes = nullptr;
    uint32 size = 0;
    if (message->getAttributes()->getBinary("at", bytes, size) != kResultOk || size != sizeof shared) return kResultFalse;
    std::memcpy(&shared, bytes, sizeof shared);
    return kResultOk;
  }
  tresult PLUGIN_API setComponentState(IBStream*) override {
    note_call("setComponentState");
    if (handler) handler->restartComponent(kParamValuesChanged);
    return kResultOk;
  }
  tresult PLUGIN_API setState(IBStream*) override {
    note_call("controller setState");
    return kResultOk;
  }
  tresult PLUGIN_API getState(IBStream*) override { return kResultOk; }
  int32 PLUGIN_API getParameterCount() override { return kCount; }
  tresult PLUGIN_API getParameterInfo(int32 index, ParameterInfo& info) override {
    if (index < 0 || index >= kCount) return kResultFalse;
    info = {};
    info.id = kFirstId + static_cast<ParamID>(index);
    text16(info.title, kKnobs[index].title);
    text16(info.units, kKnobs[index].units);
    info.stepCount = kKnobs[index].steps;
    info.flags = kKnobs[index].flags;
    info.unitId = index == kDelay || index == kSync || index == kNote ? 1 : kRootUnitId;
    return kResultOk;
  }
  tresult PLUGIN_API getParamStringByValue(ParamID id, ParamValue value, String128 out) override {
    const int index = static_cast<int>(id - kFirstId);
    if (index < 0 || index >= kCount || !shared) return kResultFalse;
    char text[64];
    describe_value(index, answers(index) ? value : shared->value[index], text, sizeof text);
    text16(out, text);
    return kResultOk;
  }
  tresult PLUGIN_API getParamValueByString(ParamID, TChar*, ParamValue&) override { return kResultFalse; }
  ParamValue PLUGIN_API normalizedParamToPlain(ParamID, ParamValue value) override { return value; }
  ParamValue PLUGIN_API plainParamToNormalized(ParamID, ParamValue value) override { return value; }
  ParamValue PLUGIN_API getParamNormalized(ParamID id) override {
    const int index = static_cast<int>(id - kFirstId);
    return index >= 0 && index < kCount ? values().value[index] : 0;
  }
  tresult PLUGIN_API setParamNormalized(ParamID id, ParamValue value) override {
    const int index = static_cast<int>(id - kFirstId);
    if (index < 0 || index >= kCount) return kResultFalse;
    note_call("set %g %.6f", index, value);
    if (apply(values(), index, value) && handler) {
      handler->beginEdit(kFirstId + kDelay);
      handler->performEdit(kFirstId + kDelay, values().value[kDelay]);
      handler->endEdit(kFirstId + kDelay);
    }
    return kResultOk;
  }
  tresult PLUGIN_API setComponentHandler(IComponentHandler* given) override {
    handler = given;
    return kResultOk;
  }
  IPlugView* PLUGIN_API createView(FIDString) override { return nullptr; }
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
                        index ? "Component Controller Class" : kVstAudioEffectClass, kName, 0, kCategories, "PawMusic tests",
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
DEF_CLASS_IID(IConnectionPoint)
DEF_CLASS_IID(IEditController)
DEF_CLASS_IID(IHostApplication)
DEF_CLASS_IID(IMessage)
DEF_CLASS_IID(IUnitInfo)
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
