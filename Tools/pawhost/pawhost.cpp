// pawhost: PawMusic's own VST3 host, one process per loaded plug-in. Tools/plugin_host.py builds it,
// starts it and talks to it over stdin/stdout. A crash or hang in a plug-in ends this process and not
// the engine. Own code, MIT, against Steinberg's MIT-licensed VST3 interfaces (vst3/LICENSE.txt).
//
// Frames are [u32 length][u8 operation or status][payload], little-endian; strings and byte blocks are
// [u32 length][bytes]; audio is planar float32, left channel first.
//
// The host has two ways of printing. The first way's call order, block sizes, warm-up and reset behaviour
// follow what songs were rendered with before: they are part of how a song sounds, so change them only
// as a deliberate sound change. The second way starts when kSong describes the song before kLoad: the
// plug-in hears the song's tempo and position, takes a restored sound over before anyone reads it, and
// reports its delay with each print so that the caller can remove it.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <stdexcept>
#include <thread>

#include "support.h"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <objbase.h>
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace {

using namespace paw;

constexpr int32 kStereo = 2;
constexpr int32 kWarmBlock = 2048;
constexpr int32 kProbeBlock = 512;
constexpr double kWarmRate = 44100.0;
constexpr double kWarmSeconds = 10.0;
constexpr int kControllers = 130;
constexpr int kTextSteps = 1000;  // plugin_params.STEPS
constexpr int32 kSettleBlock = 512;
constexpr double kSongRate = 48000.0;
constexpr float kSilent = 1e-5f;
constexpr double kReadySeconds = 10.0;  // waiting for a first sound
constexpr double kQuietSeconds = 2.0, kRingSeconds = 30.0;  // letting that sound die, in audio time
constexpr int kAllSoundOff = 120, kAllNotesOff = 123;

struct Failure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::string utf8(const char16_t* text, size_t limit) {
  std::string out;
  for (size_t i = 0; i < limit && text[i]; ++i) {
    uint32 code = text[i];
    if (code >= 0xD800 && code < 0xDC00 && i + 1 < limit && text[i + 1] >= 0xDC00 && text[i + 1] < 0xE000)
      code = 0x10000 + ((code - 0xD800) << 10) + (text[++i] - 0xDC00);
    else if (code >= 0xD800 && code < 0xE000)
      code = 0xFFFD;
    if (code < 0x80) out += static_cast<char>(code);
    else if (code < 0x800) out += {static_cast<char>(0xC0 | (code >> 6)), static_cast<char>(0x80 | (code & 63))};
    else if (code < 0x10000)
      out += {static_cast<char>(0xE0 | (code >> 12)), static_cast<char>(0x80 | ((code >> 6) & 63)),
              static_cast<char>(0x80 | (code & 63))};
    else
      out += {static_cast<char>(0xF0 | (code >> 18)), static_cast<char>(0x80 | ((code >> 12) & 63)),
              static_cast<char>(0x80 | ((code >> 6) & 63)), static_cast<char>(0x80 | (code & 63))};
  }
  return out;
}

std::string utf8(const TChar* text) { return utf8(reinterpret_cast<const char16_t*>(text), 128); }

std::u16string utf16(const std::string& text) {
  std::u16string out;
  for (size_t i = 0; i < text.size();) {
    const unsigned char lead = static_cast<unsigned char>(text[i++]);
    const int more = lead >= 0xF0 ? 3 : lead >= 0xE0 ? 2 : lead >= 0xC0 ? 1 : 0;
    uint32 code = more ? lead & (0x3Fu >> more) : lead;
    for (int k = 0; k < more && i < text.size(); ++k) code = (code << 6) | (static_cast<unsigned char>(text[i++]) & 63);
    if (code >= 0x10000) {
      code -= 0x10000;
      out += static_cast<char16_t>(0xD800 + (code >> 10));
      out += static_cast<char16_t>(0xDC00 + (code & 0x3FF));
    } else {
      out += static_cast<char16_t>(code);
    }
  }
  return out;
}

std::string ascii(const char* text, size_t limit) {
  size_t length = 0;
  while (length < limit && text[length]) ++length;
  return std::string(text, length);
}

std::string class_id_text(const TUID cid) {
  const unsigned char* b = reinterpret_cast<const unsigned char*>(cid);
  char out[33] = {};
#if COM_COMPATIBLE
  const unsigned first = unsigned(b[0]) | unsigned(b[1]) << 8 | unsigned(b[2]) << 16 | unsigned(b[3]) << 24;
  std::snprintf(out, sizeof out, "%08X%04X%04X", first, unsigned(b[4] | b[5] << 8), unsigned(b[6] | b[7] << 8));
  for (int i = 8; i < 16; ++i) std::snprintf(out + i * 2, 3, "%02X", b[i]);
#else
  for (int i = 0; i < 16; ++i) std::snprintf(out + i * 2, 3, "%02X", b[i]);
#endif
  return out;
}

class Module {
 public:
  IPluginFactory* factory = nullptr;

  void open(const std::string& path, FUnknown* host) {
    using GetFactory = IPluginFactory* (PLUGIN_API*)();
#ifdef _WIN32
    const int size = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::wstring wide(static_cast<size_t>(size > 0 ? size : 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wide[0], size);
    for (wchar_t& c : wide)
      if (c == L'/') c = L'\\';
    HMODULE module = LoadLibraryExW(wide.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!module) throw Failure("Windows could not load the plug-in (error " + std::to_string(GetLastError()) + ")");
    using Entry = bool (PLUGIN_API*)();
    if (auto entry = reinterpret_cast<Entry>(reinterpret_cast<void*>(GetProcAddress(module, "InitDll"))))
      if (!entry()) throw Failure("The plug-in refused to initialise its module");
    auto get = reinterpret_cast<GetFactory>(reinterpret_cast<void*>(GetProcAddress(module, "GetPluginFactory")));
#else
    void* module = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!module) {
      const char* why = dlerror();
      throw Failure(std::string("Could not load the plug-in: ") + (why ? why : "unknown error"));
    }
    using Entry = bool (PLUGIN_API*)(void*);
    if (auto entry = reinterpret_cast<Entry>(dlsym(module, "ModuleEntry")))
      if (!entry(module)) throw Failure("The plug-in refused to initialise its module");
    auto get = reinterpret_cast<GetFactory>(dlsym(module, "GetPluginFactory"));
#endif
    if (!get) throw Failure("The file is not a VST3 plug-in (no GetPluginFactory)");
    factory = get();
    if (!factory) throw Failure("The plug-in gave no factory");
    IPluginFactory3* third = nullptr;
    if (factory->queryInterface(IPluginFactory3::iid, reinterpret_cast<void**>(&third)) == kResultOk && third)
      third->setHostContext(host);
  }
};

struct ClassInfo {
  TUID cid = {};
  std::string name, vendor, version, categories;
};

std::vector<ClassInfo> audio_classes(IPluginFactory* factory) {
  std::vector<ClassInfo> found;
  IPluginFactory2* second = nullptr;
  IPluginFactory3* third = nullptr;
  factory->queryInterface(IPluginFactory2::iid, reinterpret_cast<void**>(&second));
  factory->queryInterface(IPluginFactory3::iid, reinterpret_cast<void**>(&third));
  PFactoryInfo maker{};
  factory->getFactoryInfo(&maker);
  const int32 count = factory->countClasses();
  for (int32 i = 0; i < count; ++i) {
    PClassInfo basic{};
    if (factory->getClassInfo(i, &basic) != kResultOk) continue;
    if (ascii(basic.category, PClassInfo::kCategorySize) != kVstAudioEffectClass) continue;
    ClassInfo one;
    std::memcpy(one.cid, basic.cid, sizeof(TUID));
    one.name = ascii(basic.name, PClassInfo::kNameSize);
    one.vendor = ascii(maker.vendor, PFactoryInfo::kNameSize);
    PClassInfo2 more{};
    if (second && second->getClassInfo2(i, &more) == kResultOk) {
      one.categories = ascii(more.subCategories, PClassInfo2::kSubCategoriesSize);
      if (more.vendor[0]) one.vendor = ascii(more.vendor, PClassInfo2::kVendorSize);
      one.version = ascii(more.version, PClassInfo2::kVersionSize);
    }
    PClassInfoW wide{};
    if (third && third->getClassInfoUnicode(i, &wide) == kResultOk) {
      one.name = utf8(reinterpret_cast<const char16_t*>(wide.name), PClassInfo::kNameSize);
      if (wide.vendor[0]) one.vendor = utf8(reinterpret_cast<const char16_t*>(wide.vendor), PClassInfo2::kVendorSize);
    }
    found.push_back(one);
  }
  return found;
}

struct Param {
  ParamID id = 0;
  std::string title, units;
  int32 steps = 0, flags = 0;
};

struct MidiIn {
  int64 at = 0;
  uint8 kind = 0, channel = 0, data = 0;
  int32 value = 0;
  std::vector<uint8> bytes;
};

enum { kNoteOn = 1, kNoteOff, kControl, kPitch, kAftertouch, kProgram, kPolyPressure, kSysex };

struct Song {
  bool timed = false, looping = false;
  double tempo = 120.0, loop_start = 0, loop_end = 0;  // the loop in quarter notes
  int32 numerator = 4, denominator = 4;
  double load_wait = 0.5;  // seconds a restored sound may take to arrive
};

void pump();

class Instance : public HandlerOwner {
 public:
  Module module;
  ClassInfo info;
  HostApplication host;
  ComponentHandler handler;
  IComponent* component = nullptr;
  IAudioProcessor* processor = nullptr;
  IEditController* controller = nullptr;
  IConnectionPoint* component_point = nullptr;
  IConnectionPoint* controller_point = nullptr;
  bool single = false, instrument = false, persists = false, prepared = false;
  double rate = 0;
  int32 block = 0;
  uint32 latency = 0;
  std::vector<Param> params;
  std::vector<float> values;
  std::map<size_t, float> pending;
  std::map<size_t, std::vector<std::string>> held_texts;  // see name_held_values
  std::map<std::pair<int, int>, ParamID> midi;
  ParamChanges changes, out_changes;
  EventList events, out_events;
  Song song;
  int64 playhead = 0, processed = 0;  // song position of the next block, and samples since the last start
  bool playing = false, used = false;  // used: has printed since it was made
  std::set<size_t> asked;              // knobs set on top of the restored sound

  ~Instance() override = default;

  void edited(ParamID id, ParamValue value) override {
    for (size_t i = 0; i < params.size(); ++i)
      if (params[i].id == id) {
        values[i] = static_cast<float>(value);
        pending[i] = values[i];
      }
  }

  void restarted(int32 flags) override {
    if (!controller) return;
    if (flags & kParamValuesChanged)
      for (size_t i = 0; i < params.size(); ++i) values[i] = static_cast<float>(controller->getParamNormalized(params[i].id));
    if ((flags & kLatencyChanged) && processor) latency = processor->getLatencySamples();
    if (flags & kMidiCCAssignmentChanged) read_midi_map();
    if ((flags & kReloadComponent) && component && processor) cycle();
  }

  template <class T>
  T* make(const TUID cid) {
    T* object = nullptr;
    if (module.factory->createInstance(cid, T::iid, reinterpret_cast<void**>(&object)) != kResultOk || !object)
      throw Failure("The plug-in could not create " + info.name);
    return object;
  }

  void load(const std::string& path, const std::string& wanted) {
    handler.owner = this;
    module.open(path, static_cast<IHostApplication*>(&host));
    const std::vector<ClassInfo> classes = audio_classes(module.factory);
    if (classes.empty()) throw Failure("The file holds no VST3 audio plug-in");
    std::string listed;
    const ClassInfo* chosen = nullptr;
    for (const ClassInfo& one : classes) {
      listed += (listed.empty() ? "" : ", ") + one.name;
      if (!wanted.empty() && one.name == wanted && !chosen) chosen = &one;
    }
    if (!chosen && wanted.empty() && classes.size() == 1) chosen = &classes.front();
    if (!chosen) {
      if (wanted.empty()) throw Failure("The file holds more than one plug-in; choose one of: " + listed);
      throw Failure("The file has no plug-in named " + wanted + "; it holds: " + listed);
    }
    info = *chosen;
    instrument = info.categories.find("Instrument") != std::string::npos;

    IComponent* scan = make<IComponent>(info.cid);
    scan->initialize(static_cast<IHostApplication*>(&host));
    scan->terminate();
    scan->release();

    create();
    if (song.timed) {
      // No warm-up note here: it would still be sounding in the print. See ready().
      settle(0);
      name_held_values();
    } else if (instrument) {
      warm_up();
      name_held_values();  // an instrument's are named once it is released, an effect's while it is active
    } else {
      classify();
      for (size_t i = 0; i < params.size(); ++i)
        if (params[i].flags & ParameterInfo::kIsReadOnly)
          values[i] = static_cast<float>(controller->getParamNormalized(params[i].id));
    }
  }

  void create() {
    component = make<IComponent>(info.cid);
    if (component->initialize(static_cast<IHostApplication*>(&host)) != kResultOk)
      throw Failure(info.name + " refused to initialise");
    if (component->queryInterface(IAudioProcessor::iid, reinterpret_cast<void**>(&processor)) != kResultOk || !processor)
      throw Failure(info.name + " has no audio processor");
    single = component->queryInterface(IEditController::iid, reinterpret_cast<void**>(&controller)) == kResultOk && controller;
    if (!single) {
      TUID cid = {};
      if (component->getControllerClassId(cid) != kResultOk) throw Failure(info.name + " names no edit controller");
      controller = make<IEditController>(cid);
      if (controller->initialize(static_cast<IHostApplication*>(&host)) != kResultOk)
        throw Failure(info.name + " refused to initialise its controller");
    }
    controller->setComponentHandler(static_cast<IComponentHandler*>(&handler));
    component->queryInterface(IConnectionPoint::iid, reinterpret_cast<void**>(&component_point));
    controller->queryInterface(IConnectionPoint::iid, reinterpret_cast<void**>(&controller_point));
    if (!single && component_point && controller_point) {
      component_point->connect(controller_point);
      controller_point->connect(component_point);
    }
    MemoryStream state;
    if (component->getState(&state) == kResultOk) {
      state.at = 0;
      controller->setComponentState(&state);
    }
    read_params();
    read_midi_map();
    prepared = false;
    pending.clear();
    if (instrument && component->getBusCount(kEvent, kInput) > 0) component->activateBus(kEvent, kInput, 0, true);
    setup(kRealtime, 1024, kWarmRate);
  }

  void destroy() {
    params.clear();
    if (!single && component_point && controller_point) {
      component_point->disconnect(controller_point);
      controller_point->disconnect(component_point);
    }
    if (component_point) component_point->release();
    if (controller_point) controller_point->release();
    component_point = controller_point = nullptr;
    if (controller) {
      controller->setComponentHandler(nullptr);
      if (!single) controller->terminate();
      controller->release();
      controller = nullptr;
    }
    if (processor) processor->release();
    processor = nullptr;
    if (component) {
      component->terminate();
      component->release();
      component = nullptr;
    }
  }

  void read_params() {
    params.clear();
    values.clear();
    const int32 count = controller->getParameterCount();
    for (int32 i = 0; i < count; ++i) {
      ParameterInfo raw{};
      if (controller->getParameterInfo(i, raw) != kResultOk) continue;
      Param one;
      one.id = raw.id;
      one.title = utf8(raw.title);
      one.units = utf8(raw.units);
      one.steps = raw.stepCount;
      one.flags = raw.flags;
      params.push_back(one);
      values.push_back(static_cast<float>(controller->getParamNormalized(raw.id)));
    }
  }

  void read_midi_map() {
    midi.clear();
    IMidiMapping* mapping = nullptr;
    if (!controller || controller->queryInterface(IMidiMapping::iid, reinterpret_cast<void**>(&mapping)) != kResultOk || !mapping)
      return;
    for (int channel = 0; channel < 16; ++channel)
      for (int number = 0; number < kControllers; ++number) {
        ParamID id = 0;
        if (mapping->getMidiControllerAssignment(0, static_cast<int16>(channel), static_cast<CtrlNumber>(number), id) == kResultTrue)
          midi[{channel, number}] = id;
      }
    mapping->release();
  }

  static float position(int step) { return static_cast<float>(step) / static_cast<float>(kTextSteps); }

  std::string text_at(size_t index, float value) {
    String128 text = {};
    if (controller->getParamStringByValue(params[index].id, value, text) != kResultOk) text[0] = 0;
    return utf8(text);
  }

  // Many plug-ins answer every text query with the text of the value they hold. The values of such a
  // parameter are named by setting each one, once, at load, which is how songs have always had them:
  // a knob that this moves along stays moved, and the processor is told the value of each one set here.
  void name_held_values() {
    for (size_t i = 0; i < params.size(); ++i) {
      const std::string first = text_at(i, 0.f);
      int step = 1;
      while (step <= kTextSteps && text_at(i, position(step)) == first) ++step;
      if (step <= kTextSteps) continue;
      const float held = values[i];
      std::vector<std::string>& texts = held_texts[i];
      for (step = 0; step <= kTextSteps; ++step) {
        controller->setParamNormalized(params[i].id, position(step));
        texts.push_back(text_at(i, position(step)));
        controller->setParamNormalized(params[i].id, held);
      }
      values[i] = pending[i] = held;
    }
  }

  void set_by_song(size_t index, float value) {
    set(index, value);
    asked.insert(index);
  }

  void set(size_t index, float value) {
    controller->setParamNormalized(params[index].id, value);
    if (values[index] != value) {
      values[index] = value;
      pending[index] = value;
    }
  }

  void setup(int32 mode, int32 size, double sample_rate) {
    ProcessSetup wanted{};
    wanted.processMode = mode;
    wanted.symbolicSampleSize = kSample32;
    wanted.maxSamplesPerBlock = size;
    wanted.sampleRate = sample_rate;
    processor->setupProcessing(wanted);
  }

  void arrange() {
    for (BusDirection direction : {kInput, kOutput}) {
      if (direction == kInput && instrument) continue;
      if (component->getBusCount(kAudio, direction) < 1)
        throw Failure(info.name + (direction == kInput ? " has no audio input" : " has no audio output"));
    }
    const int32 inputs = component->getBusCount(kAudio, kInput), outputs = component->getBusCount(kAudio, kOutput);
    std::vector<SpeakerArrangement> in(static_cast<size_t>(inputs), SpeakerArr::kStereo),
        out(static_cast<size_t>(outputs), SpeakerArr::kStereo);
    for (int32 i = 1; i < inputs; ++i) processor->getBusArrangement(kInput, i, in[static_cast<size_t>(i)]);
    for (int32 i = 1; i < outputs; ++i) processor->getBusArrangement(kOutput, i, out[static_cast<size_t>(i)]);
    processor->setBusArrangements(in.data(), inputs, out.data(), outputs);
    for (BusDirection direction : {kInput, kOutput}) {
      if (direction == kInput && instrument) continue;
      SpeakerArrangement got = 0;
      processor->getBusArrangement(direction, 0, got);
      if (SpeakerArr::getChannelCount(got) != kStereo)
        throw Failure("Plugin '" + info.name + "' does not support 2-channel " + (direction == kInput ? "input" : "output") +
                      " (its main bus has " + std::to_string(SpeakerArr::getChannelCount(got)) + ")");
    }
    for (int32 i = 0; i < inputs; ++i) component->activateBus(kAudio, kInput, i, i == 0 && !instrument);
    for (int32 i = 0; i < outputs; ++i) component->activateBus(kAudio, kOutput, i, i == 0);
  }

  void activate() {
    component->setActive(true);
    processor->setProcessing(true);
  }

  void deactivate() {
    processor->setProcessing(false);
    component->setActive(false);
  }

  void cycle() {
    deactivate();
    activate();
  }

  void release() {
    if (instrument && component->getBusCount(kEvent, kInput) > 0) component->activateBus(kEvent, kInput, 0, false);
    deactivate();
    prepared = false;
  }

  void prepare(int32 size, double sample_rate) {
    setup(kOffline, size, sample_rate);
    arrange();
    latency = processor->getLatencySamples();
    if (instrument && component->getBusCount(kEvent, kInput) > 0) component->activateBus(kEvent, kInput, 0, true);
    activate();
    prepared = true;
    rate = sample_rate;
    block = size;
  }

  void process(float* left, float* right, int32 frames, const std::vector<MidiIn>& midi_in) {
    changes.clear();
    out_changes.clear();
    events.events.clear();
    out_events.events.clear();
    for (const MidiIn& message : midi_in) add(message);
    for (const auto& entry : pending) changes.set(params[entry.first].id, entry.second);
    pending.clear();

    float* stereo[kStereo] = {left, right};
    const int32 inputs = component->getBusCount(kAudio, kInput), outputs = component->getBusCount(kAudio, kOutput);
    std::vector<AudioBusBuffers> in(static_cast<size_t>(instrument ? 0 : inputs)), out(static_cast<size_t>(outputs));
    if (!in.empty()) {
      in[0].numChannels = kStereo;
      in[0].channelBuffers32 = stereo;
    }
    if (!out.empty()) {
      out[0].numChannels = kStereo;
      out[0].channelBuffers32 = stereo;
    }

    ProcessContext context{};
    context.state = ProcessContext::kProjectTimeMusicValid | ProcessContext::kTempoValid |
                    ProcessContext::kBarPositionValid | ProcessContext::kTimeSigValid | ProcessContext::kSmpteValid;
    context.sampleRate = rate;
    context.tempo = 120.0;
    context.timeSigNumerator = 4;
    context.timeSigDenominator = 4;
    context.frameRate.framesPerSecond = 30;
    if (song.timed) describe(context);

    ProcessData data{};
    data.processMode = kOffline;
    data.symbolicSampleSize = kSample32;
    data.numSamples = frames;
    data.numInputs = static_cast<int32>(in.size());
    data.numOutputs = static_cast<int32>(out.size());
    data.inputs = in.empty() ? nullptr : in.data();
    data.outputs = out.empty() ? nullptr : out.data();
    data.inputParameterChanges = &changes;
    data.outputParameterChanges = &out_changes;
    data.inputEvents = &events;
    data.outputEvents = &out_events;
    data.processContext = &context;
    processor->process(data);
    for (size_t i = 0; i < out_changes.used; ++i) {
      ParamQueue& queue = *out_changes.queues[i];
      if (!queue.points.empty()) controller->setParamNormalized(queue.id, static_cast<float>(queue.points.back().second));
    }
    if (song.timed) {
      processed += frames;
      if (playing) playhead += frames;
      latency = processor->getLatencySamples();
    }
  }

  void describe(ProcessContext& context) const {
    context.tempo = song.tempo;
    context.timeSigNumerator = song.numerator;
    context.timeSigDenominator = song.denominator;
    context.projectTimeSamples = playhead;
    context.continousTimeSamples = processed;
    context.projectTimeMusic = static_cast<double>(playhead) / rate * song.tempo / 60.0;
    const double bar = song.numerator * 4.0 / song.denominator;  // in quarter notes
    context.barPositionMusic = std::floor(context.projectTimeMusic / bar + 1e-9) * bar;
    context.state |= ProcessContext::kContTimeValid;
    if (playing) context.state |= ProcessContext::kPlaying;
    if (song.looping) {
      context.cycleStartMusic = song.loop_start;
      context.cycleEndMusic = song.loop_end;
      context.state |= ProcessContext::kCycleValid | ProcessContext::kCycleActive;
    }
  }

  void add(const MidiIn& message) {
    const int32 offset = static_cast<int32>(message.at);
    if (message.kind == kControl || message.kind == kPitch || message.kind == kAftertouch) {
      const int number = message.kind == kControl ? message.data : message.kind == kPitch ? kPitchBend : kAfterTouch;
      const auto found = midi.find({message.channel, number});
      const bool known = found != midi.end() && std::any_of(params.begin(), params.end(),
                                                            [&](const Param& one) { return one.id == found->second; });
      if (!known) return;
      const float value = message.kind == kPitch ? static_cast<float>(message.value + 8192) / 16383.0f
                                                 : static_cast<float>(message.value) / 127.0f;
      changes.set(found->second, value);
      return;
    }
    Event event{};
    event.sampleOffset = offset;
    const float amount = static_cast<float>(message.value) / 127.0f;
    if (message.kind == kNoteOn) {
      event.type = Event::kNoteOnEvent;
      event.noteOn.channel = message.channel;
      event.noteOn.pitch = message.data;
      event.noteOn.velocity = amount;
      event.noteOn.noteId = -1;
    } else if (message.kind == kNoteOff) {
      event.type = Event::kNoteOffEvent;
      event.noteOff.channel = message.channel;
      event.noteOff.pitch = message.data;
      event.noteOff.velocity = amount;
      event.noteOff.noteId = -1;
    } else if (message.kind == kPolyPressure) {
      event.type = Event::kPolyPressureEvent;
      event.polyPressure.channel = message.channel;
      event.polyPressure.pitch = message.data;
      event.polyPressure.pressure = amount;
      event.polyPressure.noteId = -1;
    } else if (message.kind == kProgram) {
      event.type = Event::kLegacyMIDICCOutEvent;
      event.midiCCOut.controlNumber = kCtrlProgramChange;
      event.midiCCOut.channel = static_cast<int8>(message.channel);
      event.midiCCOut.value = static_cast<int8>(message.data);
    } else if (message.kind == kSysex) {
      event.type = Event::kDataEvent;
      event.data.type = DataEvent::kMidiSysEx;
      event.data.size = static_cast<uint32>(message.bytes.size());
      event.data.bytes = message.bytes.data();
    } else {
      return;
    }
    events.events.push_back(event);
  }

  static float peak(const std::vector<float>& a, const std::vector<float>& b) {
    float found = 0;
    for (size_t i = 0; i < a.size(); ++i) found = std::max(found, std::max(std::fabs(a[i]), std::fabs(b[i])));
    return found;
  }

  void warm_up() {
    cycle();
    prepare(kWarmBlock, kWarmRate);
    std::vector<float> left(kWarmBlock, 0.f), right(kWarmBlock, 0.f);
    auto run = [&](const std::vector<MidiIn>& midi_in) {
      std::fill(left.begin(), left.end(), 0.f);
      std::fill(right.begin(), right.end(), 0.f);
      process(left.data(), right.data(), kWarmBlock, midi_in);
      return peak(left, right);
    };
    const float floor = run({});
    MidiIn note;
    note.kind = kNoteOn;
    note.data = 60;
    note.value = 127;
    const auto start = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < kWarmSeconds)
      if (run({note}) > 5.0f * floor) break;
    run({});
    cycle();
    release();
  }

  void classify() {
    std::vector<float> left(kProbeBlock), right(kProbeBlock);
    uint32 seed = 0x50415721u;
    auto noise = [&seed]() {
      seed = seed * 1664525u + 1013904223u;
      return static_cast<float>(seed >> 8) / 8388608.0f - 1.0f;
    };
    auto run = [&](int blocks, bool loud) {
      if (prepared) deactivate();
      prepare(kProbeBlock, kWarmRate);
      float found = 0;
      for (int i = 0; i < blocks; ++i) {
        for (int32 k = 0; k < kProbeBlock; ++k) {
          left[static_cast<size_t>(k)] = loud ? noise() : 0.f;
          right[static_cast<size_t>(k)] = loud ? noise() : 0.f;
        }
        process(left.data(), right.data(), kProbeBlock, {});
        found = std::max(found, peak(left, right));
      }
      return found;
    };
    const float floor = run(5, false);
    run(5, true);
    persists = run(1, false) > 5.0f * floor;
    cycle();
    name_held_values();
    release();
  }

  void state(std::vector<char>& comp, bool& has_control, std::vector<char>& control) {
    MemoryStream first, second;
    if (component->getState(&first) != kResultOk) throw Failure(info.name + " would not give its state");
    has_control = controller->getState(&second) == kResultOk;
    comp = std::move(first.data);
    control = std::move(second.data);
  }

  void restore(const std::vector<char>& comp, bool has_control, const std::vector<char>& control) {
    MemoryStream first(comp), again(comp), second(control);
    if (component->setState(&first) != kResultOk) throw Failure(info.name + " refused its saved sound");
    controller->setComponentState(&again);
    if (has_control) controller->setState(&second);
    for (auto& entry : pending)  // a value set before this sound must not undo it
      entry.second = values[entry.first] = static_cast<float>(controller->getParamNormalized(params[entry.first].id));
  }

  void read_values() {
    for (size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(controller->getParamNormalized(params[i].id));
  }

  // Silent blocks at rest: a plug-in takes a restored sound over only while it processes, and some load
  // one on a thread of their own, which needs wall-clock time and, on Windows, delivered messages.
  void settle(double seconds) {
    if (prepared) release();
    prepare(kSettleBlock, kSongRate);
    std::vector<float> left(kSettleBlock), right(kSettleBlock);
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
      std::fill(left.begin(), left.end(), 0.f);
      std::fill(right.begin(), right.end(), 0.f);
      playing = false;
      process(left.data(), right.data(), kSettleBlock, {});
      if (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() >= seconds) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      pump();
    }
    release();
  }

  // The state and then the knobs as this sound has them.
  void adopt(const std::vector<char>& comp, bool has_control, const std::vector<char>& control) {
    restore(comp, has_control, control);
    pending.clear();  // restore() queued what the knobs showed before the plug-in had taken the sound over
    settle(song.load_wait);
    pending.clear();
    read_values();
    asked.clear();
  }

  // A new instance with the same sound and knobs, for a second print from one process.
  void restart() {
    std::vector<char> comp, control;
    bool has_control = false;
    state(comp, has_control, control);
    const std::vector<float> keep = values;
    const std::set<size_t> kept = asked;
    if (prepared) release();
    destroy();
    create();
    adopt(comp, has_control, control);
    if (keep.size() == values.size())
      for (size_t i : kept) {
        set(i, keep[i]);
        asked.insert(i);
      }
    used = false;
  }

  // Waits until the instrument can sound the first note it is about to play, which is how a sample
  // player's loading shows, then releases it and waits for silence, so that none of it is printed.
  void ready(const std::vector<MidiIn>& midi_in) {
    const auto first = std::find_if(midi_in.begin(), midi_in.end(), [](const MidiIn& one) { return one.kind == kNoteOn; });
    if (first == midi_in.end()) return;
    std::vector<float> left(static_cast<size_t>(block)), right(static_cast<size_t>(block));
    auto run = [&](const std::vector<MidiIn>& events_in) {
      std::fill(left.begin(), left.end(), 0.f);
      std::fill(right.begin(), right.end(), 0.f);
      process(left.data(), right.data(), block, events_in);
      return peak(left, right);
    };
    MidiIn note = *first;
    note.at = 0;
    playing = true;
    const auto start = std::chrono::steady_clock::now();
    bool sounded = run({note}) > kSilent;
    while (!sounded && std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < kReadySeconds) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      pump();
      sounded = run({}) > kSilent;
    }
    note.kind = kNoteOff;
    MidiIn sound_off, notes_off;
    sound_off.kind = notes_off.kind = kControl;
    sound_off.channel = notes_off.channel = note.channel;
    sound_off.data = kAllSoundOff;
    notes_off.data = kAllNotesOff;
    run({note, notes_off, sound_off});
    const int64 limit = static_cast<int64>(kRingSeconds * rate), enough = static_cast<int64>(kQuietSeconds * rate);
    for (int64 done = 0, quiet = 0; done < limit && quiet < enough; done += block)
      quiet = run({}) > kSilent ? 0 : quiet + block;
  }

  // One silent block, so that knobs that change the delay or the sound are in place, then a clean start.
  void prime() {
    std::vector<float> left(static_cast<size_t>(block)), right(static_cast<size_t>(block));
    playing = false;
    process(left.data(), right.data(), block, {});
  }

  // A plug-in must never be handed more samples at once than it was set up for.
  void fit(int32 size, double sample_rate) {
    if (sample_rate == rate && size <= block) return;
    release();
    prepare(size, sample_rate);
  }

  void begin(int32 size, double sample_rate, int64 start, const std::vector<MidiIn>& midi_in) {
    if (used) restart();
    if (prepared) release();
    prepare(size, sample_rate);
    playhead = start;
    prime();
    if (instrument) ready(midi_in);
    cycle();
    playhead = start;
    processed = 0;
  }

  // Processes `input` (planar, may be empty for an instrument) and with `flush` as much silence after it
  // as the plug-in's delay, which the caller cuts from the front. Returns planar audio and its length.
  std::vector<float> play(const std::vector<float>& input, int64 frames, int32 size, bool flush,
                          const std::vector<MidiIn>& midi_in) {
    std::vector<float> left(input.begin(), input.begin() + (input.empty() ? 0 : frames));
    std::vector<float> right(input.begin() + (input.empty() ? 0 : frames), input.end());
    int64 done = 0, total = frames;
    size_t next = 0;
    playing = true;
    used = true;
    while (done < total) {
      const int32 count = static_cast<int32>(std::min<int64>(size, total - done));
      if (static_cast<int64>(left.size()) < done + count) {
        left.resize(static_cast<size_t>(done + count), 0.f);
        right.resize(static_cast<size_t>(done + count), 0.f);
      }
      std::vector<MidiIn> here;
      for (; next < midi_in.size() && midi_in[next].at < done + count; ++next) {
        here.push_back(midi_in[next]);
        here.back().at -= done;
      }
      process(left.data() + done, right.data() + done, count, here);
      done += count;
      if (flush) total = std::max<int64>(done, frames + latency);
    }
    left.resize(static_cast<size_t>(done), 0.f);
    left.insert(left.end(), right.begin(), right.begin() + done);
    return left;
  }

  void reload() {
    const bool was_prepared = prepared;
    const double old_rate = rate;
    const int32 old_block = block;
    release();
    std::vector<char> comp, control;
    bool has_control = false;
    state(comp, has_control, control);
    const std::vector<float> keep = values;
    release();
    destroy();
    create();
    restore(comp, has_control, control);
    for (size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(controller->getParamNormalized(params[i].id));
    if (keep.size() == values.size())
      for (int pass = 0; pass < 2; ++pass)
        for (size_t i = 0; i < keep.size(); ++i) set(i, keep[i]);
    if (was_prepared) {
      release();
      prepare(old_block, old_rate);
    }
    if (instrument) warm_up();
    if (instrument && !was_prepared) release();
  }

  std::vector<float> render(int64 frames, double sample_rate, int32 size, bool reset, std::vector<MidiIn>& midi_in) {
    if (reset) reload();
    if (!prepared || sample_rate != rate || size > block) prepare(size, sample_rate);
    std::vector<float> out(static_cast<size_t>(frames) * kStereo, 0.f);
    size_t next = 0;
    for (int64 start = 0; start < frames; start += size) {
      const int32 count = static_cast<int32>(std::min<int64>(size, frames - start));
      std::vector<MidiIn> here;
      for (; next < midi_in.size() && midi_in[next].at < start + count; ++next) {
        here.push_back(midi_in[next]);
        here.back().at -= start;
      }
      process(out.data() + start, out.data() + frames + start, count, here);
    }
    return out;
  }

  std::vector<float> effect(const std::vector<float>& input, int64 frames, double sample_rate, int32 buffer, bool reset) {
    if (frames == 0) return {};
    const int32 size = static_cast<int32>(std::min<int64>(buffer, frames));
    if (reset) {
      const bool was_prepared = prepared;
      if (persists) reload();
      cycle();
      release();
      if (!was_prepared) release();
    }
    if (!prepared || sample_rate != rate || size > block) prepare(size, sample_rate);
    const int64 late = reset ? static_cast<int64>(latency) : 0;
    const int64 total = frames + late;
    std::vector<float> left(static_cast<size_t>(total), 0.f), right(static_cast<size_t>(total), 0.f);
    std::memcpy(left.data(), input.data(), static_cast<size_t>(frames) * sizeof(float));
    std::memcpy(right.data(), input.data() + frames, static_cast<size_t>(frames) * sizeof(float));
    for (int64 start = 0; start < total; start += size) {
      const int32 count = static_cast<int32>(std::min<int64>(size, total - start));
      process(left.data() + start, right.data() + start, count, {});
    }
    std::vector<float> out(static_cast<size_t>(frames) * kStereo);
    std::memcpy(out.data(), left.data() + late, static_cast<size_t>(frames) * sizeof(float));
    std::memcpy(out.data() + frames, right.data() + late, static_cast<size_t>(frames) * sizeof(float));
    return out;
  }
};

#ifdef _WIN32
class Frame : public IPlugFrame {
 public:
  PAW_STATIC_REFCOUNT
  HWND window = nullptr;
  virtual ~Frame() = default;
  tresult PLUGIN_API queryInterface(const TUID iid, void** obj) override {
    PAW_QUERY(IPlugFrame)
    PAW_QUERY_BASE(IPlugFrame)
  }
  tresult PLUGIN_API resizeView(IPlugView* view, ViewRect* size) override {
    if (!window || !view || !size) return kInvalidArgument;
    RECT box{0, 0, size->getWidth(), size->getHeight()};
    AdjustWindowRectEx(&box, static_cast<DWORD>(GetWindowLongW(window, GWL_STYLE)), FALSE, 0);
    SetWindowPos(window, nullptr, 0, 0, box.right - box.left, box.bottom - box.top, SWP_NOMOVE | SWP_NOZORDER);
    view->onSize(size);
    return kResultOk;
  }
};

void pump() {
  MSG message;
  while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
    TranslateMessage(&message);
    DispatchMessageW(&message);
  }
}

LRESULT CALLBACK window_messages(HWND window, UINT message, WPARAM wide, LPARAM param) {
  if (message == WM_CLOSE) {
    SetWindowLongPtrW(window, GWLP_USERDATA, 1);
    return 0;
  }
  return DefWindowProcW(window, message, wide, param);
}

void show_editor(Instance& plugin) {
  IPlugView* view = plugin.controller->createView(ViewType::kEditor);
  if (!view || view->isPlatformTypeSupported(kPlatformTypeHWND) != kResultOk) throw Failure(plugin.info.name + " has no window");
  WNDCLASSW kind{};
  kind.lpfnWndProc = window_messages;
  kind.hInstance = GetModuleHandleW(nullptr);
  kind.lpszClassName = L"PawMusicPlugin";
  kind.hCursor = LoadCursorW(nullptr, reinterpret_cast<LPCWSTR>(IDC_ARROW));
  RegisterClassW(&kind);
  ViewRect size;
  if (view->getSize(&size) != kResultOk) size = ViewRect(0, 0, 640, 480);
  const DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | (view->canResize() == kResultTrue ? WS_THICKFRAME : 0);
  RECT box{0, 0, size.getWidth(), size.getHeight()};
  AdjustWindowRectEx(&box, style, FALSE, 0);
  const std::u16string title = utf16(plugin.info.name);
  HWND window = CreateWindowExW(0, kind.lpszClassName, reinterpret_cast<const wchar_t*>(title.c_str()), style, CW_USEDEFAULT,
                                CW_USEDEFAULT, box.right - box.left, box.bottom - box.top, nullptr, nullptr, kind.hInstance, nullptr);
  if (!window) throw Failure("Windows could not open a window for the plug-in");
  Frame frame;
  frame.window = window;
  view->setFrame(&frame);
  if (view->attached(window, kPlatformTypeHWND) != kResultOk) throw Failure(plugin.info.name + " would not open its window");
  ShowWindow(window, SW_SHOW);
  SetForegroundWindow(window);
  MSG message;
  while (!GetWindowLongPtrW(window, GWLP_USERDATA) && GetMessageW(&message, nullptr, 0, 0) > 0) {
    TranslateMessage(&message);
    DispatchMessageW(&message);
  }
  view->removed();
  view->setFrame(nullptr);
  view->release();
  DestroyWindow(window);
}
#else
void pump() {}
void show_editor(Instance&) { throw Failure("Plug-in windows are only supported on Windows"); }
#endif

struct Reader {
  const std::vector<char>& data;
  size_t at = 0;
  const char* take(size_t size) {
    if (size > data.size() - at) throw Failure("Damaged request");
    const char* here = data.data() + at;
    at += size;
    return here;
  }
  template <class T>
  T value() {
    T out;
    std::memcpy(&out, take(sizeof(T)), sizeof(T));
    return out;
  }
  std::string text() {
    const uint32 size = value<uint32>();
    const char* first = take(size);
    return std::string(first, first + size);
  }
  std::vector<char> bytes() {
    const uint32 size = value<uint32>();
    const char* first = take(size);
    return std::vector<char>(first, first + size);
  }
};

struct Writer {
  std::vector<char> data;
  void raw(const void* from, size_t size) {
    const char* first = static_cast<const char*>(from);
    data.insert(data.end(), first, first + size);
  }
  template <class T>
  void value(T v) {
    raw(&v, sizeof(T));
  }
  void text(const std::string& s) {
    value<uint32>(static_cast<uint32>(s.size()));
    raw(s.data(), s.size());
  }
  void bytes(const std::vector<char>& b) {
    value<uint32>(static_cast<uint32>(b.size()));
    raw(b.data(), b.size());
  }
};

enum { kLoad = 1, kParams, kTexts, kParse, kGet, kSet, kGetState, kSetState, kRender, kEffect, kEditor, kText, kQuit, kSong };

size_t checked_index(const Instance& plugin, uint32 index) {
  if (index >= plugin.params.size()) throw Failure("No such parameter");
  return index;
}

// A print's reply: the delay, how many frames follow, then both channels.
void reply_audio(const Instance& plugin, const std::vector<float>& audio, Writer& out) {
  out.value<uint32>(plugin.latency);
  if (plugin.song.timed) out.value<uint32>(static_cast<uint32>(audio.size() / kStereo));
  out.raw(audio.data(), audio.size() * sizeof(float));
}

void handle(Instance& plugin, int operation, Reader& in, Writer& out) {
  if (operation == kSong) {
    Song& song = plugin.song;
    song.tempo = in.value<double>();
    song.numerator = in.value<int32>();
    song.denominator = in.value<int32>();
    song.looping = in.value<uint8>() != 0;
    song.loop_start = in.value<double>();
    song.loop_end = in.value<double>();
    song.load_wait = in.value<double>();
    if (!(song.tempo > 0) || song.numerator < 1 || song.denominator < 1) throw Failure("Bad tempo or time signature");
    song.timed = true;
    return;
  }
  if (operation == kLoad) {
    const std::string path = in.text(), name = in.text();
    plugin.load(path, name);
    out.text(plugin.info.name);
    out.text(plugin.info.vendor);
    out.text(plugin.info.version);
    out.text(class_id_text(plugin.info.cid));
    out.value<uint8>(plugin.instrument ? 1 : 0);
    out.value<uint32>(plugin.latency);
    for (BusDirection direction : {kInput, kOutput})
      out.value<uint32>(static_cast<uint32>(std::max<int32>(0, plugin.component->getBusCount(kAudio, direction))));
    return;
  }
  if (!plugin.controller) throw Failure("No plug-in is loaded");
  switch (operation) {
    case kParams:
      out.value<uint32>(static_cast<uint32>(plugin.params.size()));
      for (const Param& one : plugin.params) {
        out.text(one.title);
        out.text(one.units);
        out.value<int32>(one.steps);
        out.value<int32>(one.flags);
        out.value<uint32>(one.id);
      }
      return;
    case kTexts: {
      const size_t index = checked_index(plugin, in.value<uint32>());
      const auto held = plugin.held_texts.find(index);
      for (int step = 0; step <= kTextSteps; ++step)
        out.text(held != plugin.held_texts.end() ? held->second[static_cast<size_t>(step)]
                                                 : plugin.text_at(index, Instance::position(step)));
      return;
    }
    case kText: {
      const ParamID id = plugin.params[checked_index(plugin, in.value<uint32>())].id;
      String128 text = {};
      if (plugin.controller->getParamStringByValue(id, in.value<float>(), text) != kResultOk) text[0] = 0;
      out.text(utf8(text));
      return;
    }
    case kParse: {
      const ParamID id = plugin.params[checked_index(plugin, in.value<uint32>())].id;
      std::u16string wanted = utf16(in.text());
      wanted.resize(std::min<size_t>(wanted.size(), 127));
      String128 text = {};
      std::memcpy(text, wanted.data(), wanted.size() * sizeof(char16_t));
      ParamValue value = 0;
      const bool ok = plugin.controller->getParamValueByString(id, text, value) == kResultOk;
      out.value<uint8>(ok ? 1 : 0);
      out.value<double>(value);
      return;
    }
    case kGet:
      out.value<float>(plugin.values[checked_index(plugin, in.value<uint32>())]);
      return;
    case kSet: {
      const size_t index = checked_index(plugin, in.value<uint32>());
      plugin.set_by_song(index, in.value<float>());
      out.value<float>(plugin.values[index]);
      return;
    }
    case kGetState: {
      // A knob reaches the processor, and so the saved state, only with an audio block.
      if (plugin.song.timed && !plugin.pending.empty()) plugin.settle(0);
      std::vector<char> comp, control;
      bool has_control = false;
      plugin.state(comp, has_control, control);
      out.bytes(comp);
      out.bytes(control);
      return;
    }
    case kSetState: {
      const std::vector<char> comp = in.bytes();
      const bool has_control = in.value<uint8>() != 0;
      if (plugin.song.timed)
        plugin.adopt(comp, has_control, in.bytes());
      else
        plugin.restore(comp, has_control, in.bytes());
      return;
    }
    case kRender: {
      const uint32 frames = in.value<uint32>();
      const double rate = in.value<double>();
      const uint32 size = in.value<uint32>();
      const bool reset = in.value<uint8>() != 0;
      const int64 start = plugin.song.timed ? in.value<int64>() : 0;
      const uint32 count = in.value<uint32>();
      std::vector<MidiIn> midi_in(count);
      for (MidiIn& message : midi_in) {
        message.at = in.value<int64>();
        message.kind = in.value<uint8>();
        message.channel = in.value<uint8>();
        message.data = in.value<uint8>();
        message.value = in.value<int32>();
        const std::vector<char> extra = in.bytes();
        message.bytes.assign(extra.begin(), extra.end());
      }
      if (!plugin.instrument) throw Failure(plugin.info.name + " is an effect, not an instrument");
      if (size == 0 || size > (1u << 20)) throw Failure("Block size out of range");
      if (!plugin.song.timed) {
        reply_audio(plugin, plugin.render(frames, rate, static_cast<int32>(size), reset, midi_in), out);
        return;
      }
      if (reset || !plugin.prepared)
        plugin.begin(static_cast<int32>(size), rate, start, midi_in);
      else
        plugin.fit(static_cast<int32>(size), rate);
      reply_audio(plugin, plugin.play({}, frames, static_cast<int32>(size), true, midi_in), out);
      return;
    }
    case kEffect: {
      const uint32 frames = in.value<uint32>();
      const double rate = in.value<double>();
      const uint32 size = in.value<uint32>();
      const bool reset = in.value<uint8>() != 0;
      const int64 start = plugin.song.timed ? in.value<int64>() : 0;
      const bool flush = plugin.song.timed && in.value<uint8>() != 0;
      std::vector<float> input(static_cast<size_t>(frames) * kStereo);
      std::memcpy(input.data(), in.take(input.size() * sizeof(float)), input.size() * sizeof(float));
      if (plugin.instrument) throw Failure(plugin.info.name + " is an instrument, not an effect");
      if (size == 0 || size > (1u << 20)) throw Failure("Block size out of range");
      if (!plugin.song.timed) {
        reply_audio(plugin, plugin.effect(input, frames, rate, static_cast<int32>(size), reset), out);
        return;
      }
      if (reset || !plugin.prepared)
        plugin.begin(static_cast<int32>(size), rate, start, {});
      else
        plugin.fit(static_cast<int32>(size), rate);
      plugin.playhead = start;
      reply_audio(plugin, plugin.play(input, frames, static_cast<int32>(size), flush, {}), out);
      return;
    }
    case kEditor:
      show_editor(plugin);
      return;
    default:
      throw Failure("Unknown request");
  }
}

bool read_exact(FILE* from, void* into, size_t size) {
  return size == 0 || std::fread(into, 1, size, from) == size;
}

}  // namespace

int main() {
#ifdef _WIN32
  SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
  OleInitialize(nullptr);
  _setmode(0, _O_BINARY);
  const int channel = _dup(1);
  _setmode(channel, _O_BINARY);
  _dup2(2, 1);
  SetStdHandle(STD_OUTPUT_HANDLE, GetStdHandle(STD_ERROR_HANDLE));
  FILE* replies = _fdopen(channel, "wb");
#else
  const int channel = dup(1);
  dup2(2, 1);
  FILE* replies = fdopen(channel, "wb");
#endif
  if (!replies) return 2;
  Instance* plugin = new Instance;
  for (;;) {
    uint32 size = 0;
    if (!read_exact(stdin, &size, sizeof size) || size < 1 || size > (1u << 30)) break;
    std::vector<char> request(size);
    if (!read_exact(stdin, request.data(), size)) break;
    pump();
    const int operation = static_cast<unsigned char>(request[0]);
    Reader in{request, 1};
    Writer out;
    uint8 status = 0;
    try {
      if (operation != kQuit) handle(*plugin, operation, in, out);
    } catch (const std::exception& error) {
      status = 1;
      out.data.clear();
      out.text(error.what());
    }
    std::fflush(stdout);
    const uint32 length = static_cast<uint32>(out.data.size() + 1);
    std::fwrite(&length, sizeof length, 1, replies);
    std::fwrite(&status, 1, 1, replies);
    if (!out.data.empty()) std::fwrite(out.data.data(), 1, out.data.size(), replies);
    std::fflush(replies);
    if (operation == kQuit) break;
  }
  if (plugin->component) {
    plugin->deactivate();
    plugin->destroy();
  }
  std::fflush(nullptr);
  std::_Exit(0);
}
