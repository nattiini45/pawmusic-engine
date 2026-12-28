// Host-side VST3 objects for PawMusic's plug-in host: streams, messages, parameter changes,
// event lists and the callbacks a plug-in expects. Own code, MIT, against Steinberg's MIT interfaces.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "pluginterfaces/base/funknown.h"
#include "pluginterfaces/base/ibstream.h"
#include "pluginterfaces/base/ipluginbase.h"
#include "pluginterfaces/gui/iplugview.h"
#include "pluginterfaces/vst/ivstattributes.h"
#include "pluginterfaces/vst/ivstaudioprocessor.h"
#include "pluginterfaces/vst/ivstcomponent.h"
#include "pluginterfaces/vst/ivsteditcontroller.h"
#include "pluginterfaces/vst/ivstevents.h"
#include "pluginterfaces/vst/ivsthostapplication.h"
#include "pluginterfaces/vst/ivstmessage.h"
#include "pluginterfaces/vst/ivstmidicontrollers.h"
#include "pluginterfaces/vst/ivstparameterchanges.h"
#include "pluginterfaces/vst/ivstpluginterfacesupport.h"
#include "pluginterfaces/vst/ivstprocesscontext.h"
#include "pluginterfaces/vst/vstspeaker.h"

namespace paw {

using namespace Steinberg;
using namespace Steinberg::Vst;

inline bool same(const TUID a, const TUID b) { return FUnknownPrivate::iidEqual(a, b); }

#define PAW_STATIC_REFCOUNT                              \
  uint32 PLUGIN_API addRef() override { return 1000; }   \
  uint32 PLUGIN_API release() override { return 1000; }

#define PAW_COUNTED_REFCOUNT                             \
  uint32 refs = 1;                                       \
  uint32 PLUGIN_API addRef() override { return ++refs; } \
  uint32 PLUGIN_API release() override {                 \
    const uint32 left = --refs;                          \
    if (!left) delete this;                              \
    return left;                                         \
  }

#define PAW_QUERY(Interface)                 \
  if (same(iid, Interface::iid)) {           \
    addRef();                                \
    *obj = static_cast<Interface*>(this);    \
    return kResultOk;                        \
  }

#define PAW_QUERY_BASE(Primary)                 \
  if (same(iid, FUnknown::iid)) {               \
    addRef();                                   \
    *obj = static_cast<Primary*>(this);         \
    return kResultOk;                           \
  }                                             \
  *obj = nullptr;                               \
  return kNoInterface;

class MemoryStream : public IBStream {
 public:
  PAW_STATIC_REFCOUNT
  std::vector<char> data;
  int64 at = 0;
  MemoryStream() = default;
  explicit MemoryStream(std::vector<char> bytes) : data(std::move(bytes)) {}
  virtual ~MemoryStream() = default;
  tresult PLUGIN_API queryInterface(const TUID iid, void** obj) override {
    PAW_QUERY(IBStream)
    PAW_QUERY_BASE(IBStream)
  }
  tresult PLUGIN_API read(void* buffer, int32 numBytes, int32* numBytesRead) override {
    const int64 left = std::max<int64>(0, static_cast<int64>(data.size()) - at);
    const int32 take = static_cast<int32>(std::min<int64>(std::max<int32>(0, numBytes), left));
    if (take > 0) std::memcpy(buffer, data.data() + at, static_cast<size_t>(take));
    at += take;
    if (numBytesRead) *numBytesRead = take;
    return kResultOk;
  }
  tresult PLUGIN_API write(void* buffer, int32 numBytes, int32* numBytesWritten) override {
    if (numBytes < 0 || at + numBytes > (int64(64) << 20)) return kResultFalse;
    if (at + numBytes > static_cast<int64>(data.size())) data.resize(static_cast<size_t>(at + numBytes));
    if (numBytes > 0) std::memcpy(data.data() + at, buffer, static_cast<size_t>(numBytes));
    at += numBytes;
    if (numBytesWritten) *numBytesWritten = numBytes;
    return kResultOk;
  }
  tresult PLUGIN_API seek(int64 pos, int32 mode, int64* result) override {
    int64 next = mode == kIBSeekSet ? pos : mode == kIBSeekCur ? at + pos : static_cast<int64>(data.size()) + pos;
    if (next < 0 || next > (int64(64) << 20)) return kResultFalse;
    at = next;
    if (result) *result = at;
    return kResultOk;
  }
  tresult PLUGIN_API tell(int64* pos) override {
    if (pos) *pos = at;
    return kResultOk;
  }
};

class AttributeList : public IAttributeList {
 public:
  PAW_COUNTED_REFCOUNT
  std::map<std::string, int64> ints;
  std::map<std::string, double> floats;
  std::map<std::string, std::u16string> strings;
  std::map<std::string, std::vector<char>> blobs;
  virtual ~AttributeList() = default;
  tresult PLUGIN_API queryInterface(const TUID iid, void** obj) override {
    PAW_QUERY(IAttributeList)
    PAW_QUERY_BASE(IAttributeList)
  }
  tresult PLUGIN_API setInt(AttrID id, int64 value) override {
    if (!id) return kInvalidArgument;
    ints[id] = value;
    return kResultOk;
  }
  tresult PLUGIN_API getInt(AttrID id, int64& value) override {
    const auto found = id ? ints.find(id) : ints.end();
    if (found == ints.end()) return kResultFalse;
    value = found->second;
    return kResultOk;
  }
  tresult PLUGIN_API setFloat(AttrID id, double value) override {
    if (!id) return kInvalidArgument;
    floats[id] = value;
    return kResultOk;
  }
  tresult PLUGIN_API getFloat(AttrID id, double& value) override {
    const auto found = id ? floats.find(id) : floats.end();
    if (found == floats.end()) return kResultFalse;
    value = found->second;
    return kResultOk;
  }
  tresult PLUGIN_API setString(AttrID id, const TChar* string) override {
    if (!id || !string) return kInvalidArgument;
    strings[id] = reinterpret_cast<const char16_t*>(string);
    return kResultOk;
  }
  tresult PLUGIN_API getString(AttrID id, TChar* string, uint32 sizeInBytes) override {
    const auto found = id ? strings.find(id) : strings.end();
    if (found == strings.end() || sizeInBytes < sizeof(TChar)) return kResultFalse;
    const size_t room = sizeInBytes / sizeof(TChar) - 1;
    const size_t count = std::min(room, found->second.size());
    std::memcpy(string, found->second.data(), count * sizeof(TChar));
    string[count] = 0;
    return kResultOk;
  }
  tresult PLUGIN_API setBinary(AttrID id, const void* bytes, uint32 size) override {
    if (!id || (!bytes && size)) return kInvalidArgument;
    const char* first = static_cast<const char*>(bytes);
    blobs[id].assign(first, first + size);
    return kResultOk;
  }
  tresult PLUGIN_API getBinary(AttrID id, const void*& bytes, uint32& size) override {
    const auto found = id ? blobs.find(id) : blobs.end();
    if (found == blobs.end()) return kResultFalse;
    bytes = found->second.data();
    size = static_cast<uint32>(found->second.size());
    return kResultOk;
  }
};

class Message : public IMessage {
 public:
  PAW_COUNTED_REFCOUNT
  std::string id;
  AttributeList* attributes = new AttributeList;
  virtual ~Message() { attributes->release(); }
  tresult PLUGIN_API queryInterface(const TUID iid, void** obj) override {
    PAW_QUERY(IMessage)
    PAW_QUERY_BASE(IMessage)
  }
  FIDString PLUGIN_API getMessageID() override { return id.c_str(); }
  void PLUGIN_API setMessageID(FIDString value) override { id = value ? value : ""; }
  IAttributeList* PLUGIN_API getAttributes() override { return attributes; }
};

class HostApplication : public IHostApplication, public IPlugInterfaceSupport {
 public:
  PAW_STATIC_REFCOUNT
  virtual ~HostApplication() = default;
  tresult PLUGIN_API queryInterface(const TUID iid, void** obj) override {
    PAW_QUERY(IHostApplication)
    PAW_QUERY(IPlugInterfaceSupport)
    PAW_QUERY_BASE(IHostApplication)
  }
  tresult PLUGIN_API getName(String128 name) override {
    const char16_t* text = u"PawMusic";
    size_t i = 0;
    for (; text[i]; ++i) name[i] = static_cast<TChar>(text[i]);
    name[i] = 0;
    return kResultOk;
  }
  tresult PLUGIN_API createInstance(TUID cid, TUID iid, void** obj) override {
    if (same(cid, IMessage::iid) && same(iid, IMessage::iid)) {
      *obj = static_cast<IMessage*>(new Message);
      return kResultOk;
    }
    if (same(cid, IAttributeList::iid) && same(iid, IAttributeList::iid)) {
      *obj = static_cast<IAttributeList*>(new AttributeList);
      return kResultOk;
    }
    *obj = nullptr;
    return kResultFalse;
  }
  tresult PLUGIN_API isPlugInterfaceSupported(const TUID iid) override {
    const bool known = same(iid, IComponent::iid) || same(iid, IAudioProcessor::iid) || same(iid, IEditController::iid) ||
                       same(iid, IConnectionPoint::iid) || same(iid, IMidiMapping::iid);
    return known ? kResultTrue : kResultFalse;
  }
};

class ParamQueue : public IParamValueQueue {
 public:
  PAW_STATIC_REFCOUNT
  ParamID id = 0;
  std::vector<std::pair<int32, ParamValue>> points;
  virtual ~ParamQueue() = default;
  tresult PLUGIN_API queryInterface(const TUID iid, void** obj) override {
    PAW_QUERY(IParamValueQueue)
    PAW_QUERY_BASE(IParamValueQueue)
  }
  ParamID PLUGIN_API getParameterId() override { return id; }
  int32 PLUGIN_API getPointCount() override { return static_cast<int32>(points.size()); }
  tresult PLUGIN_API getPoint(int32 index, int32& offset, ParamValue& value) override {
    if (index < 0 || index >= getPointCount()) return kResultFalse;
    offset = points[static_cast<size_t>(index)].first;
    value = points[static_cast<size_t>(index)].second;
    return kResultOk;
  }
  tresult PLUGIN_API addPoint(int32 offset, ParamValue value, int32& index) override {
    size_t at = 0;
    while (at < points.size() && points[at].first < offset) ++at;
    if (at < points.size() && points[at].first == offset) points[at].second = value;
    else points.insert(points.begin() + static_cast<std::ptrdiff_t>(at), {offset, value});
    index = static_cast<int32>(at);
    return kResultOk;
  }
};

class ParamChanges : public IParameterChanges {
 public:
  PAW_STATIC_REFCOUNT
  std::vector<ParamQueue*> queues;
  size_t used = 0;
  virtual ~ParamChanges() {
    for (ParamQueue* queue : queues) delete queue;
  }
  void clear() { used = 0; }
  void set(ParamID id, ParamValue value) {
    int32 index = 0, point = 0;
    if (IParamValueQueue* queue = addParameterData(id, index)) queue->addPoint(0, value, point);
  }
  tresult PLUGIN_API queryInterface(const TUID iid, void** obj) override {
    PAW_QUERY(IParameterChanges)
    PAW_QUERY_BASE(IParameterChanges)
  }
  int32 PLUGIN_API getParameterCount() override { return static_cast<int32>(used); }
  IParamValueQueue* PLUGIN_API getParameterData(int32 index) override {
    return index >= 0 && static_cast<size_t>(index) < used ? queues[static_cast<size_t>(index)] : nullptr;
  }
  IParamValueQueue* PLUGIN_API addParameterData(const ParamID& id, int32& index) override {
    for (size_t i = 0; i < used; ++i)
      if (queues[i]->id == id) {
        index = static_cast<int32>(i);
        return queues[i];
      }
    if (used == queues.size()) queues.push_back(new ParamQueue);
    ParamQueue* queue = queues[used];
    queue->id = id;
    queue->points.clear();
    index = static_cast<int32>(used++);
    return queue;
  }
};

class EventList : public IEventList {
 public:
  PAW_STATIC_REFCOUNT
  std::vector<Event> events;
  virtual ~EventList() = default;
  tresult PLUGIN_API queryInterface(const TUID iid, void** obj) override {
    PAW_QUERY(IEventList)
    PAW_QUERY_BASE(IEventList)
  }
  int32 PLUGIN_API getEventCount() override { return static_cast<int32>(events.size()); }
  tresult PLUGIN_API getEvent(int32 index, Event& event) override {
    if (index < 0 || index >= getEventCount()) return kResultFalse;
    event = events[static_cast<size_t>(index)];
    return kResultOk;
  }
  tresult PLUGIN_API addEvent(Event& event) override {
    events.push_back(event);
    return kResultOk;
  }
};

struct HandlerOwner {
  virtual void edited(ParamID id, ParamValue value) = 0;
  virtual void restarted(int32 flags) = 0;
  virtual ~HandlerOwner() = default;
};

class ComponentHandler : public IComponentHandler, public IComponentHandler2 {
 public:
  PAW_STATIC_REFCOUNT
  HandlerOwner* owner = nullptr;
  virtual ~ComponentHandler() = default;
  tresult PLUGIN_API queryInterface(const TUID iid, void** obj) override {
    PAW_QUERY(IComponentHandler)
    PAW_QUERY(IComponentHandler2)
    PAW_QUERY_BASE(IComponentHandler)
  }
  tresult PLUGIN_API beginEdit(ParamID) override { return kResultOk; }
  tresult PLUGIN_API performEdit(ParamID id, ParamValue value) override {
    if (owner) owner->edited(id, value);
    return kResultOk;
  }
  tresult PLUGIN_API endEdit(ParamID) override { return kResultOk; }
  tresult PLUGIN_API restartComponent(int32 flags) override {
    if (owner) owner->restarted(flags);
    return kResultOk;
  }
  tresult PLUGIN_API setDirty(TBool) override { return kResultOk; }
  tresult PLUGIN_API requestOpenEditor(FIDString) override { return kResultFalse; }
  tresult PLUGIN_API startGroupEdit() override { return kResultOk; }
  tresult PLUGIN_API finishGroupEdit() override { return kResultOk; }
};

}  // namespace paw
