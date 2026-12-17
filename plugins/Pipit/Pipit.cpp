// Pipit: one continuous air stream. A finger change retunes the sounding
// column, never restarts a sample. Both tables are made analytically in bank.py.
#include "DistrhoPlugin.hpp"
#include "paw.hpp"
extern "C" const float _binary_pipit_bin_start[];
namespace {
using namespace paw;
enum { LEVEL, AIR, VIBRATO, ATTACK, RELEASE, GLIDE, EDGE, DUCT, PARAMS };
float mix(float a, float b, float t) { return a + (b-a)*t; }
float cycle(int key, int duct, float pressure, float phase) {
  const float* t = _binary_pipit_bin_start + (duct*37 + key-60)*4096;
  const int i = int(phase) & 2047, j = (i+1)&2047;
  const float f = phase-std::floor(phase);
  return mix(mix(t[i],t[j],f),mix(t[i+2048],t[j+2048],f),pressure);
}
struct Column {
  int note=-1, held[8]={}, count=0;
  float vel[128]={}, key=69, target=69, env=0, amp=0, phase=0, age=0;
  float express=1, breath=1, bend=0, mod=0, lfo=0, tongue=0, finger=0;
  bool gate=false;
  Rand rnd;
  Pole slow, flutter, smooth, wheelPos, velocity, jet, jet2, colour, body;
  Svf wind, mouth;
  void sound(int n, bool linked) {
    note=n; target=float(n);
    if (!linked) {
      age=0; tongue=1; finger=0;
      if (env<.025f) key=target;
    } else finger=1;
    gate=true;
  }
  void on(int n, int v) {
    if (n<60 || n>96) return;
    drop(n);
    if (count==8) drop(held[0]);
    vel[n]=dbamp(-14*(1-v/127.f));
    held[count++]=n;
    sound(n,gate);
  }
  void off(int n) {
    drop(n);
    if (n!=note) return;
    if (count) sound(held[count-1],true); else gate=false;
  }
  void drop(int n) {
    for (int i = 0; i < count; i++)
      if (held[i] == n) { for (int k = i; k < count - 1; k++) held[k] = held[k + 1]; count--; break; }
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

};
}
START_NAMESPACE_DISTRHO
class Pipit final : public Plugin {
  Column c;
  float par[PARAMS]={.7f,.45f,.13f,.15f,.16f,.3f,.6f,0};
 public:
  Pipit() : Plugin(PARAMS,0,0) {}
  const char* getLabel() const override { return "Pipit"; }
  const char* getMaker() const override { return "PawMusic"; }
  const char* getLicense() const override { return "Local use; DPF ISC"; }
  uint32_t getVersion() const override { return d_version(1,0,0); }
  void initParameter(uint32_t i, Parameter& p) override {
    static const char* names[]={"Level","Air","Vibrato","Attack","Release","Glide","Edge","Duct"};
    static const char* syms[]={"level","air","vibrato","attack","release","glide","edge","duct"};
    p.name=names[i]; p.symbol=syms[i]; p.hints=kParameterIsAutomatable;
    p.ranges.min=0; p.ranges.max=1; p.ranges.def=par[i];
  }
  float getParameterValue(uint32_t i) const override { return par[i]; }
  void setParameterValue(uint32_t i,float a) override { if(i<PARAMS) par[i]=unit(a); }
  void activate() override { c=Column{}; }
  void run(const float**,float** out,uint32_t frames,const MidiEvent* ev,uint32_t num) override {
    const float sr=float(getSampleRate()),dt=1/sr;
    const float up=1-std::exp(-dt/(.005f+.054f*par[ATTACK]));
    const float down=std::exp(-dt/(.009f+.10f*par[RELEASE]));
    const float slide=1-std::exp(-dt/(.001f+.024f*par[GLIDE]));
    const float ks=pole(2.4f,sr), kf=pole(24,sr), kb=pole(10,sr), kw=pole(70,sr);
    const float kn=pole(5300,sr), kcol=pole(32,sr);
    c.wind.set(1820,.81f,sr);
    uint32_t j=0;
    for(uint32_t i=0;i<frames;++i) {
      while(j<num && ev[j].frame<=i) c.handle(ev[j++]);
      float bend=c.wheelPos.run(c.bend,kw), pressure=c.smooth.run(c.express*c.breath,kb);
      if (!c.gate && c.env<.00001f) { c.env=0; out[0][i]=out[1][i]=0; continue; }
      if (c.gate) c.env+=(1-c.env)*up; else c.env*=down;
      c.age+=dt;
      c.key=mix(c.key,c.target,slide);
      const float dyn=pressure*c.velocity.run(c.vel[c.note],kw);
      const float drift=c.slow.run(c.rnd.next(),ks)*100, trem=c.flutter.run(c.rnd.next(),kf)*38;
      c.lfo+=2*PI*(5.34f+.21f*drift)*dt;
      if(c.lfo>2*PI) c.lfo-=2*PI;
      float vib=(.38f*par[VIBRATO]+.52f*c.mod)*ease((c.age-.12f)/.34f)*std::sin(c.lfo);
      float hz=440*semis(c.key-69+bend+vib+.028f*drift+.014f*trem-.19f*c.tongue-.15f*(1-c.env));
      c.phase+=2048*std::min(.4f,hz*dt);
      if(c.phase>=2048) c.phase-=2048;
      // The changing embouchure tilts the spectrum independently of amplitude.
      float push=c.colour.run(unit(par[EDGE]-.36f+dyn+.084f*drift+.058f*trem+.13f*c.tongue+vib),kcol);
      const int a=std::clamp(int(c.key),60,96), b=std::min(96,a+1);
      const float duct=c.body.run(par[DUCT],kw);
      float tone[2];
      for(int k=0;k<2;k++) tone[k]=mix(cycle(a,k,push,c.phase),cycle(b,k,push,c.phase),c.key-a);
      // Turbulence carries both a broad edge hiss and a pitched mouth resonance.
      if ((i&15)==0 || i==0) c.mouth.set(hz*(2.85f+.6f*duct),3.7f,sr);
      float noise=c.jet2.run(c.jet.run(c.rnd.next(),kn),kn);
      float hiss=c.wind.high(noise), rustle=c.mouth.band(noise);
      float air=(.57f*hiss+.28f*rustle)*(1+.31f*tone[0])*(1+2.5f*c.tongue+.62f*c.finger);
      float y=mix(tone[0],tone[1],duct)*(1+.021f*drift+.016f*trem+.34f*vib-.078f*c.finger);
      float g=.44f*par[LEVEL]*c.env*(dyn*y+par[AIR]*std::sqrt(dyn)*air);
      out[0][i]=out[1][i]=g;
      c.tongue*=1-std::min(.9f,dt*34); c.finger*=1-std::min(.9f,dt*62);
    }
  }
};
Plugin* createPlugin() { return new Pipit(); }
END_NAMESPACE_DISTRHO
