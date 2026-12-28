// Copper: a one-player, monophonic guitar. Sample & filter credits in Licenses/.
#include "DistrhoPlugin.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
extern "C" const int16_t _binary_picks_bin_start[];
namespace {
struct Pick {int offset,size,key,soft;};
#include "bank.h"
constexpr float pi=3.14159265359f;
inline float sat(float x){return x/std::sqrt(1.f+x*x);}
inline float unit(float x){return std::max(0.f,std::min(1.f,x));}
inline float ramp(float x){x=unit(x);return x*x*(3-2*x);}
struct Voice {
 const Pick *pick=nullptr; double pos=0; int note=0;float t=0,vel=0,attack=0,release=0,rel=0,slide=0,speed=0,rate=0;
 void lift(float sec){if(pick && !release){release=sec;rel=0;}}
 float play(float dt,float bend,float feel){
  if(!pick)return 0;int j=int(pos); if(j>=pick->size-3){pick=nullptr;return 0;}
  float env=ramp(t/attack);if(release>0){rel+=dt;if(rel>=release){pick=nullptr;return 0;}env*=1-ramp(rel/release);}
  const float vib=ramp((t-.155f)/.22f)*(0.12f+0.12f*ramp((t-.37f)/.4f))*(.4f+.62f*std::sin((speed*t+.18f*std::sin(t*12))*2*pi));
  float offset=bend+feel*(vib+slide*(1-ramp(t/(.047f+.018f*std::abs(slide))))-.08f*ramp(rel/.07f));
  const int16_t *p=_binary_picks_bin_start+pick->offset+j;float f=float(pos-j);
  float a=p[-1],b=p[0],c=p[1],d=p[2];float q=b+.5f*f*(c-a+f*(2*a-5*b+4*c-d+f*(3*(b-c)+d-a)));
  pos+=rate*std::exp2(offset/12.f)*48000*dt;t+=dt;return q*(vel/32768.f)*env;
 }
};
struct Stage {float z=0;float lp(float x,float k){return z+=k*(x-z);}float hp(float x,float k){return x-lp(x,k);}};
struct Rig {
 Stage hp,pre,inter,post,aa1,aa2,aa3,tone,bass,dc,tail;
 float ring[128]={},env=0,prev=0,ic1=0,ic2=0,level=0,foot=.3f,delay[96000]={};int ptr=0,tap=0;
 float tapL=.47368421f,tapR=.31578947f; // seconds back of the two repeats
 float process(float x,float sr,float drive,float wah,float tread,float colour,float space,float *right){
  const float dt=1/sr; x=hp.hp(x,390*dt);
  // Attack-aware pedal sweep. Topology-preserving state-variable filter before the preamp.
  float ax=std::abs(x);env+=(ax-env)*std::min(.99f,(ax>env?105.f:7.f)*dt);
  foot+=(unit(.10f+tread*.64f+env*2.15f)-foot)*30*dt;
  float fc=360*std::exp2(2.42f*foot),g=std::tan(pi*fc*dt),k=.51f;
  float v1=(ic1+g*(x-ic2))/(1+g*(g+k)),v2=ic2+g*v1;ic1=2*v1-ic1;ic2=2*v2-ic2;
  float w=x*(1-.46f*wah)+wah*(.89f*v1+.12f*v2);
  // Low-cut boost, two asymmetric stages, supply sag and anti-alias rolloff, 4x internal clock.
  w=w*.60f+.62f*pre.hp(w,3000*dt);float wet=0;
  for(int j=1;j<=4;j++){
   float u=prev+(w-prev)*(.25f*j);float y=sat(u*(2.5f+24*drive)+.118f)-sat(.118f);
   y=inter.hp(y,165*dt);y=sat(y*(1.15f+3.1f*drive)/(1+.48f*level)-.071f)+sat(.071f);
   level+=dt*6*(std::abs(y)-level);y=post.hp(y,83*dt);float c=1-std::exp(-21500*dt);
   wet=aa3.lp(aa2.lp(aa1.lp(y,c),c),c);
  }
  prev=w;ring[ptr]=wet;float a=0;
  for(int i=0;i<128;i++)a+=cabinet[i]*ring[(ptr-i)&127];ptr=(ptr+1)&127;
  a=dc.hp(a,365*dt);a+=.18f*bass.lp(a,1300*dt);a=tone.lp(a,1-std::exp(-(15400+27600*colour)*dt));
  // Dark, asymmetric stereo repeats; the companion rack adds the long room.
  auto readTap=[&](float t){return delay[(tap+96000-std::min(95999,int(t*sr)))%96000];};
  float l=readTap(tapL),r=readTap(tapR);delay[tap]=tail.lp(a+.31f*l,1-std::exp(-14400*dt));tap=(tap+1)%96000;
  *right=.79f*sat(a+space*(.38f*r+.11f*l));return .79f*sat(a+space*(.46f*l+.07f*r));
 }
};
}
START_NAMESPACE_DISTRHO
class Copper final:public Plugin {
 // Echo: 0 the fixed repeat times; 1 dotted eighth and eighth, 2 quarter and dotted eighth of the host's tempo.
 enum {Drive,Wah,Pedal,Colour,Feel,Space,Direct,Output,Echo,Count};
 const float defaults[Count]={.52f,.42f,.42f,.52f,.83f,.34f,0,.68f,0};float par[Count];
 Voice v[6];int current=-1;unsigned seq[128]={};Rig rig;float bend=0,target=0;
 void note(int key,int vel){
  if(key<35||key>87)return;int prev=key;bool slur=false;
  if(current>=0&&v[current].pick){Voice& old=v[current];prev=old.note;slur=!old.release&&prev!=key&&std::abs(key-prev)<=5;old.lift(slur?.032f:.014f);if(old.release>.033f)old.release=std::max(old.rel+.008f,.025f);}
  int root=-1,best=999;const int soft=(vel<91||slur)?1:0;const Pick *opts[16];int count=0;
  for(const Pick& p:bank){int score=3*std::abs(key-p.key)+(soft!=p.soft?2:0);if(score<best){best=score;root=p.key;count=0;}if(score==best&&root==p.key&&count<16)opts[count++]=&p;}
  if(!count)return;unsigned rr=seq[root]++;const Pick *p=opts[rr%count];current=(current+1)%6;Voice& z=v[current];z=Voice{};z.note=key;z.pick=p;z.pos=slur?740:1;
  z.vel=(.21f+.85f*vel/127.f)*(slur?.87f:1.f);z.attack=slur?.019f:.00082f;
  z.slide=slur?(prev-key)*.71f:(vel>109?-.38f:-.045f);z.rate=std::exp2((key-p->key)/12.f);z.speed=4.64f+.13f*((key+3*rr)%8);
 }
 void event(const MidiEvent& e){if(e.size<3)return;int a=e.data[0]&240,b=e.data[1]&127,c=e.data[2]&127;
  if(a==144&&c)note(b,c);else if(a==128||a==144){if(current>=0&&v[current].note==b)v[current].lift(.067f);}
  else if(a==224)target=((b+c*128)-8192)/4096.f;
  else if(a==176&&(b==120||b==123))for(auto& x:v)x.lift(.01f);
 }
public:
 Copper():Plugin(Count,0,0){std::copy(defaults,defaults+Count,par);}
 const char*getLabel()const override{return "Copper";}
 const char*getMaker()const override{return "PawMusic";}
 const char*getLicense()const override{return "Local instrument; DI CC0; DPF ISC; cabinet MIT";}
 uint32_t getVersion()const override{return d_version(1,0,0);}
 void initParameter(uint32_t i,Parameter& p)override{
  const char*names[]={"Drive","Wah","Pedal","Colour","Feel","Space","Direct","Output","Echo"};const char*syms[]={"drive","wah","pedal","colour","feel","space","direct","output","echo"};p.name=names[i];p.symbol=syms[i];p.hints=kParameterIsAutomatable;p.ranges.min=0;p.ranges.max=1;p.ranges.def=defaults[i];
  if(i==Echo){p.ranges.max=2;p.hints|=kParameterIsInteger;}
 }
 float getParameterValue(uint32_t i)const override{return par[i];}
 void setParameterValue(uint32_t i,float x) override{if(i<Count)par[i]=i==Echo?std::max(0.f,std::min(2.f,std::round(x))):unit(x);}
 void activate()override{current=-1;for(auto& z:v)z=Voice{};std::fill(seq,seq+128,0);bend=target=0;rig=Rig{};}
 void run(const float**,float**out,uint32_t frames,const MidiEvent*ev,uint32_t num)override{
  const float sr=std::max(16000.f,float(getSampleRate())),dt=1/sr;uint32_t j=0;
  float tapL=.47368421f,tapR=.31578947f;
  if(par[Echo]>0){const TimePosition& tp=getTimePosition();if(tp.bbt.valid&&tp.bbt.beatsPerMinute>0){
   const float quarter=float(60.0/tp.bbt.beatsPerMinute),longer=par[Echo]>1?1.f:.75f;
   // The delay line holds two seconds.
   tapL=std::min(1.9f,longer*quarter);tapR=std::min(1.9f,(longer-.25f)*quarter);}}
  rig.tapL=tapL;rig.tapR=tapR;
  for(uint32_t i=0;i<frames;i++){
   while(j<num&&ev[j].frame<=i)event(ev[j++]);float x=0;bend+=(target-bend)*dt*515;
   for(auto& z:v)x+=z.play(dt,bend,par[Feel]);float right,left=rig.process(x,sr,par[Drive],par[Wah],par[Pedal],par[Colour],par[Space],&right);
   out[0][i]=par[Output]*(left+(x-left)*par[Direct]);out[1][i]=par[Output]*(right+(x-right)*par[Direct]);
  }
 }
};
Plugin* createPlugin(){return new Copper();}
END_NAMESPACE_DISTRHO
