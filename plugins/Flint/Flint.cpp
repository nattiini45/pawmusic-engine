#include "DistrhoPlugin.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
extern "C" const int16_t _binary_sg_bin_start[];
namespace {
struct Pick {int start,len,key,layer;};
#include "sg.h"
struct Voice {
 const Pick *p=nullptr;double x=1;float rate=1,gain=0,age=0,fade=1;bool off=false;
 float play(float dt,float bend,float bite){
  if(!p||x>=p->len-3)return 0;
  if(off)fade=std::max(0.f,fade-140.f*dt);
  if(fade==0){p=nullptr;return 0;}
  int i=int(x);float t=x-i;const auto *d=_binary_sg_bin_start+p->start+i;
  float a=d[-1],b=d[0],c=d[1],e=d[2];float y=b+.5f*t*(c-a+t*(2*a-5*b+4*c-e+t*(3*(b-c)+e-a)));
  x+=44100*dt*rate*bend;age+=dt;return gain*y/32768.f*fade*fade*(1+bite*std::exp(-age*48));
 }
};
}
START_NAMESPACE_DISTRHO
class Flint final:public Plugin {
 Voice v[6];int cur=-1,key=-1;unsigned rolls[128][5]={};float par[3]={.5,.4,.7},wheel=0,bend=0;
 void fire(int k,int layer,float gain){
  const Pick *pool[6];int best=100,count=0;
  for(const Pick &p:bank){if(p.layer!=layer)continue;int err=std::abs(p.key-k);if(err<best){best=err;count=0;}if(err==best&&count<6)pool[count++]=&p;}
  if(!count)return;
  auto p=pool[(rolls[k][layer]++)%count];cur=(cur+1)%6;auto &z=v[cur];z=Voice{};z.p=p;z.gain=gain;z.rate=std::exp2((k-p->key)/12.f);
 }
 void dispatch(const MidiEvent& e){if(e.size<3)return;int a=e.data[0]&240,k=e.data[1]&127,b=e.data[2]&127;
  if(a==144&&b){if(key>=0)v[cur].off=true;key=k;bend=wheel;fire(k,b>110?3:b>84?2:b>52?1:0,.35f+.68f*b/127);}
  else if((a==128||a==144)&&k==key){v[cur].off=true;float len=v[cur].age;key=-1;fire(k,4,par[1]*(.78f-.28f*std::min(len,1.f)));}
  else if(a==224)wheel=(std::min(16383,k+128*int(e.data[2]))-8192)/4096.f; // DPF may encode maximum as 0,128
  else if(a==176&&(k==120||k==123)){key=-1;for(auto &z:v)z.off=true;}
 }
public:
 Flint():Plugin(3,0,0){}
 const char *getLabel()const override{return "Flint";}
 const char *getMaker()const override{return "PawMusic";}
 const char *getLicense()const override{return "Local use; Emilyguitar by D. Smolken; DPF ISC";}
 uint32_t getVersion()const override{return d_version(1,0,0);}
 void initParameter(uint32_t i,Parameter& p)override{const char*names[]={"Bite","Stops","Level"};const char*syms[]={"bite","stops","level"};p.name=names[i];p.symbol=syms[i];p.hints=kParameterIsAutomatable;p.ranges.min=0;p.ranges.max=1;p.ranges.def=par[i];}
 float getParameterValue(uint32_t i)const override{return par[i];}
 void setParameterValue(uint32_t i,float a)override{if(i<3)par[i]=std::clamp(a,0.f,1.f);}
 void activate()override{cur=key=-1;wheel=bend=0;for(auto&z:v)z=Voice{};for(auto& r:rolls)for(auto& j:r)j=0;}
 void run(const float**,float**out,uint32_t frames,const MidiEvent*ev,uint32_t num)override{
  const float dt=1.f/getSampleRate();uint32_t j=0;
  for(uint32_t i=0;i<frames;i++){
   while(j<num&&ev[j].frame<=i)dispatch(ev[j++]);bend+=(wheel-bend)*std::min(.9f,dt*735);float speed=std::exp2(bend/12.f),y=0;
   for(auto &z:v)if(z.p)y+=z.play(dt,z.p->layer==4?1.f:speed,z.p->layer==4?0.f:.62f*par[0]);
   out[0][i]=out[1][i]=.69f*par[2]*y;
  }
 }
};
Plugin* createPlugin(){return new Flint();}
END_NAMESPACE_DISTRHO
