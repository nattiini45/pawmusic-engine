import {registerHooks} from 'node:module';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';
import {fileURLToPath} from 'node:url';
const root=fileURLToPath(new URL('../integrations/minimax-code/miniapp/client', import.meta.url));
registerHooks({resolve(s,c,next){return s.startsWith('/')?{url:pathToFileURL(root+s).href,shortCircuit:true}:next(s,c)}});
const ns=new Map();
class Elem {
  get parentElement(){return this.parentNode;}
  constructor(parent=null){this.parentNode=parent;this.style={};this.dataset={}; this.nodeType=1; this.listeners={};this.clientWidth=400;this.clientHeight=100;}
  children=[];
  append(...items){this.children.push(...items)} appendChild(n){n.parentNode=this} insertBefore(n){n.parentNode=this} addEventListener(type,cb){this.listeners[type]=cb;}
  getBoundingClientRect(){return {width:400,height:100}}
  setAttribute(key,value){this[key]=value} removeAttribute(){} querySelectorAll(){return [];}
  getContext(){return new Proxy({}, {get(t,k){return ()=>({width:8})}});}
}
const rootEl=new Elem();
globalThis.getComputedStyle=()=>({getPropertyValue(){return ''}});
globalThis.window={addEventListener(){}};
globalThis.document={createElement(){return new Elem()},createTextNode(){return new Elem()},getElementById(id){if(!ns.has(id))ns.set(id,new Elem(rootEl));return ns.get(id)},addEventListener(){}};
globalThis.cancelAnimationFrame=()=>{};
const {state,$}=await import('/state.js');
const {hooks}=await import('/hooks.js');
const m=await import('/midi.js');
const song=await import('/song.js');
const {live}=await import('/live.js');
const b={song:{tracks:{A:{kind:'midi'},B:{kind:'midi'}},bpm:120,bars:1},status:{name:'demo'}};
Object.assign(state,{songId:'probe',song:b,selected:'A'});
Object.assign(hooks,{loadSong:song.loadSong,renderAll(){},refreshJournal(){},startRender(){},renderInspector(){}});
let pauseSave=false, releaseSave, hold, delayB=false, failNotes=false;
const posts=[];
globalThis.fetch=async (url,options)=>{
  const reply=(data,ok=true)=>({ok, json:async()=>structuredClone(data)});
  if(options?.method==='POST'){
    const body=JSON.parse(options.body);
    posts.push([url,body.track||'',body.notes?.map(n=>n.pitch)||[]]);
    if(pauseSave) await new Promise(resolve=>{releaseSave=resolve});
    if(url==='/api/midi' && failNotes) return reply({error:{message:'unplayable'}},false);
    return reply({state:{song:b.song},inspect:{note_count:1},validate:{valid:true},source:'a.mid',created:[]});
  }
  if(url.startsWith('/api/midi?')){
    const track=url.slice(-1);
    if(track==='B' && delayB) await new Promise(resolve=>{hold=resolve});
    return reply({track,to_json:{notes:[{start_beat:0,dur_beat:1,velocity:90,pitch:track==='A'?48:72,channel:0,track:0}]},inspect:{total_beats:4,note_count:1},validate:{valid:true}});
  }
  if(url.startsWith('/api/song?')) return reply(b);
  if(url.startsWith('/api/tags?')) return reply({tags:[]});
  if(url.startsWith('/api/journal?')) return reply({entries:[]});
  if(url.startsWith('/api/render?')) return reply({files:[],receipt:{seconds:4}});
  if(url.startsWith('/api/raw?')) return reply({tracks:{}});
  throw Error(url);
};
const key=key=>$('roll').listeners.keydown({key,preventDefault(){}});
await m.loadMidi('A');
delayB=true;
const next=m.loadMidi('B');
key('n');
assert.equal(m.roll.model.editable,false);
hold();
await next;
await m.saveNotes();
assert.deepEqual(posts,[]);
await m.loadMidi('A');
key('n');
pauseSave=true;
const saving=m.flushSave();
key('n');
delayB=false;
const switching=m.loadMidi('B');
await Promise.resolve();
assert.equal(state.midiTrack,'A');
pauseSave=false;
releaseSave();
assert.equal(await saving,true);
await switching;
assert.equal(state.midiTrack,'B');
assert.deepEqual(posts.splice(0).map(([url,id,notes])=>[url,id,notes.length]),[['/api/midi','A',2],['/api/midi','A',3]]);
key('n');
failNotes=true;
assert.equal(await m.flushSave(),false);
await m.applyMidiOp('transpose',{semitones:1});
await song.loadSong('second');
assert.equal(state.songId,'probe');
assert.equal(state.midiTrack,'B');
assert.equal(m.roll.getNotes().length,2);
assert.ok(posts.every(([url])=>url==='/api/midi'));
failNotes=false;
assert.equal(await m.flushSave(),true);
state.playing=true;
live.start=async()=>true;
await song.loadRender('studio',true);
assert.equal(state.playing,true);
state.playing=false;
const automation=await import('/automation.js');
const fx=await import('/fx.js');
state.song.song.tracks.A.fx=[{fx:'Gain',gain_db:1},{fx:'MP3Compressor',vbr_quality:3}];
const panel=new Elem();
const nodes=el=>[el,...el.children.flatMap(nodes)];
automation.renderAutomationPanel(panel,'A');
const selector=nodes(panel).find(el=>el['aria-label']==='Add automation lane');
assert.ok(selector);
const gain=selector.children.find(el=>el.value==='fx:0:gain_db');
assert.ok(gain);
assert.ok(!selector.children.some(el=>el.value==='fx:1:vbr_quality'));
selector.listeners.change({target:gain});
assert.ok(nodes(panel).some(el=>el['aria-pressed']==='true' && el.textContent.includes('gain_db')));
const order=[];
globalThis.fetch=async (url,options)=>{
  const body=JSON.parse(options.body);
  order.push(body.stageOrder);
  return {ok:true,json:async()=>({track:{kind:'midi',fx:body.fx}})};
};
await fx.moveStage('A',1,-1);
await fx.removeStage('A',0);
assert.deepEqual(order,[[1,0],[1]]);
console.log('PASS client MIDI saves, hot render and automation');
