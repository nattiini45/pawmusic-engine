"""Lark: CC0 expressive takes, distinct from the dry Willow bank.
Retain breath, transient detail and dynamic partials; remove slow intonation
and most of the recorded vibrato so the new player controls the pitch.
"""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import bankkit as bk
from layout import D

from scipy import signal, ndimage

root = D / 'Willow/Source'
bank = bk.Bank('lark')
prior = {hashlib.sha256(f.read_bytes()).digest() for path in ('Flute/susNV','Recorder/Sustain')
         for f in (root/path).glob('*.wav')}
assert len(prior)==32


def centre(y, key):
    f = 440 * 2**((key-69)/12)
    t = np.arange(len(y))/bk.S
    # Demodulate the strongest of the first three partials at 500 Hz control rate.
    channels = [signal.resample_poly(y*np.exp(-2j*np.pi*f*h*t),1,96) for h in (1,2,3)]
    h = 1+int(np.argmax([np.median(np.abs(z)) for z in channels]))
    z = signal.sosfiltfilt(signal.butter(4,23,fs=500,output='sos'),channels[h-1])
    speed = np.gradient(np.unwrap(np.angle(z)))*500/(2*np.pi*f*h)
    speed = ndimage.gaussian_filter1d(np.clip(speed,-.044,.044),3)
    ratio = 1 + .94*speed + .06*np.median(speed)
    pos = np.interp(t,np.arange(len(z))/500,ratio).cumsum()-ratio[0]
    y = np.interp(np.arange(len(y)),pos,y)
    # Only slow amplitude drift is compensated; keep the individual attacks and breaths.
    rms = np.sqrt(np.maximum(1e-12,ndimage.uniform_filter1d(y*y,12000)))
    ref = np.median(rms[12000:84000]); assert ref>1e-5
    return y * np.clip(ref/rms,.35,3.8)**.82


for body, folder, pattern in [(0,'Flute/expvib','LDFlute_expvib_*_v1_1.wav'),
                              (1,'Recorder/SusVib','TenRecorder_SusVib_*_rr1_Main.wav')]:
    paths=sorted((root/folder).glob(pattern))
    assert len(paths)==(10,14)[body],len(paths)
    for path in paths:
        # The second E take holds its pitch better through the finger entrance.
        if path.name=='LDFlute_expvib_E3_v1_1.wav':
            path=path.with_name('LDFlute_expvib_E3_v1_2.wav')
        sha=hashlib.sha256(path.read_bytes()).digest()
        assert sha not in prior
        token=path.stem.split('_')[2]
        key=bk.NOTES[token[0]]+int('#' in token)+12*(int(token[-1])+2)
        # The recorder E4 and F#5 break into another register mid-note.
        # Let nearest() pick a stable neighbouring zone instead.
        if body == 1 and key in (64, 78):
            continue
        y=bk.highpass(bk.read(path),145)
        env=np.sqrt(np.maximum(0,ndimage.uniform_filter1d(y*y,960)))
        start=max(0,int(np.flatnonzero(env>.34*np.median(env[24000:84000]))[0])-400)
        y=centre(y[start:start+bk.S*4],key)
        # Keep the fundamental above the octave and twelfth on covered notes.
        # Avoid flattening the changing overtone envelope of the performance.
        profile = ([0,-16,-15,-19,-25,-29] if key<68 else [0,-9,-14,-23,-29,-33])
        y,_=bk.voice(y,key,0,profile,first=.22,span=1.6,limit=9,cut=18)
        y[:240]*=np.linspace(0,1,240)**2
        end,corr=bk.best_loop(y,.82,min(2.64,len(y)/bk.S-.55),.14)
        z,length=bk.loop(y,.82,end,.14)
        rms=float(np.sqrt(np.mean(z[12000:]**2)))
        cents=bk.pitch(z,key,.34,1.3)
        assert abs(cents)<14 and rms>1e-5,(path.name,cents,rms)
        bank.add(z,key,0,body,.085/rms,cents,length,folder+'/'+path.name)
        print(path.name, round(cents,1),round(corr,2),sha.hex()[:12])
bank.close({'flute':'VSCO 2 CE expressive vibrato, CC0','recorder':'VCSL SusVib, CC0',
            'recorder_source':json.loads((root/'Recorder/provenance.json').read_text(encoding='utf-8'))['commit']})
shutil.copyfile(root/'LICENSE','NOTICE.txt')
