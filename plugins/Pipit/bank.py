"""Pressure tables for two synthesized air columns. No sample files or recorded audio."""
import numpy as np

phase = 2*np.pi*np.arange(2048)/2048
# Complex modal weights for the cane pipe and a lower-pressure lip position.
keys = [60, 63, 68, 70, 72, 79, 88, 96]
weights = np.array([[.065,.082,.064,.03,.042,.011,.008],
                    [.128,.175,.185,.054,.062,.015,.013],
                    [.17,.18,.045,.052,.04,.031,.009],
                    [.23,.19,.075,.05,.024,.016,.009],
                    [.39,.16,.056,.025,.01,.008,.005],
                    [.24,.12,.046,.017,.007,.004,.002],
                    [.15,.055,.017,.008,.003,.001,.001],
                    [.08,.033,.007,.002,.001,0,0]])
tables = []
for duct in (False, True):
    for key in range(60,97):
        freq = 440 * 2**((key-69)/12)
        amps = [np.interp(key,keys,w) for w in weights.T]
        for pressure in (0.,1.):
            if duct:
                # Off-centre jet alternates across the lip. Derive a cycle from
                # its saturating flow and radiation, then remove DC at the mouth.
                a = .24+.12*np.sin((key-62)*.49)
                jet = np.tanh((1.05+1.6*pressure)*(np.sin(phase)+a))
                wave = jet + (.10+.13*pressure)*np.sin(2*phase+.3) + .09*np.cos(phase)*jet
            else:
                wave = np.sin(phase)
                for h,(amp,offset) in enumerate(zip(amps,[1.45,-.75,2.4,.32,-1.65,.9,2.6]),2):
                    colour = (.65-.048*h) + pressure*(.55+.10*h)
                    shift = .25*np.sin(key*.45+h)+(.5-pressure)*.11*h
                    wave += amp*colour*np.sin(h*phase+offset+shift)
            z = np.fft.rfft(wave); z[0] = 0
            z[np.arange(len(z))*freq>15400] = 0
            tables.append(np.fft.irfft(z)*1024/abs(z[1]))
np.asarray(tables,dtype='<f4').tofile('pipit.bin')
