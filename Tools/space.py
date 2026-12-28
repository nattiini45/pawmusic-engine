import numpy as np
import plugin_host
from layout import fx
from plugin_host import load_plugin

S = 48000


def n(t):
    return round(t * S)


def scale(d):
    return 10 ** (d / 20)


def db(x):
    return float(10 * np.log10(1e-14 + np.mean(x * x)))



settings = dict(
    Halo=dict(mode="Libra", delay_ms=83.0, feedback=58.0, moddepth=27.0, modrate=0.31),
    Orbit=dict(
        mode="Libra", delay_ms=125.0, feedback=65.0, moddepth=32.0, modrate=0.26
    ),
)


def openfx(name):
    from restore import digest, refs

    if digest(fx) != refs["Supermassive"]["sha256"]:
        raise ValueError("Check Supermassive version")
    p = load_plugin(str(fx))
    params = dict(
        mix=100.0, density=100.0, width=100.0, delaywarp=92.0, **settings[name]
    )
    for key, v in params.items():
        setattr(p, key, v)
    actual = {
        k: str(getattr(p, k))
        for k in list(params) + ["delaysync", "lowcut", "highcut", "bypass"]
    }
    if not (
        p.mode == settings[name]["mode"]
        and p.mix == 100
        and not p.bypass
        and p.delaysync == "Msec"
    ):
        raise RuntimeError(f"The echo effect did not take the settings of {name}.")
    return p, actual


def render(name, mono):
    if mono.ndim != 1:
        raise ValueError("Send only the mono lead pickup")
    p, preset = openfx(name)
    x = np.pad(mono, (n(1), 0)).astype("f")
    out = p(np.vstack([x, x]), S, buffer_size=512).T[n(1) :].copy()
    if not np.isfinite(out).all() or p.mix != 100:
        raise RuntimeError(f"The echo effect {name} returned unusable audio.")
    return out, preset


def response(name):
    x = np.zeros(n(12))
    x[0] = 1
    wet, actual = render(name, x)
    env = np.mean(wet.astype(float) ** 2, axis=1)
    if env.sum() <= 0:
        raise RuntimeError(f"The echo effect {name} returned silence.")
    sch = np.cumsum(env[::-1])[::-1]
    sch /= sch[0]
    on = np.where(env > env.max() * 1e-6)[0][0] / S
    print(actual)
    print(
        name,
        "first ms",
        round(1000 * on, 1),
        "energy",
        round(env.sum(), 3),
        "peak",
        round(float(abs(wet).max()), 4),
        "first sample",
        wet[0],
    )
    print(
        "time to -10,-30,-60",
        np.round(
            [np.flatnonzero(sch < 10 ** (-v / 10))[0] / S for v in (10, 30, 60)], 2
        ),
    )
    print("wet width correlation", np.corrcoef(wet.T)[0, 1])
    if abs(wet[0]).max() >= 1.0e-6:
        raise RuntimeError(f"The echo effect {name} answers before its input.")


if __name__ == "__main__":
    print("host", plugin_host.source_hash())
    for name in settings:
        response(name)
