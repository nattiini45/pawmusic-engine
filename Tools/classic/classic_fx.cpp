// PawMusic's own versions of the built-in effects that songs made before the sound core name
// ("fx": "Reverb" and so on). Each follows published filter, dynamics, delay and reverb methods
// (RBJ Audio EQ Cookbook, bilinear one-poles, Freeverb, the Valimaki-Huovilainen ladder), with
// constants fitted by measuring what went into and came out of the effects those songs were made
// with, so that they keep their sound. Single precision, 16 parameters, one object per stage.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(_WIN32)
#define PAW_EXPORT extern "C" __declspec(dllexport)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#define PAW_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

// The effects older songs name took their single-precision math from the Windows C runtime. The compiler's
// own versions round differently now and then, which an LFO or a feedback loop turns into other samples.
#if defined(_WIN32)
template <class F> F runtime_math(const char* name) {
    return (F)(void*)GetProcAddress(LoadLibraryW(L"ucrtbase.dll"), name);
}
inline float sin_f(float x) { static const auto f = runtime_math<float (*)(float)>("sinf"); return f(x); }
inline float cos_f(float x) { static const auto f = runtime_math<float (*)(float)>("cosf"); return f(x); }
inline float tan_f(float x) { static const auto f = runtime_math<float (*)(float)>("tanf"); return f(x); }
inline float tanh_f(float x) { static const auto f = runtime_math<float (*)(float)>("tanhf"); return f(x); }
inline float exp_f(float x) { static const auto f = runtime_math<float (*)(float)>("expf"); return f(x); }
inline float log10_f(float x) { static const auto f = runtime_math<float (*)(float)>("log10f"); return f(x); }
inline float pow_f(float x, float y) { static const auto f = runtime_math<float (*)(float, float)>("powf"); return f(x, y); }
#else
inline float sin_f(float x) { return std::sin(x); }
inline float cos_f(float x) { return std::cos(x); }
inline float tan_f(float x) { return std::tan(x); }
inline float tanh_f(float x) { return std::tanh(x); }
inline float exp_f(float x) { return std::exp(x); }
inline float log10_f(float x) { return std::log10(x); }
inline float pow_f(float x, float y) { return std::pow(x, y); }
#endif

// GSM 06.10 full rate (ETSI EN 300 961), written from the standard's fixed-point description.
// Each 160-sample frame at 8 kHz is coded and decoded again.
namespace gsm {
using word = int16_t;
using longword = int32_t;

inline word sat(longword x) { return (word)(x > 32767 ? 32767 : x < -32768 ? -32768 : x); }
inline word add(word a, word b) { return sat((longword)a + b); }
inline word sub(word a, word b) { return sat((longword)a - b); }
inline word mult(word a, word b) { return sat(((longword)a * b) >> 15); }
inline word mult_r(word a, word b) { return sat(((longword)a * b + 16384) >> 15); }
inline word abs_s(word a) { return a < 0 ? (a == -32768 ? 32767 : (word)-a) : a; }
inline longword l_add(longword a, longword b) {
    const int64_t s = (int64_t)a + b;
    return (longword)(s > INT32_MAX ? INT32_MAX : s < INT32_MIN ? INT32_MIN : s);
}
// Left shifts that bring a 32-bit value into the upper half of its range.
inline int norm(longword a) {
    if (a < 0) a = a <= -1073741824 ? 0 : ~a;
    int n = 0;
    while (n < 31 && a < 0x40000000) { a <<= 1; n++; }
    return n;
}
inline word div_s(word num, word den) {
    longword n = num, d = den;
    word q = 0;
    if (!num) return 0;
    for (int k = 0; k < 15; k++) {
        q <<= 1;
        n <<= 1;
        if (n >= d) { n -= d; q++; }
    }
    return q;
}

constexpr word A[8] = {20480, 20480, 20480, 20480, 13964, 15360, 8534, 9036};
constexpr word B[8] = {0, 0, 2048, -2560, 94, -1792, -341, -1144};
constexpr word MIC[8] = {-32, -32, -16, -16, -8, -8, -4, -4};
constexpr word MAC[8] = {31, 31, 15, 15, 7, 7, 3, 3};
constexpr word INVA[8] = {13107, 13107, 13107, 13107, 19223, 17476, 31454, 29708};
constexpr word DLB[4] = {6554, 16384, 26214, 32767};
constexpr word QLB[4] = {3277, 11469, 21299, 32767};
constexpr word H[11] = {-134, -374, 0, 2054, 5741, 8192, 5741, 2054, 0, -374, -134};
constexpr word NRFAC[8] = {29128, 26215, 23832, 21846, 20165, 18725, 17476, 16384};
constexpr word FAC[8] = {18431, 20479, 22527, 24575, 26623, 28671, 30719, 32767};

// Decoded log area ratios, interpolated across the frame and turned back into reflection coefficients.
struct LogAreas {
    word previous[8] = {0};
    static void decode(const word* coded, word* out) {
        for (int i = 0; i < 8; i++) {
            word t = (word)(add(coded[i], MIC[i]) * 1024);
            t = sub(t, (word)(B[i] * 2));
            t = mult_r(INVA[i], t);
            out[i] = add(t, t);
        }
    }
    static word coefficient(word lar) {
        word t = abs_s(lar);
        t = t < 11059 ? (word)(t << 1) : t < 20070 ? (word)(t + 11059) : add((word)(t >> 2), 26112);
        return lar < 0 ? (word)-t : t;
    }
    // Calls filter(coefficients, first, count) for the frame's four stretches.
    template <class Filter> void apply(const word* coded, Filter&& filter) {
        word now[8], lar[8], r[8];
        decode(coded, now);
        const int first[4] = {0, 13, 27, 40}, count[4] = {13, 14, 13, 120};
        for (int part = 0; part < 4; part++) {
            for (int i = 0; i < 8; i++) {
                const word p = previous[i], c = now[i];
                if (part == 0) lar[i] = add(add((word)(p >> 2), (word)(c >> 2)), (word)(p >> 1));
                else if (part == 1) lar[i] = add((word)(p >> 1), (word)(c >> 1));
                else if (part == 2) lar[i] = add(add((word)(p >> 2), (word)(c >> 2)), (word)(c >> 1));
                else lar[i] = c;
                r[i] = coefficient(lar[i]);
            }
            filter(r, first[part], count[part]);
        }
        std::memcpy(previous, now, sizeof previous);
    }
};

struct Frame {
    word lar[8];
    int lag[4], gain[4], grid[4], peak[4];
    word pulse[4][13];
};

// The block maximum's exponent and mantissa, and the pulses they scale back to.
inline void expand(int peak, int& exponent, int& mantissa) {
    exponent = peak > 15 ? (peak >> 3) - 1 : 0;
    mantissa = peak - (exponent << 3);
    if (!mantissa) {
        exponent = -4;
        mantissa = 7;
    } else {
        while (mantissa <= 7) {
            mantissa = mantissa << 1 | 1;
            exponent--;
        }
        mantissa -= 8;
    }
}

inline void excitation(int peak, int grid, const word* pulse, word* out) {
    int exponent, mantissa;
    expand(peak, exponent, mantissa);
    const int shift = 6 - exponent;
    const word half = shift >= 1 ? (word)(1 << (shift - 1)) : 0;
    std::memset(out, 0, 40 * sizeof(word));
    for (int i = 0; i < 13; i++) {
        word t = (word)(((pulse[i] << 1) - 7) * 4096);
        t = add(mult_r(FAC[mantissa], t), half);
        out[grid + 3 * i] = shift >= 0 ? (word)(t >> shift) : (word)(t << -shift);
    }
}

struct Encoder {
    word z1 = 0, mp = 0, u[8] = {0}, past[120] = {0};
    longword z2 = 0;
    LogAreas areas;

    void preprocess(const word* in, word* s) {
        for (int k = 0; k < 160; k++) {
            const word so = (word)((in[k] >> 3) * 4);
            const word s1 = (word)(so - z1);
            z1 = so;
            longword s2 = (longword)s1 * 32768;
            const word msp = (word)(z2 >> 15), lsp = (word)(z2 - ((longword)msp * 32768));
            s2 += mult_r(lsp, 32735);
            z2 = l_add((longword)msp * 32735, s2);
            const word sof = (word)(l_add(z2, 16384) >> 15);
            const word emphasis = mult_r(mp, -28180);
            mp = sof;
            s[k] = add(sof, emphasis);
        }
    }

    static void analyse(word* s, word* coded) {
        word largest = 0;
        for (int k = 0; k < 160; k++) largest = std::max(largest, abs_s(s[k]));
        const int scale = largest ? 4 - norm((longword)largest * 65536) : 0;
        if (scale > 0)
            for (int k = 0; k < 160; k++) s[k] = mult_r(s[k], (word)(16384 >> (scale - 1)));
        longword acf[9];
        for (int lag = 0; lag < 9; lag++) {
            longword sum = 0;
            for (int i = lag; i < 160; i++) sum += (longword)s[i] * s[i - lag];
            acf[lag] = (longword)((uint32_t)sum << 1);
        }
        if (scale > 0)
            for (int k = 0; k < 160; k++) s[k] = (word)(s[k] * (1 << scale));

        word r[8] = {0};
        if (acf[0]) {
            const int shift = norm(acf[0]);
            word a[9], k[9], p[9];
            for (int i = 0; i < 9; i++) a[i] = (word)((longword)((uint32_t)acf[i] << shift) >> 16);
            for (int i = 0; i < 9; i++) k[i] = p[i] = a[i];
            for (int n = 0; n < 8; n++) {
                const word top = abs_s(p[1]);
                if (p[0] < top) break;
                r[n] = div_s(top, p[0]);
                if (p[1] > 0) r[n] = (word)-r[n];
                if (n == 7) break;
                p[0] = add(p[0], mult_r(p[1], r[n]));
                for (int m = 1; m <= 7 - n; m++) {
                    p[m] = add(p[m + 1], mult_r(k[m], r[n]));
                    k[m] = add(k[m], mult_r(p[m + 1], r[n]));
                }
            }
        }
        for (int i = 0; i < 8; i++) {
            word t = abs_s(r[i]);
            if (t < 22118) t >>= 1;
            else if (t < 31130) t = (word)(t - 11059);
            else t = (word)((t - 26112) * 4);
            const word lar = r[i] < 0 ? (word)-t : t;
            const word q = (word)(add(add(mult(A[i], lar), B[i]), 256) >> 9);
            coded[i] = q > MAC[i] ? (word)(MAC[i] - MIC[i]) : q < MIC[i] ? 0 : (word)(q - MIC[i]);
        }
    }

    // The long-term predictor: how far back the excitation best repeats, and how strongly.
    static void predict(const word* d, const word* history, int& lag, int& gain) {
        word largest = 0;
        for (int k = 0; k < 40; k++) largest = std::max(largest, abs_s(d[k]));
        const int room = largest ? norm((longword)largest * 65536) : 0;
        const int scale = largest && room <= 6 ? 6 - room : (largest ? 0 : 0);
        word wt[40];
        for (int k = 0; k < 40; k++) wt[k] = (word)(d[k] >> scale);
        longword best = 0;
        lag = 40;
        for (int back = 40; back <= 120; back++) {
            longword sum = 0;
            for (int k = 0; k < 40; k++) sum += (longword)wt[k] * history[k - back];
            if (sum > best) {
                best = sum;
                lag = back;
            }
        }
        best = (longword)((uint32_t)best << 1) >> (6 - scale);
        longword power = 0;
        for (int k = 0; k < 40; k++) {
            const longword v = history[k - lag] >> 3;
            power += v * v;
        }
        power = (longword)((uint32_t)power << 1);
        if (best <= 0) gain = 0;
        else if (best >= power) gain = 3;
        else {
            const int shift = norm(power);
            const word R = (word)((longword)((uint32_t)best << shift) >> 16);
            const word S = (word)((longword)((uint32_t)power << shift) >> 16);
            for (gain = 0; gain <= 2; gain++)
                if (R <= mult(S, DLB[gain])) break;
        }
    }

    // Regular pulse excitation: weigh the residual, keep every third sample of the loudest grid.
    static void code_pulses(const word* e, int& grid, int& peak, word* pulse) {
        word x[40];
        for (int k = 0; k < 40; k++) {
            longword sum = 4096;
            for (int i = 0; i < 11; i++) {
                const int at = k + i - 5;
                if (at >= 0 && at < 40) sum += (longword)e[at] * H[i];
            }
            x[k] = sat(sum >> 13);
        }
        longword most = 0;
        grid = 0;
        for (int m = 0; m < 4; m++) {
            longword energy = 0;
            for (int i = 0; i < 13; i++) {
                const longword v = x[m + 3 * i] >> 2;
                energy += v * v;
            }
            if (m == 0 || energy > most) {
                most = energy;
                grid = m;
            }
        }
        word chosen[13], largest = 0;
        for (int i = 0; i < 13; i++) {
            chosen[i] = x[grid + 3 * i];
            largest = std::max(largest, abs_s(chosen[i]));
        }
        int exponent = 0, done = 0;
        word t = (word)(largest >> 9);
        for (int i = 0; i <= 5; i++) {
            done |= t <= 0;
            t >>= 1;
            if (!done) exponent++;
        }
        peak = add((word)(largest >> (exponent + 5)), (word)(exponent << 3));
        int mantissa;
        expand(peak, exponent, mantissa);
        for (int i = 0; i < 13; i++) {
            word v = (word)(chosen[i] * (1 << (6 - exponent)));
            v = mult(v, NRFAC[mantissa]);
            pulse[i] = (word)((v >> 12) + 4);
        }
    }

    void encode(const word* in, Frame& frame) {
        word s[160], d[160];
        preprocess(in, s);
        analyse(s, frame.lar);
        areas.apply(frame.lar, [&](const word* r, int first, int count) {
            for (int k = first; k < first + count; k++) {
                word di = s[k], carried = s[k];
                for (int i = 0; i < 8; i++) {
                    const word ui = u[i];
                    u[i] = carried;
                    carried = add(ui, mult_r(r[i], di));
                    di = add(di, mult_r(r[i], ui));
                }
                d[k] = di;
            }
        });
        word rebuilt[280];
        std::memcpy(rebuilt, past, sizeof past);
        for (int part = 0; part < 4; part++) {
            word* here = rebuilt + 120 + 40 * part;
            const word* di = d + 40 * part;
            predict(di, here, frame.lag[part], frame.gain[part]);
            word predicted[40], e[40], ep[40];
            for (int k = 0; k < 40; k++) {
                predicted[k] = mult_r(QLB[frame.gain[part]], here[k - frame.lag[part]]);
                e[k] = sub(di[k], predicted[k]);
            }
            code_pulses(e, frame.grid[part], frame.peak[part], frame.pulse[part]);
            excitation(frame.peak[part], frame.grid[part], frame.pulse[part], ep);
            for (int k = 0; k < 40; k++) here[k] = add(ep[k], predicted[k]);
        }
        std::memcpy(past, rebuilt + 160, sizeof past);
    }
};

struct Decoder {
    word past[120] = {0}, v[9] = {0}, msr = 0;
    int lag = 40;
    LogAreas areas;

    void decode(const Frame& frame, word* out) {
        word rebuilt[280], wt[160];
        std::memcpy(rebuilt, past, sizeof past);
        for (int part = 0; part < 4; part++) {
            word* here = rebuilt + 120 + 40 * part;
            word ep[40];
            excitation(frame.peak[part], frame.grid[part], frame.pulse[part], ep);
            if (frame.lag[part] >= 40 && frame.lag[part] <= 120) lag = frame.lag[part];
            for (int k = 0; k < 40; k++) here[k] = add(ep[k], mult_r(QLB[frame.gain[part]], here[k - lag]));
            std::memcpy(wt + 40 * part, here, 40 * sizeof(word));
        }
        std::memcpy(past, rebuilt + 160, sizeof past);
        areas.apply(frame.lar, [&](const word* r, int first, int count) {
            for (int k = first; k < first + count; k++) {
                word sri = wt[k];
                for (int i = 7; i >= 0; i--) {
                    sri = sub(sri, mult_r(r[i], v[i]));
                    v[i + 1] = add(v[i], mult_r(r[i], sri));
                }
                v[0] = sri;
                msr = add(sri, mult_r(msr, 28180));
                out[k] = (word)(add(msr, msr) & 0xFFF8);
            }
        });
    }
};
}  // namespace gsm

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr int kMaxChannels = 2;

// A value that moves to its target in a straight line, so a change between blocks does not click.
struct Ramp {
    float value = 0, target = 0, step = 0;
    int left = 0, length = 0;
    void set_length(double seconds, double rate) { length = (int)std::floor(seconds * rate); }
    void snap(float v) { value = target = v; left = 0; }
    void set(float v) {
        if (v == target) return;
        if (length <= 0) { snap(v); return; }
        target = v;
        left = length;
        step = (target - value) / (float)left;
    }
    float next() {
        if (left <= 0) return target;
        if (--left > 0) value += step; else value = target;
        return value;
    }
};

struct Effect {
    double rate = 48000;
    double p[8] = {0};
    virtual ~Effect() = default;
    // fresh: forget what was heard and jump to the settings instead of moving to them.
    virtual void prepare(bool fresh) = 0;
    virtual void run(const float* const* in, float* const* out, int channels, int frames) = 0;
    // Samples the effect is late by; the caller removes them.
    virtual int latency() const { return 0; }
};

float db_to_gain(double db) { return db > -100.0 ? pow_f(10.0f, (float)db * 0.05f) : 0.0f; }

struct Gain : Effect {
    float g = 1;
    void prepare(bool) override { g = (float)pow_f(10.0f, (float)p[0] * 0.05f); }
    void run(const float* const* in, float* const* out, int channels, int frames) override {
        for (int c = 0; c < channels; c++)
            for (int i = 0; i < frames; i++) out[c][i] = in[c][i] * g;
    }
};

struct Clipping : Effect {
    float t = 1;
    void prepare(bool) override { t = (float)pow_f(10.0f, (float)p[0] * 0.05f); }
    void run(const float* const* in, float* const* out, int channels, int frames) override {
        for (int c = 0; c < channels; c++)
            for (int i = 0; i < frames; i++) out[c][i] = std::min(std::max(in[c][i], -t), t);
    }
};

struct Distortion : Effect {
    float g = 1;
    void prepare(bool) override { g = (float)pow_f(10.0f, (float)p[0] * 0.05f); }
    void run(const float* const* in, float* const* out, int channels, int frames) override {
        for (int c = 0; c < channels; c++)
            for (int i = 0; i < frames; i++) out[c][i] = tanh_f(in[c][i] * g);
    }
};

struct Invert : Effect {
    void prepare(bool) override {}
    void run(const float* const* in, float* const* out, int channels, int frames) override {
        for (int c = 0; c < channels; c++)
            for (int i = 0; i < frames; i++) out[c][i] = -in[c][i];
    }
};

struct Bitcrush : Effect {
    float scale = 256, back = 1.0f / 256;
    void prepare(bool) override { scale = pow_f(2.0f, (float)p[0]); back = 1.0f / scale; }
    void run(const float* const* in, float* const* out, int channels, int frames) override {
        for (int c = 0; c < channels; c++)
            for (int i = 0; i < frames; i++) out[c][i] = std::rint(in[c][i] * scale) * back;
    }
};

// One transposed direct form II section; b2 and a2 are zero for the first-order filters.
struct Section : Effect {
    float b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
    float s1[kMaxChannels] = {0}, s2[kMaxChannels] = {0};
    virtual void coefficients() = 0;
    void prepare(bool fresh) override {
        coefficients();
        if (fresh) { std::memset(s1, 0, sizeof s1); std::memset(s2, 0, sizeof s2); }
    }
    void run(const float* const* in, float* const* out, int channels, int frames) override {
        for (int c = 0; c < channels; c++) {
            float z1 = s1[c], z2 = s2[c];
            for (int i = 0; i < frames; i++) {
                const float x = in[c][i], y = b0 * x + z1;
                z1 = b1 * x - a1 * y + z2;
                z2 = b2 * x - a2 * y;
                out[c][i] = y;
            }
            s1[c] = z1;
            s2[c] = z2;
        }
    }
};

struct OnePole : Section {
    bool high;
    explicit OnePole(bool h) : high(h) {}
    void coefficients() override {
        const float k = tan_f(kPi * (float)p[0] / (float)rate);
        const float inv = 1.0f / (k + 1.0f);
        b0 = (high ? 1.0f : k) * inv;
        b1 = (high ? -1.0f : k) * inv;
        a1 = (k - 1.0f) * inv;
        b2 = a2 = 0;
    }
};

struct Biquad : Section {
    int kind;  // 0 peak, 1 low shelf, 2 high shelf
    explicit Biquad(int k) : kind(k) {}
    void coefficients() override {
        const float f = (float)p[0], q = (float)p[2];
        const float gain = db_to_gain(p[1]);
        const float A = std::sqrt(std::max(0.0f, gain));
        const float w = (kTwoPi * std::max(f, 2.0f)) / (float)rate;
        const float cs = cos_f(w), sn = sin_f(w);
        float n0, n1, n2, d0, d1, d2;
        if (kind == 0) {
            const float alpha = sn / (q * 2.0f), c2 = -2.0f * cs;
            const float up = alpha * A, down = alpha / A;
            n0 = 1.0f + up; n1 = c2; n2 = 1.0f - up;
            d0 = 1.0f + down; d1 = c2; d2 = 1.0f - down;
        } else {
            const float am = A - 1.0f, ap = A + 1.0f, beta = sn * std::sqrt(A) / q, amc = am * cs;
            if (kind == 1) {
                n0 = A * (ap - amc + beta); n1 = A * 2.0f * (am - ap * cs); n2 = A * (ap - amc - beta);
                d0 = ap + amc + beta; d1 = -2.0f * (am + ap * cs); d2 = ap + amc - beta;
            } else {
                n0 = A * (ap + amc + beta); n1 = A * -2.0f * (am + ap * cs); n2 = A * (ap + amc - beta);
                d0 = ap - amc + beta; d1 = 2.0f * (am - ap * cs); d2 = ap - amc - beta;
            }
        }
        const float inv = 1.0f / d0;
        b0 = n0 * inv; b1 = n1 * inv; b2 = n2 * inv; a1 = d1 * inv; a2 = d2 * inv;
    }
};

// Peak follower with separate attack and release, shared by the dynamics effects.
struct Follower {
    float attack = 0, release = 0, env = 0;
    static float coefficient(double ms, double rate) {
        return ms < 1.0e-3 ? 0.0f : (float)std::exp(-2.0 * 3.14159265358979323846 * 1000.0 / rate / (float)ms);
    }
    void set(double attack_ms, double release_ms, double rate) {
        attack = coefficient(attack_ms, rate);
        release = coefficient(release_ms, rate);
    }
    float next(float level) {
        const float c = level > env ? attack : release;
        env = level + c * (env - level);
        return env;
    }
};

struct Compression {
    float threshold = 1, inverse = 1, exponent = 0;
    void set(double threshold_db, double ratio) {
        threshold = threshold_db > -200.0 ? pow_f(10.0f, (float)threshold_db * 0.05f) : 0.0f;  // floor of -200
        inverse = 1.0f / threshold;
        exponent = 1.0f / (float)ratio - 1.0f;
    }
    float gain(float env) const {
        return env < threshold ? 1.0f : pow_f(env * inverse, exponent);
    }
};

struct Compressor : Effect {
    Compression curve;
    Follower f[kMaxChannels];
    void prepare(bool fresh) override {
        curve.set(p[0], p[1]);
        for (auto& x : f) { x.set(p[2], p[3], rate); if (fresh) x.env = 0; }
    }
    void run(const float* const* in, float* const* out, int channels, int frames) override {
        for (int c = 0; c < channels; c++)
            for (int i = 0; i < frames; i++) out[c][i] = curve.gain(f[c].next(std::fabs(in[c][i]))) * in[c][i];
    }
};

// A gentle stage at -10 dB, a near brick wall at the threshold, make-up gain and a clip at full scale.
struct Limiter : Effect {
    Compression soft, hard;
    Follower a[kMaxChannels], b[kMaxChannels];
    Ramp makeup;
    void prepare(bool fresh) override {
        soft.set(-10.0, 4.0);
        hard.set(p[0], 1000.0);
        for (int c = 0; c < kMaxChannels; c++) {
            a[c].set(2.0, 200.0, rate);
            b[c].set(0.001, p[1], rate);
            if (fresh) a[c].env = b[c].env = 0;
        }
        const float gain = pow_f(10.0f, -(float)p[0] * 0.05f) * pow_f(10.0f, 3.75f * 0.05f);
        makeup.set_length(0.001, rate);
        if (fresh) makeup.snap(gain); else makeup.set(gain);
    }
    void run(const float* const* in, float* const* out, int channels, int frames) override {
        for (int c = 0; c < channels; c++)
            for (int i = 0; i < frames; i++) {
                const float first = soft.gain(a[c].next(std::fabs(in[c][i]))) * in[c][i];
                out[c][i] = hard.gain(b[c].next(std::fabs(first))) * first;
            }
        for (int i = 0; i < frames; i++) {
            const float g = makeup.next();
            for (int c = 0; c < channels; c++) {
                const float v = out[c][i] * g;
                out[c][i] = v == v ? std::min(std::max(v, -1.0f), 1.0f) : 1.0f;  // as at -1000 dB
            }
        }
    }
};

// Downward expander: a level detector with instant rise and 50 ms fall, then the follower.
struct NoiseGate : Effect {
    float threshold = 1, inverse = 1, exponent = 0, hold = 0;
    float power[kMaxChannels] = {0};
    Follower f[kMaxChannels];
    void prepare(bool fresh) override {
        threshold = p[0] > -200.0 ? pow_f(10.0f, (float)p[0] * 0.05f) : 0.0f;  // lower floor than the others
        inverse = 1.0f / threshold;
        exponent = (float)p[1] - 1.0f;
        hold = Follower::coefficient(50.0, rate);
        for (int c = 0; c < kMaxChannels; c++) {
            f[c].set(p[2], p[3], rate);
            if (fresh) f[c].env = power[c] = 0;
        }
    }
    void run(const float* const* in, float* const* out, int channels, int frames) override {
        for (int c = 0; c < channels; c++)
            for (int i = 0; i < frames; i++) {
                const float x = in[c][i], square = x * x;
                power[c] = square > power[c] ? square : square + hold * (power[c] - square);
                const float env = f[c].next(std::sqrt(power[c]));
                out[c][i] = x * (env > threshold ? 1.0f : pow_f(env * inverse, exponent));
            }
    }
};

// Whole-sample delay. The line keeps what it has heard when the time changes; a time of
// exactly zero passes the sound through and leaves the line alone.
struct Delay : Effect {
    std::vector<float> line[kMaxChannels];
    int at[kMaxChannels] = {0};
    int length = 0, size = 0;
    void prepare(bool fresh) override {
        length = (int)((double)(float)p[0] * rate);
        if (fresh) {
            size = (int)(30.0 * rate) + 1;
            for (int c = 0; c < kMaxChannels; c++) { line[c].assign(size, 0.0f); at[c] = 0; }
        }
    }
    void run(const float* const* in, float* const* out, int channels, int frames) override {
        const float feedback = (float)p[1], mix = (float)p[2], dry = 1.0f - mix;
        for (int c = 0; c < channels; c++) {
            if ((float)p[0] == 0.0f) {
                if (out[c] != in[c]) std::memcpy(out[c], in[c], sizeof(float) * frames);
                continue;
            }
            for (int i = 0; i < frames; i++) {
                const float x = in[c][i];
                float late = 0;
                if (length > 0) late = line[c][at[c] >= length ? at[c] - length : at[c] - length + size];
                line[c][at[c]] = x + feedback * late;
                if (++at[c] == size) at[c] = 0;
                out[c][i] = dry * x + mix * late;
            }
        }
    }
};

// Sine swept delay line with linear interpolation; the feedback is subtracted.
struct Chorus : Effect {
    static constexpr int kSize = 1 << 15;
    std::vector<float> line[kMaxChannels];
    int at[kMaxChannels] = {0};
    float last[kMaxChannels] = {0};
    float phase = 0;
    Ramp step, depth, feedback, dry, wet;
    void prepare(bool fresh) override {
        const float hz = (float)p[0];
        for (Ramp* r : {&step, &depth, &feedback, &dry, &wet}) r->set_length(0.05, rate);
        const float mix = (float)p[4], d = (float)p[1] * 0.5f;
        if (fresh) {
            for (int c = 0; c < kMaxChannels; c++) { line[c].assign(kSize, 0.0f); at[c] = 0; last[c] = 0; }
            phase = 0;
            step.snap(hz); depth.snap(d); feedback.snap((float)p[3]); dry.snap(1.0f - mix); wet.snap(mix);
        } else {
            step.set(hz); depth.set(d); feedback.set((float)p[3]); dry.set(1.0f - mix); wet.set(mix);
        }
    }
    void run(const float* const* in, float* const* out, int channels, int frames) override {
        const float centre = std::max(1.0f, std::min((float)p[2], 100.0f));  // settings outside 1 to 100 ms have always sounded as the nearest of the two
        for (int i = 0; i < frames; i++) {
            const float lfo = sin_f(phase - kPi) * depth.next();
            phase += kTwoPi / (float)rate * step.next();
            while (phase >= kTwoPi) phase -= kTwoPi;
            const float ms = std::max(1.0f, centre + 20.0f * lfo);
            const float delay = std::min((float)((double)ms * rate / 1000.0), (float)(kSize - 2));
            const int whole = (int)delay;
            const float frac = delay - (float)whole;
            const float fb = feedback.next(), d = dry.next(), w = wet.next();
            for (int c = 0; c < channels; c++) {
                const float x = in[c][i];
                line[c][at[c]] = x - last[c];
                const float a = line[c][(at[c] - whole) & (kSize - 1)];
                const float b = line[c][(at[c] - whole - 1) & (kSize - 1)];
                const float y = a + frac * (b - a);
                last[c] = y * fb;
                at[c] = (at[c] + 1) & (kSize - 1);
                out[c][i] = d * x + w * y;
            }
        }
    }
};

// Six first-order all-passes whose corner is swept on a log scale every fourth sample.
struct Phaser : Effect {
    static constexpr int kStages = 6, kEvery = 4;
    float state[kMaxChannels][kStages] = {{0}};
    float last[kMaxChannels] = {0};
    float phase = 0, G = 0;
    int count = 0;
    Ramp step, depth, feedback, dry, wet;
    void prepare(bool fresh) override {
        const float hz = (float)p[0];
        for (Ramp* r : {&step, &depth}) r->set_length(0.05, rate / kEvery);
        for (Ramp* r : {&feedback, &dry, &wet}) r->set_length(0.05, rate);
        const float mix = std::clamp((float)p[4], 0.0f, 1.0f), d = (float)p[1] * 0.5f;
        if (fresh) {
            std::memset(state, 0, sizeof state);
            std::memset(last, 0, sizeof last);
            phase = 0;
            count = 0;
            step.snap(hz); depth.snap(d); feedback.snap((float)p[3]); dry.snap(1.0f - mix); wet.snap(mix);
        } else {
            step.set(hz); depth.set(d); feedback.set((float)p[3]); dry.set(1.0f - mix); wet.set(mix);
        }
    }
    void run(const float* const* in, float* const* out, int channels, int frames) override {
        const float low = 20.0f, high = (float)std::min(20000.0, 0.49 * rate);
        const float span = log10_f(high) - log10_f(low);
        const float middle = (log10_f((float)p[2]) - log10_f(low)) / span;
        for (int i = 0; i < frames; i++) {
            if (count == 0) {
                const float lfo = sin_f(phase - kPi) * depth.next();
                phase += kTwoPi / ((float)rate / kEvery) * step.next();
                while (phase >= kTwoPi) phase -= kTwoPi;
                const float where = std::min(std::max(lfo + middle, 0.0f), 1.0f);
                const float corner = pow_f(10.0f, where * span + log10_f(low));
                const float g = (float)std::tan(3.14159265358979323846 * corner / rate);
                G = g / (1.0f + g);
            }
            if (++count == kEvery) count = 0;
            const float fb = feedback.next(), d = dry.next(), w = wet.next();
            for (int c = 0; c < channels; c++) {
                const float x = in[c][i];
                float v = x - last[c];
                for (int k = 0; k < kStages; k++) {
                    const float u = G * (v - state[c][k]);
                    const float y = u + state[c][k];
                    state[c][k] = y + u;
                    v = 2.0f * y - v;
                }
                last[c] = v * fb;
                out[c][i] = d * x + w * v;
            }
        }
    }
};

// Freeverb (Jezar at Dreampoint, public domain): damped combs in parallel, then all-passes in series.
struct Reverb : Effect {
    struct Line {
        std::vector<float> data;
        int at = 0;
        float store = 0;
        void size(int n) { data.assign(n, 0.0f); at = 0; store = 0; }
        void advance() { if (++at == (int)data.size()) at = 0; }
    };
    Line comb[kMaxChannels][8], pass[kMaxChannels][4];
    Ramp damp, feedback, dry, wet1, wet2;
    float input_gain = 0.015f;
    void prepare(bool fresh) override {
        static const int combs[8] = {1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617};
        static const int passes[4] = {556, 441, 341, 225};
        for (Ramp* r : {&damp, &feedback, &dry, &wet1, &wet2}) r->set_length(0.01, rate);
        const float room = (float)p[0], damping = (float)p[1], wet = (float)p[2] * 3.0f, width = (float)p[4];
        const bool frozen = (float)p[5] >= 0.5f;
        input_gain = frozen ? 0.0f : 0.015f;
        const float values[5] = {frozen ? 0.0f : damping * 0.4f, frozen ? 1.0f : room * 0.28f + 0.7f,
                                 (float)p[3] * 2.0f, 0.5f * wet * (1.0f + width), 0.5f * wet * (1.0f - width)};
        Ramp* ramps[5] = {&damp, &feedback, &dry, &wet1, &wet2};
        for (int i = 0; i < 5; i++) { if (fresh) ramps[i]->snap(values[i]); else ramps[i]->set(values[i]); }
        if (fresh)
            for (int c = 0; c < kMaxChannels; c++) {
                for (int k = 0; k < 8; k++) comb[c][k].size((int)(((long long)rate * (combs[k] + c * 23)) / 44100));
                for (int k = 0; k < 4; k++) pass[c][k].size((int)(((long long)rate * (passes[k] + c * 23)) / 44100));
            }
    }
    float side(int c, float input, float d, float fb) {
        float sum = 0;
        for (auto& line : comb[c]) {
            const float y = line.data[line.at];
            line.store = y * (1.0f - d) + line.store * d;
            line.store += 0.1f; line.store -= 0.1f;
            float into = input + line.store * fb;
            into += 0.1f; into -= 0.1f;
            line.data[line.at] = into;
            line.advance();
            sum += y;
        }
        for (auto& line : pass[c]) {
            const float y = line.data[line.at];
            float into = sum + y * 0.5f;
            into += 0.1f; into -= 0.1f;
            line.data[line.at] = into;
            line.advance();
            sum = y - sum;
        }
        return sum;
    }
    void run(const float* const* in, float* const* out, int channels, int frames) override {
        for (int i = 0; i < frames; i++) {
            const float d = damp.next(), fb = feedback.next(), dg = dry.next(), w1 = wet1.next(), w2 = wet2.next();
            if (channels == 1) {
                const float x = in[0][i];
                const float y = side(0, x * input_gain, d, fb);
                out[0][i] = y * w1 + x * dg;
            } else {
                const float l = in[0][i], r = in[1][i], input = (l + r) * input_gain;
                const float a = side(0, input, d, fb), b = side(1, input, d, fb);
                out[0][i] = a * w1 + b * w2 + l * dg;
                out[1][i] = b * w1 + a * w2 + r * dg;
            }
        }
    }
};

// Four one-pole low-passes with a zero at -0.3 and saturated feedback; the outputs are mixed per mode.
struct Ladder : Effect {
    static constexpr int kPoints = 128;
    float table[kPoints];
    float s[kMaxChannels][5] = {{0}};
    Ramp pole, resonance;
    Ladder() {
        for (int i = 0; i < kPoints; i++) table[i] = tanh_f(-5.0f + 10.0f * (float)i / (float)(kPoints - 1));
    }
    float saturate(float x) const {
        x = std::min(std::max(x, -5.0f), 5.0f);
        const float index = ((kPoints - 1) / 10.0f) * x + (kPoints - 1) * 0.5f;
        const int i = std::max(std::min((int)index, kPoints - 2), 0);
        return table[i] + (index - (float)i) * (table[i + 1] - table[i]);
    }
    void prepare(bool fresh) override {
        pole.set_length(0.05, rate);
        resonance.set_length(0.05, rate);
        const float a1 = exp_f((float)p[1] * (-kTwoPi / (float)rate));
        const float r = 0.1f + (1.0f - 0.1f) * (float)p[2];
        if (fresh) { std::memset(s, 0, sizeof s); pole.snap(a1); resonance.snap(r); }
        else { pole.set(a1); resonance.set(r); }
    }
    void run(const float* const* in, float* const* out, int channels, int frames) override {
        static const float mixes[6][5] = {{0, 0, 1, 0, 0}, {1, -2, 1, 0, 0}, {0, 0, -1, 1, 0},
                                          {0, 0, 0, 0, 1}, {1, -4, 6, -4, 1}, {0, 0, 1, -2, 1}};
        const int mode = (int)p[0];
        const float drive = (float)p[3], drive2 = drive * 0.04f + 0.96f;
        const float gain = pow_f(drive, -2.642f) * 0.6103f + 0.3903f;
        const float gain2 = pow_f(drive2, -2.642f) * 0.6103f + 0.3903f;
        const float comp = (mode == 1 || mode == 4) ? 0.0f : 0.5f;
        float m[5];
        for (int k = 0; k < 5; k++) m[k] = mixes[mode][k] * 1.2f;
        for (int i = 0; i < frames; i++) {
            const float a1 = pole.next(), r = resonance.next();
            const float g = 1.0f - a1, b0 = g * 0.76923076923f, b1 = g * 0.23076923076f;
            for (int c = 0; c < channels; c++) {
                float* z = s[c];
                const float dx = gain * saturate(drive * in[c][i]);
                const float a = dx + r * -4.0f * (gain2 * saturate(drive2 * z[4]) - dx * comp);
                const float b = b1 * z[0] + a1 * z[1] + b0 * a;
                const float cc = b1 * z[1] + a1 * z[2] + b0 * b;
                const float d = b1 * z[2] + a1 * z[3] + b0 * cc;
                const float e = b1 * z[3] + a1 * z[4] + b0 * d;
                z[0] = a; z[1] = b; z[2] = cc; z[3] = d; z[4] = e;
                out[c][i] = a * m[0] + b * m[1] + cc * m[2] + d * m[3] + e * m[4];
            }
        }
    }
};

// For true peaks the levels a quarter, a half and three quarters of the way between two samples count
// too. These are the interpolation weights, solved from what goes into the limiter and comes out;
// they read from kEarly samples before the newest one they use. kReach is how late the levels are known.
constexpr int kReach = 35, kEarly = 32, kTaps = 66;

constexpr double kBetween[3][kTaps] = {
    {4.770842e-07, 1.1838776e-06, 3.8532215e-06, -2.4780798e-05, 4.1779423e-05, -7.7727955e-05,
     0.00012964843, -0.00020585623, 0.00031253472, -0.00045837166, 0.00065308068, -0.00090795579,
     0.0012358838, -0.0016514823, 0.0021713063, -0.0028141067, 0.0036012596, -0.004557423,
     0.0057115444, -0.0070984463, 0.0087613031, -0.010755586, 0.013155458, -0.016064384,
     0.019633184, -0.024089293, 0.02988635, -0.037585867, 0.048591128, -0.065857505,
     0.097651967, -0.17871488, 0.89998056, 0.29927179, -0.12674919, 0.078948772,
     -0.05612926, 0.042545374, -0.03341377, 0.026829172, -0.021745891, 0.017760079,
     -0.014541652, 0.01190154, -0.0097146466, 0.0078936063, -0.0063745059, 0.0051086044,
     -0.0040572333, 0.0031887739, -0.0024765535, 0.001897648, -0.001432063, 0.0010621814,
     -0.00077246018, 0.00054909698, -0.00038016112, 0.00025493798, -0.00016445782, 0.00010130749,
     -5.7626629e-05, 3.1966803e-05, -1.4998706e-05, -1.9243183e-06, -7.3855363e-07, 0},
    {0, 0, 0, -2.882729e-05, 5.1214342e-05, -9.5179507e-05,
     0.00016236072, -0.00026070155, 0.00039980025, -0.00059105572, 0.00084780681, -0.0011854697,
     0.0016216869, -0.0021765076, 0.0028726303, -0.0037357565, 0.0047951289, -0.0060843597,
     0.0076427166, -0.0095171277, 0.011765324, -0.014460813, 0.017700937, -0.021620225,
     0.026413431, -0.032377191, 0.039990347, -0.050082017, 0.064223736, -0.085793808,
     0.12359551, -0.20994726, 0.63585013, 0.63585013, -0.20994726, 0.12359551,
     -0.085793811, 0.064223736, -0.050082019, 0.039990346, -0.032377191, 0.026413432,
     -0.021620222, 0.017700935, -0.014460817, 0.011765324, -0.0095171253, 0.0076427149,
     -0.0060843593, 0.0047951305, -0.0037357564, 0.0028726286, -0.0021765105, 0.0016216859,
     -0.0011854684, 0.00084780833, -0.00059105323, 0.0003998023, -0.00026069842, 0.00016235332,
     -9.5179825e-05, 5.1214165e-05, -2.882898e-05, 0, 0, 0},
    {-3.1831988e-07, -7.410753e-07, -1.9409063e-06, -1.5002379e-05, 3.1954178e-05, -5.7617129e-05,
     0.00010130536, -0.00016443572, 0.0002549736, -0.00038012518, 0.00054911825, -0.00077244534,
     0.0010621809, -0.001432054, 0.0018976495, -0.0024765458, 0.0031887646, -0.0040572432,
     0.005108597, -0.0063745069, 0.0078936032, -0.0097146505, 0.011901538, -0.014541649,
     0.017760072, -0.021745888, 0.026829174, -0.033413764, 0.042545371, -0.056129252,
     0.078948771, -0.12674919, 0.29927179, 0.89998056, -0.17871488, 0.097651959,
     -0.065857515, 0.04859112, -0.037585857, 0.029886356, -0.024089278, 0.019633194,
     -0.016064383, 0.013155446, -0.010755586, 0.0087612999, -0.0070984485, 0.0057115328,
     -0.0045574272, 0.0036012545, -0.0028141027, 0.0021713115, -0.0016514847, 0.0012359087,
     -0.00090792407, 0.00065309948, -0.00045837289, 0.00031252511, -0.00020587608, 0.00012965235,
     -7.7724642e-05, 4.1779207e-05, -2.4771799e-05, 3.8391956e-06, 1.1709684e-06, 4.7054384e-07}};

// Look-ahead peak limiter: the gain drops at once when a peak comes into view, holds while a
// reduction is still needed and recovers only when none is. Both channels share it.
struct Brickwall : Effect {
    float ceiling = 1, recover = 0, gain = 1;
    int ahead = 0, at = 0;  // the samples the output is late by, which is also the window looked over
    bool between = false;   // true peak
    std::vector<float> line[kMaxChannels], need;
    static constexpr int kHeard = 128;
    float heard[kMaxChannels][kHeard] = {};
    std::vector<int> queue;  // positions of rising minima inside the window
    int head = 0, tail = 0;
    long long frame = 0;
    int latency() const override { return ahead; }
    void prepare(bool fresh) override {
        ceiling = (float)pow_f(10.0f, (float)p[0] * 0.05f);
        const int fall = std::max(1, (int)((float)p[1] * (float)rate / 1000.0f));
        recover = exp_f(-1.0f / (float)fall);
        const bool peaks = p[3] != 0;
        const int look = (int)((float)p[2] * (float)rate / 1000.0f);
        const int n = (peaks ? kReach + 25 : 0) + std::max(1, look);
        if (fresh || n != ahead || peaks != between) {
            ahead = n;
            between = peaks;
            for (int c = 0; c < kMaxChannels; c++) line[c].assign(n + 1, 0.0f);
            need.assign(n + 1, 1.0f);
            queue.assign(n + 2, 0);
            std::memset(heard, 0, sizeof heard);
            head = tail = at = 0;
            frame = 0;
            gain = 1;
        }
    }
    // The true peak of the sample kReach before the newest one.
    double between_peak(int channels) const {
        double found = 0;
        for (int c = 0; c < channels; c++) {
            found = std::max(found, (double)std::fabs(heard[c][(frame + kHeard - kReach) % kHeard]));
            for (const auto& weights : kBetween) {
                double sum = 0;
                for (int j = 0; j < kTaps; j++) sum += weights[j] * heard[c][(frame + kHeard - kReach + kEarly - j) % kHeard];
                found = std::max(found, std::fabs(sum));
            }
        }
        return found;
    }
    void run(const float* const* in, float* const* out, int channels, int frames) override {
        const int size = ahead + 1, room = ahead + 2;
        for (int i = 0; i < frames; i++) {
            float wanted = 1.0f;
            if (between) {
                for (int c = 0; c < channels; c++) heard[c][frame % kHeard] = in[c][i];
                const double peak = frame >= kReach ? between_peak(channels) : 0.0;
                if (peak > ceiling) wanted = (float)(ceiling / peak);
            } else {
                float peak = 0;
                for (int c = 0; c < channels; c++) peak = std::max(peak, std::fabs(in[c][i]));
                if (peak > ceiling) wanted = ceiling / peak;
            }
            const int slot = (int)(frame % size);
            // drop the value leaving the window, then every value the new one makes irrelevant
            if (head != tail && queue[head] == slot) head = (head + 1) % room;
            while (head != tail && need[queue[(tail + room - 1) % room]] >= wanted) tail = (tail + room - 1) % room;
            need[slot] = wanted;
            queue[tail] = slot;
            tail = (tail + 1) % room;
            const float target = need[queue[head]];
            if (target < gain) gain = target;
            else if (target >= 1.0f) gain = gain + (target - gain) * (1.0f - recover);
            for (int c = 0; c < channels; c++) {
                const float x = in[c][i];
                line[c][slot] = x;
                const float late = line[c][(slot + 1) % size];
                out[c][i] = std::min(std::max(late * gain, -ceiling), ceiling);
            }
            frame++;
        }
    }
};

// Band-limited interpolation: a sinc cut at 0.99 of Nyquist under a Kaiser window, tabulated
// at 512 points per zero crossing. N zero crossings and the window's beta set the quality.
// The phone-call table takes the cutoff and the window in single precision, and its readers divide
// by the ratio instead of scaling by its single-precision inverse: the codec behind it turns a
// difference in the last digit into another sound.
struct SincTable {
    static constexpr int kPerCrossing = 512;
    int crossings;
    bool phone;
    std::vector<float> value;
    static double bessel_i0(double x) {
        double sum = 1, term = 1;
        for (int k = 1; k < 64; k++) {
            term *= (x / (2.0 * k)) * (x / (2.0 * k));
            sum += term;
        }
        return sum;
    }
    SincTable(int n, double beta, double cut = 0.99, bool phone_call = false)
        : crossings(n), phone(phone_call), value((size_t)n * kPerCrossing + 3, 0.0f) {
        const double pi = 3.14159265358979323846, norm = bessel_i0(beta);
        for (int i = 0; i <= n * kPerCrossing; i++) {
            const double u = (double)i / kPerCrossing, a = u / n, s = pi * cut * u;
            const double sinc = i ? std::sin(s) / s : 1.0;
            const double window = bessel_i0(beta * std::sqrt(std::max(0.0, 1.0 - a * a)));
            value[i] = (float)(phone ? cut * sinc * (float)(window / norm) : cut * sinc * window / norm);
        }
    }
    float at(float u) const {
        const float x = std::fabs(u) * (float)kPerCrossing;
        if (x >= (float)(crossings * kPerCrossing + 1)) return 0.0f;
        const int i = (int)x;
        return value[i] + (x - (float)i) * (value[i + 1] - value[i]);
    }
};

// Reads a stream at another speed: `ratio` input samples go by for every output sample. When that
// drops samples, the kernel's cutoff comes down with it over the same number of taps.
struct SincReader {
    const SincTable& table;
    double ratio, scale, pos = 1.0;
    int taps, newest = 0;
    std::vector<float> history;  // twice over, so that the newest `taps` samples are always in a row
    SincReader(const SincTable& t, double r)
        : table(t), ratio(r), scale(std::min(1.0, 1.0 / r)), taps(4 * t.crossings), history(2 * (size_t)taps, 0.0f) {}
    void push(float x) {
        newest = newest ? newest - 1 : taps - 1;
        history[newest] = history[newest + taps] = x;
    }
    template <class Source> float next(Source&& source) {
        while (pos >= 1.0) {
            push(source());
            pos -= 1.0;
        }
        const float* h = &history[newest];  // h[0] is the newest
        const float first = (float)pos - (float)(2 * table.crossings), narrow = (float)scale;
        float sum = 0;
        for (int j = taps - 1; j >= 0; j--) sum += table.at(narrow * ((float)j + first)) * h[j];  // oldest first
        pos += ratio;
        if (table.phone && ratio > 1.0) return (float)((double)sum / ratio);
        return narrow * sum;
    }
};

// Down to the target rate and back up, as one stream: the rate is the one the first block asked for,
// and later blocks cannot change it. When blocks follow, the stream has p[1] samples of silence
// between the first and the second.
struct Resample : Effect {
    struct Line {
        SincReader down, up;
        std::vector<float> waiting;
        size_t read = 0;
        Line(const SincTable& table, double ratio, double back) : down(table, ratio), up(table, back) {}
    };
    const SincTable& table = shared_table();
    std::vector<Line> lines;
    double ratio = 1, back = 1;
    bool starting = true;
    static const SincTable& shared_table() {
        static const SincTable t(32, 8.0);
        return t;
    }
    void prepare(bool fresh) override {
        if (!fresh) return;
        lines.clear();
        ratio = rate / (double)(float)p[0];
        back = (double)(float)p[0] / rate;
        starting = true;
    }
    void run(const float* const* in, float* const* out, int channels, int frames) override {
        while ((int)lines.size() < channels) lines.emplace_back(table, ratio, back);
        const long long late = starting ? std::llround(2 * table.crossings * (ratio + 1.0)) : 0;
        for (int c = 0; c < channels; c++) {
            Line& line = lines[c];
            line.waiting.insert(line.waiting.end(), in[c], in[c] + frames);
            if (starting) line.waiting.insert(line.waiting.end(), (size_t)p[1], 0.0f);
            auto source = [&] { return line.read < line.waiting.size() ? line.waiting[line.read++] : 0.0f; };
            auto lower = [&] { return line.down.next(source); };
            for (long long m = 0; m < late; m++) line.up.next(lower);
            for (int m = 0; m < frames; m++) out[c][m] = line.up.next(lower);
            if (line.read > line.waiting.size() / 2) {
                line.waiting.erase(line.waiting.begin(), line.waiting.begin() + (std::ptrdiff_t)line.read);
                line.read = 0;
            }
        }
        starting = false;
    }
};

// GSM's codec between two resamplers. A phone call is mono: two channels are averaged and both get
// the result. The codec has heard one frame of silence before the first sample reaches it.
struct Gsm : Effect {
    void prepare(bool) override {}
    void run(const float* const* in, float* const* out, int channels, int frames) override {
        static const SincTable table(8, (double)19.9989f, (double)0.99f, true);
        const double ratio = rate / 8000.0;
        const long long late = std::llround(2 * table.crossings * (ratio + 1.0));
        std::vector<float> mixed(in[0], in[0] + frames);
        if (channels == 2)
            for (int i = 0; i < frames; i++) mixed[i] = (in[0][i] + in[1][i]) * 0.5f;
        {
            SincReader down(table, ratio), up(table, 8000.0 / rate);
            gsm::Encoder encoder;
            gsm::Decoder decoder;
            gsm::Frame coded;
            gsm::word heard[160] = {0}, said[160];
            encoder.encode(heard, coded);
            decoder.decode(coded, said);
            long long read = 0;
            int at = 160;
            auto source = [&] { const float x = read < frames ? mixed[read] : 0.0f; read++; return x; };
            auto lower = [&] {
                if (at == 160) {
                    for (int i = 0; i < 160; i++)
                        heard[i] = gsm::sat((gsm::longword)std::max(-40000.0, std::min(40000.0,
                                            std::rint((double)down.next(source) * 32767.0))));
                    encoder.encode(heard, coded);
                    decoder.decode(coded, said);
                    at = 0;
                }
                return (float)said[at++] * (1.0f / 32767.0f);
            };
            for (long long m = 0; m < late + frames; m++) {
                const float y = up.next(lower);
                if (m >= late) out[0][m - late] = y;
            }
        }
        for (int c = 1; c < channels; c++) std::memcpy(out[c], out[0], sizeof(float) * frames);
    }
};

Effect* make(int kind) {
    switch (kind) {
        case 0: return new Gain();
        case 1: return new Clipping();
        case 2: return new Distortion();
        case 3: return new Invert();
        case 4: return new Bitcrush();
        case 5: return new OnePole(true);
        case 6: return new OnePole(false);
        case 7: return new Biquad(0);
        case 8: return new Biquad(1);
        case 9: return new Biquad(2);
        case 10: return new Compressor();
        case 11: return new Limiter();
        case 12: return new NoiseGate();
        case 13: return new Delay();
        case 14: return new Chorus();
        case 15: return new Phaser();
        case 16: return new Reverb();
        case 17: return new Ladder();
        case 18: return new Brickwall();
        case 19: return new Resample();
        case 20: return new Gsm();
        default: return nullptr;
    }
}

}  // namespace

// A signal read at `step` input samples per output sample, for a pitch shift down: the stretch that
// follows gives it its length back. The kernel is fitted to the old effect's treble, which in 48 kHz
// audio was 6 dB down at 23.3 kHz before the shift.
PAW_EXPORT void pawfx_read(const float* in, int frames, float* out, int length, double step) {
    static const SincTable table(32, 9.0, 0.97);
    for (int k = 0; k < length; k++) {
        const double at = k * step;
        const int from = std::max(0, (int)std::ceil(at) - table.crossings);
        const int to = std::min(frames - 1, (int)std::floor(at) + table.crossings);
        double sum = 0;
        for (int i = from; i <= to; i++) sum += (double)table.at((float)(at - i)) * in[i];
        out[k] = (float)sum;
    }
}

PAW_EXPORT void* pawfx_new(int kind, double rate) {
    Effect* e = make(kind);
    if (e) e->rate = rate;
    return e;
}

PAW_EXPORT void pawfx_free(void* handle) { delete static_cast<Effect*>(handle); }

// in and out hold the channels one after another. fresh starts over, as a new render does.
PAW_EXPORT void pawfx_process(void* handle, const double* params, const float* in, float* out,
                              int channels, int frames, int fresh) {
    Effect& e = *static_cast<Effect*>(handle);
    std::memcpy(e.p, params, sizeof e.p);
    e.prepare(fresh != 0);
    const float* from[kMaxChannels];
    float* to[kMaxChannels];
    const int late = fresh ? e.latency() : 0;
    if (!late) {
        for (int c = 0; c < channels; c++) { from[c] = in + (size_t)c * frames; to[c] = out + (size_t)c * frames; }
        e.run(from, to, channels, frames);
        return;
    }
    // A late effect is given silence after the first block until everything it was given is out.
    const int total = frames + late;
    std::vector<float> padded((size_t)channels * total, 0.0f), result((size_t)channels * total);
    for (int c = 0; c < channels; c++) {
        std::memcpy(&padded[(size_t)c * total], in + (size_t)c * frames, sizeof(float) * frames);
        from[c] = &padded[(size_t)c * total];
        to[c] = &result[(size_t)c * total];
    }
    e.run(from, to, channels, total);
    for (int c = 0; c < channels; c++)
        std::memcpy(out + (size_t)c * frames, to[c] + late, sizeof(float) * frames);
}
