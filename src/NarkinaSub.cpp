// SubBassDoctor - an MPC insert effect plugin by DLK
//
// Complete DSP signal chain:
// 1. Input stage with smoothed IN GAIN (-24..+24 dB).
// 2. Linkwitz-Riley 4th order (LR4) crossover at 90 Hz into Low Band (< 90 Hz) and High Band (> 90 Hz).
// 3. CURE block (0–100%) on Low Band: dynamic 2nd-order Butterworth HP (20..35 Hz),
//    compressor (Threshold -6..-30 dB, Ratio 1.5..6.0, Att 20 ms, Rel 110 ms),
//    soft limiter at -3 dBFS, and optional MONO SUB summing.
// 4. SUB block (0–100%) inside Low Band: 30–55 Hz bandpass, 45 Hz bell (+3 dB, Q 1.2), tanh limiter,
//    mixed back with auto-gain compensation.
// 5. SAT block (0–100%) on full signal: asymmetric waveshaper (tanh(x*drive) + 0.1*x^2), DC blocker,
//    HP at 60 Hz and LP at 1.5 kHz, mixed proportionally to SAT.
// 6. Output stage: Low Band + High Band + SAT, smoothed MIX (dry/wet), smoothed OUT (-24..+12 dB),
//    and final protective soft-clipper (tanh on peaks above -0.5 dBFS). Full BYPASS pass-through.

#include "mpc_plugin.h"
#include "dsp/smoother.h"
#include "dsp/math.h"

namespace mpc { namespace dsp {
struct GrMeter {
    float env = 0.0f;
    float relCoeff = 0.999f;
    void prepare(float sr, float releaseMs = 120.0f) {
        if (sr > 0.0f && releaseMs > 0.0f)
            relCoeff = std::exp(-1.0f / (0.001f * releaseMs * sr));
    }
    void reset() { env = 0.0f; }
    void snap(float v) { env = std::min(1.0f, std::max(0.0f, v)); }
    void push(float grDb, int numFrames) {
        float target = std::min(1.0f, std::max(0.0f, grDb / 24.0f));
        if (target > env) env = target;
        else {
            float c = std::pow(relCoeff, (float)std::max(1, numFrames));
            env = target + c * (env - target);
        }
    }
    float value01() const { return env; }
};
}} // namespace mpc::dsp


#include <cmath>
#include <algorithm>

namespace {

enum ParamIndex
{
    kCure = 0,     // 0..100%, def 0
    kSub,          // 0..100%, def 0
    kSat,          // 0..100%, def 0
    kOut,          // -24..+12 dB, def 0
    kInGain,       // -24..+24 dB, def 0
    kMonoSub,      // choice: Off/On, def Off
    kMix,          // 0..100%, def 100
    kBypass,       // choice: Off/On, def Off
    kCureGr,       // 0.0 .. 1.0, read-only meter, def 0.0
    kNumParams
};

constexpr int kMaxChannels = 2;
constexpr double kPi = 3.14159265358979323846;

// ---------------------------------------------------------------------------
// High-precision Biquad (Transposed Direct Form II) with double state & coeffs
// ---------------------------------------------------------------------------
struct BiquadCoeffsDouble
{
    double b0 = 1.0, b1 = 0.0, b2 = 0.0;
    double a1 = 0.0, a2 = 0.0; // normalised (a0 == 1.0)

    static BiquadCoeffsDouble lowpass(double sr, double hz, double q = 0.7071067811865475)
    {
        const double nyq = 0.49 * sr;
        if (hz > nyq) hz = nyq;
        if (hz < 1.0) hz = 1.0;
        if (q < 0.01) q = 0.01;
        const double w0 = 2.0 * kPi * hz / sr;
        const double cos_w0 = std::cos(w0);
        const double sin_w0 = std::sin(w0);
        const double alpha = sin_w0 / (2.0 * q);
        const double inv_a0 = 1.0 / (1.0 + alpha);

        BiquadCoeffsDouble c;
        c.b0 = (1.0 - cos_w0) * 0.5 * inv_a0;
        c.b1 = (1.0 - cos_w0) * inv_a0;
        c.b2 = (1.0 - cos_w0) * 0.5 * inv_a0;
        c.a1 = (-2.0 * cos_w0) * inv_a0;
        c.a2 = (1.0 - alpha) * inv_a0;
        return c;
    }

    static BiquadCoeffsDouble highpass(double sr, double hz, double q = 0.7071067811865475)
    {
        const double nyq = 0.49 * sr;
        if (hz > nyq) hz = nyq;
        if (hz < 1.0) hz = 1.0;
        if (q < 0.01) q = 0.01;
        const double w0 = 2.0 * kPi * hz / sr;
        const double cos_w0 = std::cos(w0);
        const double sin_w0 = std::sin(w0);
        const double alpha = sin_w0 / (2.0 * q);
        const double inv_a0 = 1.0 / (1.0 + alpha);

        BiquadCoeffsDouble c;
        c.b0 = (1.0 + cos_w0) * 0.5 * inv_a0;
        c.b1 = -(1.0 + cos_w0) * inv_a0;
        c.b2 = (1.0 + cos_w0) * 0.5 * inv_a0;
        c.a1 = (-2.0 * cos_w0) * inv_a0;
        c.a2 = (1.0 - alpha) * inv_a0;
        return c;
    }

    static BiquadCoeffsDouble bandpass(double sr, double f0, double q)
    {
        const double nyq = 0.49 * sr;
        if (f0 > nyq) f0 = nyq;
        if (f0 < 1.0) f0 = 1.0;
        if (q < 0.01) q = 0.01;
        const double w0 = 2.0 * kPi * f0 / sr;
        const double cos_w0 = std::cos(w0);
        const double sin_w0 = std::sin(w0);
        const double alpha = sin_w0 / (2.0 * q);
        const double inv_a0 = 1.0 / (1.0 + alpha);

        BiquadCoeffsDouble c;
        c.b0 = alpha * inv_a0;
        c.b1 = 0.0;
        c.b2 = -alpha * inv_a0;
        c.a1 = (-2.0 * cos_w0) * inv_a0;
        c.a2 = (1.0 - alpha) * inv_a0;
        return c;
    }

    static BiquadCoeffsDouble peak(double sr, double f0, double q, double gainDb)
    {
        const double nyq = 0.49 * sr;
        if (f0 > nyq) f0 = nyq;
        if (f0 < 1.0) f0 = 1.0;
        if (q < 0.01) q = 0.01;
        const double w0 = 2.0 * kPi * f0 / sr;
        const double cos_w0 = std::cos(w0);
        const double sin_w0 = std::sin(w0);
        const double alpha = sin_w0 / (2.0 * q);
        const double A = std::pow(10.0, gainDb / 40.0);
        const double inv_a0 = 1.0 / (1.0 + alpha / A);

        BiquadCoeffsDouble c;
        c.b0 = (1.0 + alpha * A) * inv_a0;
        c.b1 = (-2.0 * cos_w0) * inv_a0;
        c.b2 = (1.0 - alpha * A) * inv_a0;
        c.a1 = (-2.0 * cos_w0) * inv_a0;
        c.a2 = (1.0 - alpha / A) * inv_a0;
        return c;
    }
};

class BiquadDouble
{
public:
    void setCoeffs(const BiquadCoeffsDouble& c) { c_ = c; }
    const BiquadCoeffsDouble& coeffs() const { return c_; }
    void interpolateTowards(const BiquadCoeffsDouble& target, double alpha)
    {
        c_.b0 += (target.b0 - c_.b0) * alpha;
        c_.b1 += (target.b1 - c_.b1) * alpha;
        c_.b2 += (target.b2 - c_.b2) * alpha;
        c_.a1 += (target.a1 - c_.a1) * alpha;
        c_.a2 += (target.a2 - c_.a2) * alpha;
    }
    void reset() { z1_ = 0.0; z2_ = 0.0; }
    inline double process(double x)
    {
        const double y = c_.b0 * x + z1_;
        z1_ = c_.b1 * x - c_.a1 * y + z2_;
        z2_ = c_.b2 * x - c_.a2 * y;
        return y;
    }
private:
    BiquadCoeffsDouble c_;
    double z1_ = 0.0, z2_ = 0.0;
};

// ---------------------------------------------------------------------------
// Standard float Biquad for higher frequencies (HP / LP in SAT chain > 200 Hz)
// ---------------------------------------------------------------------------
struct BiquadCoeffsFloat
{
    float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f;
    float a1 = 0.0f, a2 = 0.0f; // normalised (a0 == 1.0f)

    static BiquadCoeffsFloat lowpass(float sr, float hz, float q = 0.70710678f)
    {
        const float nyq = 0.49f * sr;
        if (hz > nyq) hz = nyq;
        if (hz < 1.0f) hz = 1.0f;
        if (q < 0.01f) q = 0.01f;
        const float w0 = static_cast<float>(2.0 * kPi) * hz / sr;
        const float cos_w0 = std::cos(w0);
        const float sin_w0 = std::sin(w0);
        const float alpha = sin_w0 / (2.0f * q);
        const float inv_a0 = 1.0f / (1.0f + alpha);

        BiquadCoeffsFloat c;
        c.b0 = (1.0f - cos_w0) * 0.5f * inv_a0;
        c.b1 = (1.0f - cos_w0) * inv_a0;
        c.b2 = (1.0f - cos_w0) * 0.5f * inv_a0;
        c.a1 = (-2.0f * cos_w0) * inv_a0;
        c.a2 = (1.0f - alpha) * inv_a0;
        return c;
    }

    static BiquadCoeffsFloat highpass(float sr, float hz, float q = 0.70710678f)
    {
        const float nyq = 0.49f * sr;
        if (hz > nyq) hz = nyq;
        if (hz < 1.0f) hz = 1.0f;
        if (q < 0.01f) q = 0.01f;
        const float w0 = static_cast<float>(2.0 * kPi) * hz / sr;
        const float cos_w0 = std::cos(w0);
        const float sin_w0 = std::sin(w0);
        const float alpha = sin_w0 / (2.0f * q);
        const float inv_a0 = 1.0f / (1.0f + alpha);

        BiquadCoeffsFloat c;
        c.b0 = (1.0f + cos_w0) * 0.5f * inv_a0;
        c.b1 = -(1.0f + cos_w0) * inv_a0;
        c.b2 = (1.0f + cos_w0) * 0.5f * inv_a0;
        c.a1 = (-2.0f * cos_w0) * inv_a0;
        c.a2 = (1.0f - alpha) * inv_a0;
        return c;
    }
};

class BiquadFloat
{
public:
    void setCoeffs(const BiquadCoeffsFloat& c) { c_ = c; }
    void reset() { z1_ = 0.0f; z2_ = 0.0f; }
    inline float process(float x)
    {
        const float y = c_.b0 * x + z1_;
        z1_ = c_.b1 * x - c_.a1 * y + z2_;
        z2_ = c_.b2 * x - c_.a2 * y;
        return y;
    }
private:
    BiquadCoeffsFloat c_;
    float z1_ = 0.0f, z2_ = 0.0f;
};

// ---------------------------------------------------------------------------
// DC Blocker (1st order HP at ~10 Hz with float precision for SAT)
// ---------------------------------------------------------------------------
class DcBlockerFloat
{
public:
    void prepare(float sr)
    {
        r_ = 1.0f - (static_cast<float>(2.0 * kPi) * 10.0f / sr);
        if (r_ < 0.99f) r_ = 0.99f;
        if (r_ > 0.9999f) r_ = 0.9999f;
        reset();
    }
    void reset() { x1_ = 0.0f; y1_ = 0.0f; }
    inline float process(float x)
    {
        const float y = x - x1_ + r_ * y1_;
        x1_ = x;
        y1_ = y;
        return y;
    }
private:
    float x1_ = 0.0f;
    float y1_ = 0.0f;
    float r_  = 0.9995f;
};

// ---------------------------------------------------------------------------
// 1st-order ADAA Antiderivative for SAT waveshaper
// f(x) = tanh(x * drive) + 0.1 * x^2
// F(x) = (|u| + log1p(exp(-2*|u|)) - ln(2)) / drive + (0.1/3.0)*x^3  (u = x*drive)
// Fallback to midpoint derivative when |x[n] - x[n-1]| < 1e-5f
// ---------------------------------------------------------------------------
inline float adaaSatF(float x, float drive)
{
    const float u = x * drive;
    const float absU = std::fabs(u);
    constexpr float kLn2 = 0.6931471805599453f;
    const float tanhAntideriv = (absU + std::log1p(std::exp(-2.0f * absU)) - kLn2) / drive;
    return tanhAntideriv + (0.1f / 3.0f) * (x * x * x);
}

inline float adaaSat(float x, float xPrev, float drive)
{
    const float diff = x - xPrev;
    if (std::fabs(diff) < 1e-5f)
    {
        const float xMid = 0.5f * (x + xPrev);
        const float uMid = xMid * drive;
        return std::tanh(uMid) + 0.1f * (xMid * xMid);
    }
    return (adaaSatF(x, drive) - adaaSatF(xPrev, drive)) / diff;
}

// ---------------------------------------------------------------------------
// Soft Limiters: completely transparent below knee, smoothly bounded above
// ---------------------------------------------------------------------------
// -3 dBFS limit (0.7079458f) for CURE Low Band
inline float fastTanh(float x) noexcept
{
    if (x <= -3.0f) return -1.0f;
    if (x >=  3.0f) return  1.0f;
    const float x2 = x * x;
    return x * (27.0f + x2) / (27.0f + 9.0f * x2);
}

inline float softLimitMinus3dB(float x)
{
    constexpr float kLimit = 0.707945784f;  // -3 dBFS
    constexpr float kKnee  = 0.75f * kLimit; // -5.5 dBFS
    constexpr float kSpan  = kLimit - kKnee;
    if (x > kKnee)
    {
        return kKnee + kSpan * fastTanh((x - kKnee) / kSpan);
    }
    else if (x < -kKnee)
    {
        return -kKnee - kSpan * fastTanh((-x - kKnee) / kSpan);
    }
    return x;
}

} // namespace

class SubBassDoctor : public mpc::Plugin
{
public:
    SubBassDoctor() : mpc::Plugin(makeInfo())
    {
        // 9 parameters matching plugin.json and ui.json exactly
        // Default values set to 'Lo-Fi Dusty Low'
        addParam(mpc::floatParam("cure",      "CURE",      0.0f,   100.0f,   55.0f,  "%",  1));
        addParam(mpc::floatParam("sub",       "SUB",       0.0f,   100.0f,   40.0f,  "%",  1));
        addParam(mpc::floatParam("sat",       "SAT",    
               0.0f,   100.0f,   80.0f,  "%",  1));
        addParam(mpc::floatParam("out",       "OUT",       -24.0f, 12.0f,    -2.0f,  "dB", 1));
        addParam(mpc::floatParam("in_gain",   "IN GAIN",   -24.0f, 24.0f,    0.0f,   "dB", 1));
        addParam(mpc::choiceParam("mono_sub", "MONO SUB",  {"Off", "On"},    1));
        addParam(mpc::floatParam("mix",       "MIX",       0.0f,   100.0f,   100.0f, "%",  1));
        addParam(mpc::choiceParam("bypass",   "BYPASS",    {"Off", "On"},    0));
        addParam(mpc::floatParam("cure_gr",  "CURE GR",   0.0f,   1.0f,     0.0f,   "",  2));

        // Built-in presets (9 parameters in parameter order)
        addProgram("Lo-Fi Dusty Low",     {55.0f, 40.0f, 80.0f, -2.0f, 0.0f, 1.0f, 100.0f, 0.0f, 0.0f});
        addProgram("Boom Bap Vinyl Bass", {45.0f, 35.0f, 30.0f,  0.0f, 0.0f, 1.0f, 100.0f, 0.0f, 0.0f});
        addProgram("Sub Woofer Shake",    {30.0f, 85.0f, 15.0f, -1.5f, 0.0f, 1.0f, 100.0f, 0.0f, 0.0f});
        addProgram("Clean Mastering Sub", {25.0f, 10.0f,  0.0f,  0.0f, 0.0f, 1.0f, 100.0f, 0.0f, 0.0f});
        addProgram("Clean 808 Cure",      {50.0f, 25.0f, 10.0f,  0.0f, 0.0f, 1.0f, 100.0f, 0.0f, 0.0f});
        addProgram("Club Sub Punch",      {35.0f, 70.0f, 20.0f, -1.0f, 0.0f, 1.0f, 100.0f, 0.0f, 0.0f});
        addProgram("Warm Tape 808",       {40.0f, 45.0f, 65.0f, -2.0f, 0.0f, 1.0f, 100.0f, 0.0f, 0.0f});
        addProgram("Small Speaker Cut",   {85.0f, 15.0f, 55.0f,  0.0f, 0.0f, 1.0f, 100.0f, 0.0f, 0.0f});
        addProgram("Tight Trap Bass",     {65.0f, 50.0f, 40.0f, -1.0f, 0.0f, 1.0f, 100.0f, 0.0f, 0.0f});
        addProgram("Init Neutral",        { 0.0f,  0.0f,  0.0f,  0.0f, 0.0f, 0.0f, 100.0f, 0.0f, 0.0f});
    }

    void prepare(double sampleRate, int maxBlockSize) override
    {
        (void)maxBlockSize;
        sampleRate_ = sampleRate > 8000.0 ? sampleRate : 44100.0;

        // 1. Linkwitz-Riley 4th order (LR4) at 90 Hz = two cascaded 2nd-order Butterworth
        const BiquadCoeffsDouble lr4Lp = BiquadCoeffsDouble::lowpass(sampleRate_, 90.0, 0.7071067811865475);
        const BiquadCoeffsDouble lr4Hp = BiquadCoeffsDouble::highpass(sampleRate_, 90.0, 0.7071067811865475);
        for (int ch = 0; ch < kMaxChannels; ++ch)
        {
            lr4Lp1_[ch].setCoeffs(lr4Lp);
            lr4Lp2_[ch].setCoeffs(lr4Lp);
            lr4Hp1_[ch].setCoeffs(lr4Hp);
            lr4Hp2_[ch].setCoeffs(lr4Hp);
        }

        // 2. CURE dynamic HP (initial 20 Hz Butterworth 2nd order)
        cureHpFreq_ = 20.0;
        targetCureHpCoeffs_ = BiquadCoeffsDouble::highpass(sampleRate_, cureHpFreq_, 0.7071067811865475);
        for (int ch = 0; ch < kMaxChannels; ++ch)
            cureHp_[ch].setCoeffs(targetCureHpCoeffs_);

        // CURE compressor envelope coefficients (Attack 20 ms, base Release)
        attCoeff_ = 1.0f - std::exp(-1.0f / (0.020f * (float)sampleRate_));
        compSmootherCoeff_ = 1.0f - std::exp(-1.0f / (0.005f * (float)sampleRate_));
        makeupSmootherCoeff_ = 1.0f - std::exp(-1.0f / (0.150f * (float)sampleRate_)); // ~150 ms auto-makeup smoothing

        // Slow peak follower for Low Band level (Attack 50 ms, Release 6 dB/s)
        slowAttCoeff_ = 1.0f - std::exp(-1.0f / (0.050f * (float)sampleRate_));
        slowRelMult_  = std::pow(10.0f, -6.0f / (20.0f * (float)sampleRate_));

        // 3. SUB block: 30-55 Hz bandpass (f0 = 40.6202 Hz, Q = 1.6248) + 45 Hz bell (+3 dB, Q 1.2)
        const BiquadCoeffsDouble subBp = BiquadCoeffsDouble::bandpass(sampleRate_, 40.620192, 1.85);
        const BiquadCoeffsDouble subBell = BiquadCoeffsDouble::peak(sampleRate_, 45.0, 1.2, 3.0);
        for (int ch = 0; ch < kMaxChannels; ++ch)
        {
            subBp_[ch].setCoeffs(subBp);
            subBell_[ch].setCoeffs(subBell);
        }
        subDcR_ = std::exp(-2.0 * kPi * 18.0 / sampleRate_);


        // 4. SAT block: DC blocker + HP at 60 Hz + LP at 1.5 kHz (float precision)
        const float srFloat = static_cast<float>(sampleRate_);
        const BiquadCoeffsFloat satHp = BiquadCoeffsFloat::highpass(srFloat, 60.0f, 0.70710678f);
        const BiquadCoeffsFloat satLp = BiquadCoeffsFloat::lowpass(srFloat, 1500.0f, 0.70710678f);
        for (int ch = 0; ch < kMaxChannels; ++ch)
        {
            satDcBlocker_[ch].prepare(srFloat);
            satHp_[ch].setCoeffs(satHp);
            satLp_[ch].setCoeffs(satLp);
        }

        // 5. Parameter smoothers
        // 25 ms for IN GAIN and OUT; 50 ms for CURE, SUB, SAT and MIX; 2 ms for MONO SUB and BYPASS
        inGainSmoother_.setTime(25.0f, sampleRate_);
        outSmoother_.setTime(25.0f, sampleRate_);
        cureSmoother_.setTime(50.0f, sampleRate_);
        subSmoother_.setTime(50.0f, sampleRate_);
        satSmoother_.setTime(50.0f, sampleRate_);
        mixSmoother_.setTime(50.0f, sampleRate_);
        monoSubSmoother_.setTime(2.0f, sampleRate_);
        bypassSmoother_.setTime(2.0f, sampleRate_);

        // 6. Gain reduction meter (ballistics: ~0.3s hold, ~10 dB/s decay)
        grMeter_.prepare(sampleRate_);

        reset();
    }

    void reset() override
    {
        for (int ch = 0; ch < kMaxChannels; ++ch)
        {
            lr4Lp1_[ch].reset();
            lr4Lp2_[ch].reset();
            lr4Hp1_[ch].reset();
            lr4Hp2_[ch].reset();
            cureHp_[ch].reset();
            subBp_[ch].reset();
            subBell_[ch].reset();
            satDcBlocker_[ch].reset();
            satHp_[ch].reset();
            satLp_[ch].reset();
            satPrevIn_[ch] = 0.0f;
            subDcXPrev_[ch] = 0.0;
            subDcYPrev_[ch] = 0.0;
        }

        compEnv_ = 0.0f;
        compGain_ = 1.0f;
        autoMakeupGain_ = 1.0f;
        slowPeakEnv_ = mpc::dsp::dbToGain(-24.0f); // initial state -24.0 dBFS
        slowHoldSamples_ = 0;
        cureHpSubBlockCount_ = 0;
        grMeter_.snap(getNormalised(kCureGr));
        uiUpdateCounter_ = 0;
        lastSentGr_ = -1.0f;

        snapSmoothers();
        antiClickTotal_ = std::max(1, static_cast<int>(sampleRate_ * 0.015)); // 15 ms anti-click ramp
        antiClickPos_   = 0;
    }

    void setNormalised(int i, float norm)
    {
        mpc::Plugin::setNormalised(i, norm);
        if (i == kCureGr)
        {
            grMeter_.snap(norm);
        }
    }

    bool formatValue(int index, float plainValue, std::string& out) override
    {
        if (index == kCureGr)
        {
            char buf[32];
            float db = plainValue * 20.0f;
            if (db < 0.05f) std::snprintf(buf, sizeof(buf), "0.0 dB");
            else std::snprintf(buf, sizeof(buf), "-%.1f dB", (double)db);
            out = buf;
            return true;
        }
        return false;
    }

    void setProgram(int i)
    {
        if (i < 0 || i >= numPrograms()) return;
        mpc::Plugin::setProgram(i);

        // Notify MPC host so touchscreen controls and Q-Link displays update immediately
        for (int k = 0; k < numParams(); ++k)
        {
            notifyHostParameterChanged(k);
        }
        requestDisplayUpdate();
        // Smoothers and control-rate filter will glide smoothly to new preset values (click-free)
    }

    void process(mpc::ProcessContext& ctx) override
    {
        mpc::ScopedDenormalsOff denormalsOff;

        const int numFrames   = ctx.numFrames;
        const int numChannels = mpc::clamp(ctx.numOutputs, 0, kMaxChannels);

        // Update smoother targets from current parameter values
        cureSmoother_.setTarget(get(kCure));
        subSmoother_.setTarget(get(kSub));
        satSmoother_.setTarget(get(kSat));
        outSmoother_.setTarget(mpc::dsp::dbToGain(get(kOut)));
        inGainSmoother_.setTarget(mpc::dsp::dbToGain(get(kInGain)));
        monoSubSmoother_.setTarget(get(kMonoSub) >= 0.5f ? 1.0f : 0.0f);
        mixSmoother_.setTarget(get(kMix) * 0.01f);
        bypassSmoother_.setTarget(get(kBypass) >= 0.5f ? 1.0f : 0.0f);

        // Update block-rate CURE dynamic HP cutoff (20 Hz at CURE=0 to 35 Hz at CURE=100)
        const float targetCure = cureSmoother_.target();
        const double targetHpFreq = 20.0 + 15.0 * (mpc::dsp::clamp(targetCure * 0.01f, 0.0f, 1.0f));
        if (std::fabs(targetHpFreq - cureHpFreq_) > 0.05)
        {
            cureHpFreq_ = targetHpFreq;
            updateCureHp(cureHpFreq_);
        }

        // CURE compressor settings based on current target CURE value
        const float cureNorm = mpc::dsp::clamp(targetCure * 0.01f, 0.0f, 1.0f);
        const float compRatio = 1.5f + 4.5f * cureNorm; // 1.5:1 at 0% to 6:1 at 100%
        const float compSlope = 1.0f - (1.0f / compRatio);

        float maxGrDbInBlock = 0.0f;

        const float grNormPre = std::min(1.0f, std::max(0.0f, (1.0f - compGain_) * 4.0f));
        const float relMsPre = 100.0f + 300.0f * grNormPre;
        const float dynRelCoeff = 1.0f - std::exp(-1.0f / (static_cast<float>(sampleRate_) * (relMsPre * 0.001f)));

        for (int i = 0; i < numFrames; ++i)
        {
            // Smoothly interpolate CURE dynamic HPF coefficients per sample (control-rate smoothing)
            cureHp_[0].interpolateTowards(targetCureHpCoeffs_, 1.0 / 16.0);
            cureHp_[1].interpolateTowards(targetCureHpCoeffs_, 1.0 / 16.0);

            // Advance per-sample parameter smoothers
            const float inGainLinear = inGainSmoother_.process();
            const float outGainLinear = outSmoother_.process();
            const float subAmount = subSmoother_.process() * 0.01f;
            const float satAmount = satSmoother_.process() * 0.01f;
            const float monoSubAmount = monoSubSmoother_.process();
            const float mixAmount = mixSmoother_.process();
            const float bypassAmount = bypassSmoother_.process();
            (void)cureSmoother_.process();

            // Read inputs (in-place safe: read raw input before modifying output)
            const float dryL = (ctx.inputs != nullptr && ctx.numInputs > 0 && ctx.inputs[0] != nullptr)
                               ? ctx.inputs[0][i] : 0.0f;
            const float dryR = (ctx.inputs != nullptr && ctx.numInputs > 1 && ctx.inputs[1] != nullptr)
                               ? ctx.inputs[1][i] : dryL;

            // 1. Input stage: apply IN GAIN (stereo)
            const float inL = dryL * inGainLinear;
            const float inR = dryR * inGainLinear;

            // 2. Linkwitz-Riley 4th order (LR4) crossover at 90 Hz
            double lowL = lr4Lp2_[0].process(lr4Lp1_[0].process(static_cast<double>(inL)));
            double lowR = lr4Lp2_[1].process(lr4Lp1_[1].process(static_cast<double>(inR)));
            const double highL = lr4Hp2_[0].process(lr4Hp1_[0].process(static_cast<double>(inL)));
            const double highR = lr4Hp2_[1].process(lr4Hp1_[1].process(static_cast<double>(inR)));

            // 3. CURE block: dynamic High-Pass (20..35 Hz)
            lowL = cureHp_[0].process(lowL);
            lowR = cureHp_[1].process(lowR);

            // Peak level of Low Band after dynamic HPF, before compressor
            const float lowPeak = std::max(std::fabs(static_cast<float>(lowL)),
                                           std::fabs(static_cast<float>(lowR)));

            // 1. Slow Peak Follower: Attack ~50 ms, Hold 1.0 s, Release ~6 dB/s, Noise Floor -42 dBFS
            if (lowPeak > slowPeakEnv_)
            { 
                slowPeakEnv_ += slowAttCoeff_ * (lowPeak - slowPeakEnv_);
                slowHoldSamples_ = static_cast<int>(1.0 * sampleRate_);
            }
            else
            {
                if (slowHoldSamples_ > 0)
                {
                    --slowHoldSamples_;
                }
                else
                {
                    slowPeakEnv_ *= slowRelMult_;
                    if (slowPeakEnv_ < kNoiseFloorGain)
                        slowPeakEnv_ = kNoiseFloorGain;
                }
            }

            // 2. Fast envelope follower with Program-Dependent Release (100 ms .. 400 ms)

            if (lowPeak > compEnv_)
                compEnv_ += attCoeff_ * (lowPeak - compEnv_);
            else
                compEnv_ += dynRelCoeff * (lowPeak - compEnv_);

            // 3. Auto-Threshold: threshold_db = peak_low_band_db - 24.0 * (cure / 100.0)
            const float peakLowBandDb = std::max(kNoiseFloorDb, mpc::dsp::gainToDb(slowPeakEnv_, kNoiseFloorDb));
            const float compThresholdDb = peakLowBandDb - 24.0f * cureNorm;

            const float envDb = mpc::dsp::gainToDb(compEnv_, -120.0f);
            float targetGrGain = 1.0f;
            float targetMakeupGain = 1.0f;
            if (cureNorm > 0.001f)
            {
                constexpr float kKneeWidth = 6.0f;
                constexpr float kHalfKnee = kKneeWidth * 0.5f;
                const float overDb = envDb - compThresholdDb;
                if (overDb > -kHalfKnee)
                {
                    float effectiveOver = 0.0f;
                    if (overDb < kHalfKnee)
                    {
                        const float x = overDb + kHalfKnee;
                        effectiveOver = (x * x) / (2.0f * kKneeWidth);
                    }
                    else
                    {
                        effectiveOver = overDb;
                    }
                    const float grDb = -effectiveOver * compSlope;
                    targetGrGain = mpc::dsp::dbToGain(grDb);
                    targetMakeupGain = mpc::dsp::dbToGain(-grDb * 0.4f);
                }
                compGain_ += compSmootherCoeff_ * (targetGrGain - compGain_);
                autoMakeupGain_ += makeupSmootherCoeff_ * (targetMakeupGain - autoMakeupGain_);
            }
            else
            {
                // cure <= 0.1%: force gain reduction to 0.0 dB and smoothly return makeup to unity
                compGain_ = 1.0f;
                autoMakeupGain_ += makeupSmootherCoeff_ * (1.0f - autoMakeupGain_);
            }

            lowL *= (compGain_ * autoMakeupGain_);
            lowR *= (compGain_ * autoMakeupGain_);

            if (cureNorm > 0.001f && compGain_ < 1.0f)
            {
                const float currentGrDb = -mpc::dsp::gainToDb(compGain_, -120.0f);
                if (currentGrDb > maxGrDbInBlock) maxGrDbInBlock = currentGrDb;
            }

            // CURE protective soft-limiter at -3 dBFS
            float lowLf = softLimitMinus3dB(static_cast<float>(lowL));
            float lowRf = softLimitMinus3dB(static_cast<float>(lowR));

            // MONO SUB (if enabled, smoothly sum Low Band to mono)
            if (monoSubAmount > 0.0f)
            {
                const float monoSignal = 0.5f * (lowLf + lowRf);
                lowLf = lowLf + monoSubAmount * (monoSignal - lowLf);
                lowRf = lowRf + monoSubAmount * (monoSignal - lowRf);
            }

            // 4. SUB block: parallel path inside Low Band (crossover-safe phase alignment)
            // 30-55 Hz bandpass -> 45 Hz bell (+3 dB, Q 1.2) -> 18 Hz DC blocker -> 48 Hz Allpass -> tanh limiter
            const double dryLowL = static_cast<double>(lowLf);
            const double dryLowR = static_cast<double>(lowRf);

            const double subRawL = subBell_[0].process(subBp_[0].process(dryLowL));
            const double subRawR = subBell_[1].process(subBp_[1].process(dryLowR));

            const double subDcOutL = subRawL - subDcXPrev_[0] + subDcR_ * subDcYPrev_[0];
            subDcXPrev_[0] = subRawL;
            subDcYPrev_[0] = subDcOutL;

            const double subDcOutR = subRawR - subDcXPrev_[1] + subDcR_ * subDcYPrev_[1];
            subDcXPrev_[1] = subRawR;
            subDcYPrev_[1] = subDcOutR;




            const float subOutL = fastTanh(static_cast<float>(subDcOutL));
            const float subOutR = fastTanh(static_cast<float>(subDcOutR));

            // Mix back into Low Band with auto-gain compensation
            const float subComp = 1.0f / (1.0f + 0.35f * subAmount);
            lowLf = (lowLf + subAmount * subOutL) * subComp;
            lowRf = (lowRf + subAmount * subOutR) * subComp;

            // 5. SAT block: parallel path for entire signal (Low + High)
            // 1st-order ADAA waveshaper: f(x) = tanh(u) + 0.1*x^2, DC blocker, HP 60 Hz, LP 1.5 kHz (float)
            const float satDrive = 1.0f + 2.0f * satAmount;

            const float satShapedL = adaaSat(inL, satPrevIn_[0], satDrive);
            satPrevIn_[0] = inL;

            const float satShapedR = adaaSat(inR, satPrevIn_[1], satDrive);
            satPrevIn_[1] = inR;

            const float satDcL = satDcBlocker_[0].process(satShapedL);
            const float satDcR = satDcBlocker_[1].process(satShapedR);

            const float satFilteredL = satLp_[0].process(satHp_[0].process(satDcL));
            const float satFilteredR = satLp_[1].process(satHp_[1].process(satDcR));

            const float satOutL = satAmount * satFilteredL;
            const float satOutR = satAmount * satFilteredR;

            // 6. Output stage: sum Low Band + High Band + SAT
            const float wetL = lowLf + static_cast<float>(highL) + satOutL;
            const float wetR = lowRf + static_cast<float>(highR) + satOutR;

            // MIX (dry/wet)
            const float mixedL = dryL + mixAmount * (wetL - dryL);
            const float mixedR = dryR + mixAmount * (wetR - dryR);

            // OUT gain (-24..+12 dB)
            const float gainedL = mixedL * outGainLinear;
            const float gainedR = mixedR * outGainLinear;

            // Final protective soft-clipper: Channel-Linked tanh on peaks above -0.5 dBFS (0.94406f)
            constexpr float kClipLimit  = 0.944060876f; // -0.5 dBFS
            constexpr float kClipMargin = 1.0f - kClipLimit;

            const float peak = std::max(std::fabs(gainedL), std::fabs(gainedR));
            float clipGain = 1.0f;
            if (peak > kClipLimit)
            {
                const float clippedPeak = kClipLimit + kClipMargin * fastTanh((peak - kClipLimit) / kClipMargin);
                clipGain = clippedPeak / peak;
            }

            const float processedL = gainedL * clipGain;
            const float processedR = gainedR * clipGain;

            // BYPASS: smooth transition to dry input signal when active
            const float outFinalL = processedL + bypassAmount * (dryL - processedL);
            const float outFinalR = processedR + bypassAmount * (dryR - processedR);

            float antiClickGain = 1.0f;
            if (antiClickPos_ < antiClickTotal_)
            {
                antiClickGain = static_cast<float>(antiClickPos_) / static_cast<float>(antiClickTotal_);
                ++antiClickPos_;
            }

            if (numChannels > 0 && ctx.outputs[0] != nullptr)
                ctx.outputs[0][i] = outFinalL * antiClickGain;
            if (numChannels > 1 && ctx.outputs[1] != nullptr)
                ctx.outputs[1][i] = outFinalR * antiClickGain;
        }

        // Update CURE GR ballistic meter
        grMeter_.push(maxGrDbInBlock, numFrames);
        const float currentGr = grMeter_.value01();
        values_[kCureGr]->store(currentGr, std::memory_order_relaxed);

        // Throttle UI notification to ~20-30 updates per second (1500-2200 samples)
        uiUpdateCounter_ += numFrames;
        const int updateThreshold = static_cast<int>(sampleRate_ * 0.04); // ~25 Hz
        if (uiUpdateCounter_ >= updateThreshold)
        {
            uiUpdateCounter_ = 0;
            if (std::fabs(currentGr - lastSentGr_) > 0.005f || (currentGr == 0.0f && lastSentGr_ != 0.0f))
            {
                lastSentGr_ = currentGr;
                notifyHostParameterChanged(kCureGr);
            }
        }
    }

    void parameterChanged(int index, float plainValue) override
    {
        (void)index; (void)plainValue;
    }

private:
    static mpc::PluginInfo makeInfo()
    {
        mpc::PluginInfo info;
        info.name         = "Narkina Sub";
        info.vendor       = "DLKRaw";
        info.uniqueId     = MPC_FOURCC(kUid[0], kUid[1], kUid[2], kUid[3]);
        info.version      = 1000;
        info.isInstrument = false;
        info.numInputs    = 2;
        info.numOutputs   = 2;
        info.tailSamples  = 1;
        return info;
    }

    void updateCureHp(double hz)
    {
        targetCureHpCoeffs_ = BiquadCoeffsDouble::highpass(sampleRate_, hz, 0.7071067811865475);
    }

    void snapSmoothers()
    {
        cureSmoother_.snap(get(kCure));
        subSmoother_.snap(get(kSub));
        satSmoother_.snap(get(kSat));
        outSmoother_.snap(mpc::dsp::dbToGain(get(kOut)));
        inGainSmoother_.snap(mpc::dsp::dbToGain(get(kInGain)));
        monoSubSmoother_.snap(get(kMonoSub) >= 0.5f ? 1.0f : 0.0f);
        mixSmoother_.snap(get(kMix) * 0.01f);
        bypassSmoother_.snap(get(kBypass) >= 0.5f ? 1.0f : 0.0f);

        cureHpFreq_ = 20.0 + 15.0 * (mpc::dsp::clamp(get(kCure) * 0.01f, 0.0f, 1.0f));
        targetCureHpCoeffs_ = BiquadCoeffsDouble::highpass(sampleRate_, cureHpFreq_, 0.7071067811865475);
        for (int ch = 0; ch < kMaxChannels; ++ch)
            cureHp_[ch].setCoeffs(targetCureHpCoeffs_);
    }

    static constexpr char kUid[5] = "NKSb";
    int antiClickPos_   = 0;
    int antiClickTotal_ = 1;

    // Filter states (double precision)
    BiquadDouble lr4Lp1_[kMaxChannels];
    BiquadDouble lr4Lp2_[kMaxChannels];
    BiquadDouble lr4Hp1_[kMaxChannels];
    BiquadDouble lr4Hp2_[kMaxChannels];

    BiquadDouble       cureHp_[kMaxChannels];
    BiquadCoeffsDouble targetCureHpCoeffs_;
    double             cureHpFreq_ = 20.0;
    int                cureHpSubBlockCount_ = 0;

    BiquadDouble subBp_[kMaxChannels];
    BiquadDouble subBell_[kMaxChannels];
    double       subDcR_ = 0.9974;

    double       subDcXPrev_[kMaxChannels] = {0.0, 0.0};
    double       subDcYPrev_[kMaxChannels] = {0.0, 0.0};


    // SAT chain filters (float precision > 200 Hz) and ADAA state
    DcBlockerFloat satDcBlocker_[kMaxChannels];
    BiquadFloat    satHp_[kMaxChannels];
    BiquadFloat    satLp_[kMaxChannels];
    float          satPrevIn_[kMaxChannels] = {0.0f, 0.0f};

    static constexpr float kNoiseFloorDb   = -42.0f;
    static constexpr float kNoiseFloorGain = 0.0079432823f;

    // Compressor envelope, gain & auto-makeup
    float compEnv_             = 0.0f;
    float compGain_            = 1.0f;
    float autoMakeupGain_      = 1.0f;
    float attCoeff_            = 0.05f;
    float compSmootherCoeff_   = 0.01f;
    float makeupSmootherCoeff_ = 0.001f;

    // Slow peak follower for CURE auto-threshold
    float slowPeakEnv_        = 0.0630957f; // -24.0 dBFS
    int   slowHoldSamples_    = 0;
    float slowAttCoeff_       = 0.05f;
    float slowRelMult_        = 0.9999f;

    // Parameter smoothers
    mpc::dsp::Smoother inGainSmoother_;
    mpc::dsp::Smoother outSmoother_;
    mpc::dsp::Smoother cureSmoother_;
    mpc::dsp::Smoother subSmoother_;
    mpc::dsp::Smoother satSmoother_;
    mpc::dsp::Smoother monoSubSmoother_;
    mpc::dsp::Smoother mixSmoother_;
    mpc::dsp::Smoother bypassSmoother_;

    mpc::dsp::GrMeter grMeter_;
    int   uiUpdateCounter_ = 0;
    float lastSentGr_      = -1.0f;

    double sampleRate_ = 44100.0;
};

MPC_PLUGIN_ENTRY(SubBassDoctor)

