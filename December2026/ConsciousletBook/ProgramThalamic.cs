// The thalamic reticular nucleus (TRN) as the balancer of the episode tier. Immutable data, pure functions, hash-based
// random numbers.
//
// D. P. Ghosh, 25 Dec 2026: "Imbalance between tiers: find any location in the brain for balance responsibility",
// then "Thalamic reticular nucleus maybe. Check". Builds on AdhdBandsCheck, where only an over-weighted episode tier
// (2-90 s band, gain 1.3) gave all three ADHD signatures.
//
// Model. The four tiers of the Riesz memory (cuts 2 s, 90 s, 600 s) give readiness r(t) = sum_i g_i(t) y_i(t),
// y_i = tier_i * w (w white noise). The episode tier is driven 1.3 times too strongly; the TRN gates it.
// The TRN estimates the episode tier's power relative to the sensory tier with a leaky average of time constant Tc
// and sets the gate so that the ratio moves toward its healthy value:
//     g2(t) = 1.3 * (R* / R(t))^(kappa/2),   R(t) = <(1.3 y2)^2>_Tc / <y1^2>_Tc,   R* = healthy ratio
// kappa = 1 is full correction, kappa = 0 is no TRN, kappa = 0.5 is a weakened TRN (cf. Ptchd1 mice: about 25% weaker
// thalamic inhibition, Wells et al. 2016). Reaction times are read every 2 s as in AdhdBandsCheck.
using System.Collections.Immutable;
using System.Numerics;

const double Dt = 0.1;
const double KernelSpan = 3600;
const double Session = 3 * 3600;
const double Trial = 2.0;
const int Sessions = 20;
const double Drive = 1.3;
var nk = (int)(KernelSpan / Dt);
var ns = (int)(Session / Dt);
var warm = (int)(3600 / Dt);
var stride = (int)(Trial / Dt);
var cuts = ImmutableArray.Create(2.0, 90.0, 600.0);
var checks = ImmutableArray.CreateBuilder<Check>();

var ages = Enumerable.Range(0, nk).Select(i => (i + 1) * Dt).ToImmutableArray();
var mix = Mixture.Create(0.5, uLo: Math.Log(1e-12), uHi: Math.Log(1e3), k: 131);
double Step(double u, double cut) => 1 / (1 + Math.Exp((u - Math.Log(1 / cut)) / 0.5));
ImmutableArray<double> Soft(double s)
{
    var st = cuts.Select(c => Step(Math.Log(s), c)).ToImmutableArray();
    return Enumerable.Range(0, 4).Select(i => (i == 0 ? 1 : st[i - 1]) - (i == 3 ? 0 : st[i])).ToImmutableArray();
}
var tiers = Enumerable.Range(0, 4).Select(i => ages.Select(t => mix.Kernel(t, s => Soft(s)[i])).ToImmutableArray()).ToImmutableArray();

// Tier outputs per session (computed once, combined under each gate).
var outputs = Enumerable.Range(0, Sessions).AsParallel().AsOrdered().Select(sIdx =>
{
    var w = Enumerable.Range(0, ns).Select(i => Rng.Gauss((ulong)(100 + sIdx), i)).ToImmutableArray();
    return tiers.Select(k => Fourier.CausalConvolve(w, k)).ToImmutableArray();
}).ToImmutableArray();

// Healthy power ratio R* = <y2^2>/<y1^2> over all sessions after warm-up.
double MeanSq(ImmutableArray<double> y) => Enumerable.Range(warm, ns - warm).Average(i => y[i] * y[i]);
var rStar = outputs.Average(o => MeanSq(o[1])) / outputs.Average(o => MeanSq(o[0]));

// Leaky average with time constant tc (seconds), started from the long-run mean so the warm-up is not a transient.
ImmutableArray<double> Leaky(ImmutableArray<double> x, double tc, double start)
{
    var a = Math.Exp(-Dt / tc);
    return x.Aggregate((v: start, acc: ImmutableList<double>.Empty), (st, xi) => { var v = a * st.v + (1 - a) * xi; return (v, st.acc.Add(v)); }).acc.ToImmutableArray();
}

ImmutableArray<double> Gate(ImmutableArray<ImmutableArray<double>> o, double kappa, double tc)
{
    if (kappa == 0) return ImmutableArray.CreateRange(Enumerable.Repeat(Drive, ns));
    var p2 = Leaky(o[1].Select(v => Drive * Drive * v * v).ToImmutableArray(), tc, Drive * Drive * MeanSq(o[1]));
    var p1 = Leaky(o[0].Select(v => v * v).ToImmutableArray(), tc, MeanSq(o[0]));
    return Enumerable.Range(0, ns).Select(i => Drive * Math.Pow(rStar / (p2[i] / p1[i]), kappa / 2)).ToImmutableArray();
}

(double Sd, double S4, double MeanG, double SdG, ImmutableArray<double> Avg) Measure(Func<ImmutableArray<ImmutableArray<double>>, ImmutableArray<double>> gate)
{
    var per = outputs.AsParallel().AsOrdered().Select(o =>
    {
        var g = gate(o);
        var rt = Enumerable.Range(0, (ns - warm) / stride).Select(n => { var i = warm + n * stride; return o[0][i] + g[i] * o[1][i] + o[2][i] + o[3][i]; }).ToImmutableArray();
        var mu = rt.Average();
        var sd = Math.Sqrt(rt.Sum(v => (v - mu) * (v - mu)) / rt.Length);
        var gs = Enumerable.Range(warm, ns - warm).Select(i => g[i]).ToImmutableArray();
        var gm = gs.Average();
        return (sd, spec: Fourier.PowerSpectrum(rt), gm, gsd: Math.Sqrt(gs.Average(v => (v - gm) * (v - gm))));
    }).ToImmutableArray();
    var len = per[0].spec.Length;
    var avg = Enumerable.Range(0, len).Select(i => per.Average(p => p.spec[i])).ToImmutableArray();
    double F(int i) => i / (2.0 * len * Trial);
    double Band(double lo, double hi) => Enumerable.Range(1, len - 1).Where(i => F(i) >= lo && F(i) < hi).Sum(i => avg[i]);
    return (per.Average(p => p.sd), Band(0.027, 0.073) / Band(0.01, 0.25), per.Average(p => p.gm), per.Average(p => p.gsd), avg);
}

var healthy = Measure(_ => ImmutableArray.CreateRange(Enumerable.Repeat(1.0, ns)));
var noTrn = Measure(o => Gate(o, 0, 1));
Console.WriteLine($"Healthy episode/sensory power ratio R* = {rStar:F3}. Episode tier driven x{Drive}.");
Console.WriteLine();
Console.WriteLine("1. TRN gate on the episode tier: mean gate, gate wobble, reaction-time spread and Slow-4 share (healthy = 1, 0.273)");
Console.WriteLine("      TRN                     Tc (s)   mean gate   gate sd   RT sd / healthy   Slow-4 share   peak of RT spectrum / healthy");
string PeakText((double Sd, double S4, double MeanG, double SdG, ImmutableArray<double> Avg) r)
{
    var len = r.Avg.Length;
    double F(int i) => i / (2.0 * len * Trial);
    var ks = Enumerable.Range(1, len - 1).Where(i => F(i) >= 0.005 && F(i) < 0.25).ToImmutableArray();
    // smooth ratio over 9 bins to suppress periodogram noise
    double Sm(ImmutableArray<double> a, int i) => Enumerable.Range(Math.Max(1, i - 4), 9).Where(j => j < len).Average(j => a[j]);
    var best = ks.MaxBy(i => Sm(r.Avg, i) / Sm(healthy.Avg, i));
    return $"{F(best):F3} Hz (x{Sm(r.Avg, best) / Sm(healthy.Avg, best):F2})";
}
Console.WriteLine($"      {"none (kappa 0)",-22} {"-",7} {noTrn.MeanG,10:F3} {noTrn.SdG,9:F3} {noTrn.Sd / healthy.Sd,17:F3} {noTrn.S4,14:F3}   {PeakText(noTrn)}");
var grid = ImmutableDictionary.CreateBuilder<(double, double), (double Sd, double S4, double MeanG, double SdG, ImmutableArray<double> Avg)>();
foreach (var kappa in ImmutableArray.Create(0.5, 1.0))
    foreach (var tc in ImmutableArray.Create(20.0, 100.0, 500.0))
    {
        var r = Measure(o => Gate(o, kappa, tc));
        grid[(kappa, tc)] = r;
        var name = kappa == 1 ? "full (kappa 1)" : "weakened (kappa 0.5)";
        Console.WriteLine($"      {name,-22} {tc,7:F0} {r.MeanG,10:F3} {r.SdG,9:F3} {r.Sd / healthy.Sd,17:F3} {r.S4,14:F3}   {PeakText(r)}");
    }
var g = grid.ToImmutable();
Console.WriteLine();

checks.Add(new("Prediction: a full, slow TRN loop (kappa 1, Tc 500 s) restores RT spread and Slow-4 share to within 2% of healthy",
    Math.Abs(g[(1.0, 500.0)].Sd / healthy.Sd - 1) < 0.02 && Math.Abs(g[(1.0, 500.0)].S4 / healthy.S4 - 1) < 0.02));
checks.Add(new("Prediction: a weakened TRN (kappa 0.5) leaves the episode tier over-weighted (mean gate > 1.1) at every Tc",
    ImmutableArray.Create(20.0, 100.0, 500.0).All(tc => g[(0.5, tc)].MeanG > 1.1)));
checks.Add(new("Prediction: a fast, noisy TRN loop (kappa 1, Tc 20 s) raises the Slow-4 share above healthy (gate wobble)",
    g[(1.0, 20.0)].S4 > healthy.S4));

Console.WriteLine("2. Correction achieved: share of the excess RT spread removed, (noTRN - gated) / (noTRN - healthy)");
foreach (var kv in g.OrderBy(k => k.Key.Item1).ThenBy(k => k.Key.Item2))
    Console.WriteLine($"      kappa {kv.Key.Item1:F1}, Tc {kv.Key.Item2,4:F0} s: {(noTrn.Sd - kv.Value.Sd) / (noTrn.Sd - healthy.Sd),6:F2}");
Console.WriteLine();

var all = checks.ToImmutable();
foreach (var c in all) Console.WriteLine($"   [{(c.Passed ? "pass" : "FAIL")}] {c.Name}");
Console.WriteLine($"{all.Count(c => c.Passed)}/{all.Length} checks passed");

// =============================================================================================
record Check(string Name, bool Passed);

sealed record Mixture(ImmutableArray<double> Rates, ImmutableArray<double> Weights)
{
    // Trapezoid in u = ln s of (1/Gamma(1-alpha)) s^(1-alpha) e^(-s t).
    public static Mixture Create(double alpha, double uLo, double uHi, int k)
    {
        var h = (uHi - uLo) / (k - 1);
        var rates = Enumerable.Range(0, k).Select(i => Math.Exp(uLo + i * h)).ToImmutableArray();
        return new(rates, rates.Select((s, i) => (i == 0 || i == k - 1 ? 0.5 : 1.0) * h * Math.Pow(s, 1 - alpha) / Gamma(1 - alpha)).ToImmutableArray());
    }
    public double Kernel(double t) => Kernel(t, _ => 1.0);
    public double Kernel(double t, Func<double, double> share)
    {
        var sum = 0.0;
        for (var k = 0; k < Rates.Length; k++) sum += share(Rates[k]) * Weights[k] * Math.Exp(-Rates[k] * t);
        return sum;
    }
    static double Gamma(double x)
    {
        if (x < 0.5) return Math.PI / (Math.Sin(Math.PI * x) * Gamma(1 - x));
        double[] c = { 0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
                       12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7 };
        x -= 1;
        var a = c[0]; var t = x + 7.5;
        for (var i = 1; i < 9; i++) a += c[i] / (x + i);
        return Math.Sqrt(2 * Math.PI) * Math.Pow(t, x + 0.5) * Math.Exp(-t) * a;
    }
}

static class Rng
{
    static ulong Mix(ulong z)
    {
        z += 0x9E3779B97F4A7C15UL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
        return z ^ (z >> 31);
    }
    public static double Uniform(ulong seed, long i) => (Mix(Mix(seed) ^ Mix((ulong)i)) >> 11) * (1.0 / (1UL << 53));
    public static double Gauss(ulong seed, long i) =>
        Math.Sqrt(-2 * Math.Log(Math.Max(Uniform(seed, 2 * i), 1e-300))) * Math.Cos(2 * Math.PI * Uniform(seed, 2 * i + 1));
}

static class Stats
{
    public static double Slope(ImmutableArray<(double X, double Y)> p)
    {
        var mx = p.Average(v => v.X); var my = p.Average(v => v.Y);
        return p.Sum(v => (v.X - mx) * (v.Y - my)) / p.Sum(v => (v.X - mx) * (v.X - mx));
    }
}

static class Fourier
{
    // Iterative radix-2 FFT on a private copy; the inputs and outputs are immutable.
    static Complex[] Fft(Complex[] input, bool inverse)
    {
        var a = (Complex[])input.Clone();
        var n = a.Length;
        for (int i = 1, j = 0; i < n; i++)
        {
            var bit = n >> 1;
            for (; (j & bit) != 0; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) (a[i], a[j]) = (a[j], a[i]);
        }
        for (var len = 2; len <= n; len <<= 1)
        {
            var w = Complex.FromPolarCoordinates(1, (inverse ? 2 : -2) * Math.PI / len);
            for (var i = 0; i < n; i += len)
            {
                var wk = Complex.One;
                for (var k = 0; k < len / 2; k++)
                {
                    var u = a[i + k]; var v = a[i + k + len / 2] * wk;
                    a[i + k] = u + v; a[i + k + len / 2] = u - v;
                    wk *= w;
                }
            }
        }
        return a;
    }
    static int Pow2(int m) { var p = 1; while (p < m) p <<= 1; return p; }

    public static ImmutableArray<double> CausalConvolve(ImmutableArray<double> x, ImmutableArray<double> k)
    {
        var m = Pow2(x.Length + k.Length);
        var fx = Fft(Enumerable.Range(0, m).Select(i => new Complex(i < x.Length ? x[i] : 0, 0)).ToArray(), false);
        var fk = Fft(Enumerable.Range(0, m).Select(i => new Complex(i < k.Length ? k[i] : 0, 0)).ToArray(), false);
        var y = Fft(fx.Zip(fk, (a, b) => a * b).ToArray(), true);
        return y.Take(x.Length).Select(c => c.Real / m).ToImmutableArray();
    }
    // |K(f)|^2 of a causal kernel, zero-padded to 4x its length; one-sided.
    public static ImmutableArray<double> KernelSpectrum(ImmutableArray<double> k)
    {
        var m = Pow2(4 * k.Length);
        var f = Fft(Enumerable.Range(0, m).Select(i => new Complex(i < k.Length ? k[i] : 0, 0)).ToArray(), false);
        return f.Take(m / 2).Select(c => c.Magnitude * c.Magnitude).ToImmutableArray();
    }
    // One-sided periodogram (Hann window) of a real signal, zero-padded to a power of two.
    public static ImmutableArray<double> PowerSpectrum(ImmutableArray<double> x)
    {
        var m = Pow2(x.Length);
        var f = Fft(Enumerable.Range(0, m).Select(i => new Complex(i < x.Length ? x[i] * (0.5 - 0.5 * Math.Cos(2 * Math.PI * i / x.Length)) : 0, 0)).ToArray(), false);
        return f.Take(m / 2).Select(c => c.Magnitude * c.Magnitude).ToImmutableArray();
    }
}
