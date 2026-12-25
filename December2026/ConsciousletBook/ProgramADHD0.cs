// ADHD as a smoothness fault in the four-band memory. Immutable data, pure functions, hash-based random numbers.
//
// D. P. Ghosh, 25 Dec 2026: "ADHD has this smoothness problem." Builds on TimescaleBandsCheck: the memory kernel
// K(t) = t^(-1/2) (Riesz, fractional integration of order 1/2) is split by decay rate into four smooth tiers with cuts at
// 2 s, 90 s and 600 s (sensory, thalamic-loop episode, basal ganglia, neocortex; the author's hypothesis).
//
// Faults are changes in tier gains, or a jagged (age-bin) hand-off. Signatures compared with the ADHD literature:
//   S1. reaction-time (RT) fluctuation: excess relative power in Slow-4, 0.027-0.073 Hz (Castellanos et al. 2005;
//       Di Martino et al. 2008), and higher RT variability;
//   S2. steeper delay discounting (Jackson and MacKillop 2016, d = 0.43).
// Model of RT: readiness r(t) = (K_eff * w)(t), w white noise sampled every 0.1 s; one trial every 2 s, RT_n = r(t_n).
// Healthy readiness is 1/f-like noise (the Riesz kernel of order 1/2 gives power ~ 1/f).
using System.Collections.Immutable;
using System.Numerics;

const double Dt = 0.1;
const double KernelSpan = 3600;     // one hour of memory
const double Session = 3 * 3600;    // three hours, the first discarded as warm-up
const double Trial = 2.0;
const int Sessions = 20;
var nk = (int)(KernelSpan / Dt);
var ns = (int)(Session / Dt);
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
var ageTiers = Enumerable.Range(0, 4).Select(i => ages.Select(t => cuts.Count(c => t >= c) == i ? mix.Kernel(t) : 0).ToImmutableArray()).ToImmutableArray();

var faults = ImmutableArray.Create(
    new Fault("Healthy", ImmutableArray.Create(1.0, 1.0, 1.0, 1.0), false),
    new Fault("F1 episode tier over-weighted (x1.3)", ImmutableArray.Create(1.0, 1.3, 1.0, 1.0), false),
    new Fault("F2 episode tier weak (x0.5)", ImmutableArray.Create(1.0, 0.5, 1.0, 1.0), false),
    new Fault("F3 slow tiers weak (x0.5, x0.5)", ImmutableArray.Create(1.0, 1.0, 0.5, 0.5), false),
    new Fault("F4 F1 + F3 (fast-slow imbalance)", ImmutableArray.Create(1.0, 1.3, 0.5, 0.5), false),
    new Fault("F5 jagged hand-off (age bins, +-10%)", ImmutableArray.Create(1.1, 0.9, 1.1, 0.9), true),
    new Fault("F6 smooth split, +-10% mismatch", ImmutableArray.Create(1.1, 0.9, 1.1, 0.9), false));
ImmutableArray<double> Kernel(Fault f) =>
    Enumerable.Range(0, nk).Select(j => Enumerable.Range(0, 4).Sum(i => f.Gains[i] * (f.Jagged ? ageTiers : tiers)[i][j])).ToImmutableArray();
var kernels = faults.Select(Kernel).ToImmutableArray();

// ---------------------------------------------------------------------------------------------
Console.WriteLine("1. Readiness power spectrum relative to healthy, |K_fault(f)|^2 / |K_healthy(f)|^2 (exact, from the kernels)");
var freqsShow = ImmutableArray.Create(0.003, 0.01, 0.02, 0.044, 0.1, 0.25, 0.5, 1.0, 2.0);
Console.WriteLine("      fault                                  " + string.Join("", freqsShow.Select(f => $"{f}Hz".PadLeft(9))) + "   peak excess at");
var kSpec = kernels.Select(k => Fourier.KernelSpectrum(k)).ToImmutableArray();
var m = kSpec[0].Length * 2;
double FreqOf(int i) => i / (m * Dt);
int BinOf(double f) => (int)Math.Round(f * m * Dt);
var peaks = ImmutableArray.CreateBuilder<double>();
for (var fi = 0; fi < faults.Length; fi++)
{
    var ratio = Enumerable.Range(0, kSpec[0].Length).Select(i => kSpec[fi][i] / kSpec[0][i]).ToImmutableArray();
    var range = Enumerable.Range(BinOf(0.002), BinOf(4.0) - BinOf(0.002)).ToImmutableArray();
    var peak = range.MaxBy(i => ratio[i]);
    peaks.Add(FreqOf(peak));
    Console.WriteLine($"      {faults[fi].Name,-38} " + string.Join("", freqsShow.Select(f => ratio[BinOf(f)].ToString("F3").PadLeft(9))) +
                      (fi == 0 ? "" : $"   {FreqOf(peak):F4} Hz (x{ratio[peak]:F2})"));
}
checks.Add(new("Prediction: an over-weighted episode tier (F1) puts its largest excess inside Slow-4 (0.027-0.073 Hz)", peaks[1] >= 0.027 && peaks[1] <= 0.073));
Console.WriteLine("   (the rate cuts 1/2 s, 1/90 s, 1/600 s correspond to f = s/2pi = 0.080, 0.0018 and 0.00027 Hz)");
Console.WriteLine();

// ---------------------------------------------------------------------------------------------
Console.WriteLine($"2. Simulated reaction times: one trial every {Trial} s, {Sessions} sessions of 2 h after a 1 h warm-up");
Console.WriteLine("      fault                                  RT sd / healthy   Slow-5 share   Slow-4 share   Slow-3 share   (shares of 0.01-0.25 Hz power)");
var stride = (int)(Trial / Dt);
var warm = (int)(3600 / Dt);
var sessions = Enumerable.Range(0, Sessions).AsParallel().AsOrdered().Select(sIdx =>
{
    var w = Enumerable.Range(0, ns).Select(i => Rng.Gauss((ulong)(100 + sIdx), i)).ToImmutableArray();
    return kernels.Select(k =>
    {
        var r = Fourier.CausalConvolve(w, k);
        return Enumerable.Range(0, (ns - warm) / stride).Select(n => r[warm + n * stride]).ToImmutableArray();
    }).ToImmutableArray();
}).ToImmutableArray();
var rows = ImmutableArray.CreateBuilder<(double Sd, double S5, double S4, double S3)>();
for (var fi = 0; fi < faults.Length; fi++)
{
    var series = sessions.Select(s => s[fi]).ToImmutableArray();
    var sd = series.Average(x => { var mu = x.Average(); return Math.Sqrt(x.Sum(v => (v - mu) * (v - mu)) / x.Length); });
    var specs = series.Select(Fourier.PowerSpectrum).ToImmutableArray();
    var len = specs[0].Length;
    var avg = Enumerable.Range(0, len).Select(i => specs.Average(sp => sp[i])).ToImmutableArray();
    double F(int i) => i / (2.0 * len * Trial);
    double Band(double lo, double hi) => Enumerable.Range(1, len - 1).Where(i => F(i) >= lo && F(i) < hi).Sum(i => avg[i]);
    var total = Band(0.01, 0.25);
    rows.Add((sd, Band(0.010, 0.027) / total, Band(0.027, 0.073) / total, Band(0.073, 0.198) / total));
    // Paired comparison with healthy, session by session (same noise): mean difference in Slow-4 share and its standard error.
    double Share(ImmutableArray<double> sp, double lo, double hi)
    {
        double G(int i) => i / (2.0 * sp.Length * Trial);
        var tot = Enumerable.Range(1, sp.Length - 1).Where(i => G(i) >= 0.01 && G(i) < 0.25).Sum(i => sp[i]);
        return Enumerable.Range(1, sp.Length - 1).Where(i => G(i) >= lo && G(i) < hi).Sum(i => sp[i]) / tot;
    }
    var diffs = Enumerable.Range(0, Sessions).Select(si => Share(Fourier.PowerSpectrum(sessions[si][fi]), 0.027, 0.073) - Share(Fourier.PowerSpectrum(sessions[si][0]), 0.027, 0.073)).ToImmutableArray();
    var md = diffs.Average();
    var se = Math.Sqrt(diffs.Sum(d => (d - md) * (d - md)) / (Sessions - 1) / Sessions);
    Console.WriteLine($"      {faults[fi].Name,-38} {sd / rows[0].Sd,15:F3} {rows[fi].S5,14:F3} {rows[fi].S4,14:F3} {rows[fi].S3,14:F3}" +
                      (fi == 0 ? "" : $"   Slow-4 change {md:+0.0000;-0.0000} +- {se:F4} (paired SE)"));
}
var res = rows.ToImmutable();
checks.Add(new("Prediction: some single-tier fault raises both RT variability and the Slow-4 share", Enumerable.Range(1, 4).Any(i => res[i].Sd > res[0].Sd && res[i].S4 > res[0].S4)));
Console.WriteLine();

// ---------------------------------------------------------------------------------------------
Console.WriteLine("3. Delay discounting: value of a reward delayed by D, read from the memory trace, relative to healthy");
var delays = ImmutableArray.Create(1.0, 10.0, 60.0, 300.0, 1800.0);
Console.WriteLine("      fault                                  " + string.Join("", delays.Select(d => $"D={d}s".PadLeft(10))) + "   value at 300 s / value at 1 s");
var steep = ImmutableArray.CreateBuilder<double>();
for (var fi = 0; fi < faults.Length; fi++)
{
    double V(int f, double d) => kernels[f][(int)Math.Round(d / Dt) - 1];
    var rel = delays.Select(d => V(fi, d) / V(0, d)).ToImmutableArray();
    var slope = V(fi, 300) / V(fi, 1);
    steep.Add(slope);
    Console.WriteLine($"      {faults[fi].Name,-38} " + string.Join("", rel.Select(v => v.ToString("F3").PadLeft(10))) + $"   {slope,10:F4}");
}
checks.Add(new("Weak slow tiers steepen discounting (F3, F4 below healthy on the 300 s / 1 s ratio)", steep[3] < steep[0] && steep[4] < steep[0]));
Console.WriteLine("   note: discounting read straight from the trace is steeper by construction when slow tiers are weak; it is a consistency check, not a test.");
Console.WriteLine();

Console.WriteLine("4. Which fault matches all three ADHD signatures (higher RT sd, higher Slow-4 share, steeper discounting)?");
for (var fi = 1; fi < faults.Length; fi++)
{
    var a = res[fi].Sd > res[0].Sd; var b = res[fi].S4 > res[0].S4; var c = steep[fi] < steep[0] * 0.999;
    Console.WriteLine($"      {faults[fi].Name,-38} RT sd {(a ? "up" : "not up"),-7} Slow-4 {(b ? "up" : "not up"),-7} discounting {(c ? "steeper" : "not steeper"),-12} {(a && b && c ? "<- all three" : "")}");
}
var anyAll = Enumerable.Range(1, faults.Length - 1).Any(fi => res[fi].Sd > res[0].Sd && res[fi].S4 > res[0].S4 && steep[fi] < steep[0] * 0.999);
checks.Add(new("Prediction: at least one fault reproduces all three signatures", anyAll));
Console.WriteLine();

var all = checks.ToImmutable();
foreach (var c in all) Console.WriteLine($"   [{(c.Passed ? "pass" : "FAIL")}] {c.Name}");
Console.WriteLine($"{all.Count(c => c.Passed)}/{all.Length} checks passed");

record Fault(string Name, ImmutableArray<double> Gains, bool Jagged);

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
