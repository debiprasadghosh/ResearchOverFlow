// ADHD in the smoothness / compactness frame. Immutable data, pure functions, hash-based random numbers.
//
// D. P. Ghosh, 25 Dec 2026: "Sparse attention must follow smoothness for local attention and context compactness for
// global attention. Think ADHD along these lines."
//
// Model. Memory is a mixture of decays e^(-s t) (Laplace domain). Fast decays (rate above s_c = 1/2 s^-1, ages under
// about 2 s) form the local stage with Riesz order aL; slow decays form the global stage with order aG. A Riesz stage
// of order a has decay density s^-a, so the weight on rate s is proportional to s^(1 - a) on a log grid, joined
// continuously at s_c; the global band then carries a balance gain b (the thalamic reticular nucleus gate in the frame
// of TrnGateCheck). Healthy: aL = 0.5 (smooth local stage), aG = 1.0 (compact global stage, CompactnessCheck), b = 1.
//
// Scored per configuration:
//   smoothness  - share of readiness power above 0.25 Hz (lower = smoother);
//   compactness - share of spectral modes needed for 99% of the kernel's energy over one hour (lower = more compact);
//   ADHD signatures - RT spread, Slow-4 share (0.027-0.073 Hz) of RT power, delay discounting V(300 s)/V(1 s).
using System.Collections.Immutable;
using System.Numerics;

const double Dt = 0.1;
const double KernelSpan = 3600;
const double Session = 3 * 3600;
const double Trial = 2.0;
const int Sessions = 20;
const double Sc = 0.5;
var nk = (int)(KernelSpan / Dt);
var ns = (int)(Session / Dt);
var warm = (int)(3600 / Dt);
var stride = (int)(Trial / Dt);
var checks = ImmutableArray.CreateBuilder<Check>();

var ages = Enumerable.Range(0, nk).Select(i => (i + 1) * Dt).ToImmutableArray();
ImmutableArray<double> Kernel(Config c)
{
    const int K = 161;
    double uLo = Math.Log(1e-6), uHi = Math.Log(1e3), h = (uHi - uLo) / (K - 1);
    var rates = Enumerable.Range(0, K).Select(i => Math.Exp(uLo + i * h)).ToImmutableArray();
    // continuous join at Sc: slow weight = b * Sc^(aG - aL) * s^(1 - aG)
    var weights = rates.Select(s => h * (s >= Sc ? Math.Pow(s, 1 - c.AL) : c.Balance * Math.Pow(Sc, c.AG - c.AL) * Math.Pow(s, 1 - c.AG))).ToImmutableArray();
    return ages.Select(t => Enumerable.Range(0, K).Sum(k => weights[k] * Math.Exp(-rates[k] * t))).ToImmutableArray();
}

var configs = ImmutableArray.Create(
    new Config("Healthy (aL 0.5, aG 1.0, b 1)", 0.5, 1.0, 1.0),
    new Config("Rough local (aL 0.25)", 0.25, 1.0, 1.0),
    new Config("Over-smooth local (aL 0.75)", 0.75, 1.0, 1.0),
    new Config("Unclosed global (aG 0.75)", 0.5, 0.75, 1.0),
    new Config("Unclosed global (aG 0.5)", 0.5, 0.5, 1.0),
    new Config("Global over-weighted (b 1.3)", 0.5, 1.0, 1.3),
    new Config("Global under-weighted (b 0.7)", 0.5, 1.0, 0.7),
    new Config("Rough local + unclosed global", 0.25, 0.75, 1.0));
var kernels = configs.Select(Kernel).ToImmutableArray();

var noise = Enumerable.Range(0, Sessions).Select(sIdx => Enumerable.Range(0, ns).Select(i => Rng.Gauss((ulong)(100 + sIdx), i)).ToImmutableArray()).ToImmutableArray();

var rows = configs.Select((c, ci) =>
{
    var k = kernels[ci];
    var spec = Fourier.KernelSpectrum(k);
    var m = spec.Length * 2;
    double F(int i) => i / (m * Dt);
    var tot = spec.Sum();
    var smooth = Enumerable.Range(0, spec.Length).Where(i => F(i) > 0.25).Sum(i => spec[i]) / tot;
    var sorted = spec.OrderByDescending(v => v).ToImmutableArray();
    var acc = 0.0; var modes = 0;
    while (acc < 0.99 * tot) { acc += sorted[modes]; modes++; }
    var compact = (double)modes / spec.Length;

    var per = noise.AsParallel().AsOrdered().Select(w =>
    {
        var r = Fourier.CausalConvolve(w, k);
        var rt = Enumerable.Range(0, (ns - warm) / stride).Select(n => r[warm + n * stride]).ToImmutableArray();
        // Within-block spread, blocks of 150 trials (5 min), as reaction-time variability is measured in practice;
        // this removes drift slower than the block, which would otherwise dominate when the global order is high.
        var blocks = Enumerable.Range(0, rt.Length / 150).Select(bi => rt.Skip(bi * 150).Take(150).ToImmutableArray()).ToImmutableArray();
        var sd = blocks.Average(bl => { var mu = bl.Average(); return Math.Sqrt(bl.Sum(v => (v - mu) * (v - mu)) / bl.Length); });
        return (sd, spec: Fourier.PowerSpectrum(rt));
    }).ToImmutableArray();
    var len = per[0].spec.Length;
    var avg = Enumerable.Range(0, len).Select(i => per.Average(p => p.spec[i])).ToImmutableArray();
    double G(int i) => i / (2.0 * len * Trial);
    double Band(double lo, double hi) => Enumerable.Range(1, len - 1).Where(i => G(i) >= lo && G(i) < hi).Sum(i => avg[i]);
    double V(double d) => k[(int)Math.Round(d / Dt) - 1];
    var energy = Math.Sqrt(k.Sum(v => v * v));
    return new Row(c.Name, smooth, compact, per.Average(p => p.sd), Band(0.027, 0.073) / Band(0.01, 0.25), V(300) / V(1), per.Average(p => p.sd) / energy);
}).ToImmutableArray();

var hRow = rows[0];
Console.WriteLine("Two-band memory: local order aL (ages under ~2 s), global order aG, balance gain b on the global band.");
Console.WriteLine();
Console.WriteLine("      configuration                      roughness   modes for 99%   RT sd (5-min blocks) / healthy   same, equal-energy kernels   Slow-4 share   V(300 s)/V(1 s)");
foreach (var r in rows)
    Console.WriteLine($"      {r.Name,-34} {r.Rough,9:F4} {r.Compact,15:P2} {r.Sd / hRow.Sd,17:F3} {r.SdNorm / hRow.SdNorm,28:F3} {r.S4,14:F3} {r.Disc,17:F4}");
Console.WriteLine("      (equal-energy: each kernel scaled to the same total energy over the hour, so only its shape differs)");
Console.WriteLine("      (roughness: share of readiness power above 0.25 Hz; modes: share of spectral modes for 99% of kernel energy)");
Console.WriteLine();

Console.WriteLine("ADHD direction (RT sd from equal-energy kernels): RT sd up, Slow-4 share up, discounting steeper (V(300)/V(1) down)");
foreach (var r in rows.Skip(1))
{
    var a = r.SdNorm > hRow.SdNorm * 1.005; var b = r.S4 > hRow.S4 + 0.002; var c = r.Disc < hRow.Disc * 0.995;
    var smoothTxt = r.Rough > hRow.Rough * 1.05 ? "rougher" : r.Rough < hRow.Rough * 0.95 ? "smoother" : "same";
    var compTxt = r.Compact > hRow.Compact * 1.05 ? "less compact" : r.Compact < hRow.Compact * 0.95 ? "more compact" : "same";
    Console.WriteLine($"      {r.Name,-34} RT sd {(a ? "up" : "-"),-3} Slow-4 {(b ? "up" : "-"),-3} discounting {(c ? "steeper" : "-"),-8}  | local {smoothTxt,-9} global {compTxt,-13} {(a && b && c ? "<- all three" : "")}");
}
Console.WriteLine();

var byName = rows.ToImmutableDictionary(r => r.Name);
var unclosed = byName["Unclosed global (aG 0.75)"];
var rough = byName["Rough local (aL 0.25)"];
checks.Add(new("Smoothness metric responds to the local order: rough local is rougher, over-smooth local is smoother",
    rough.Rough > hRow.Rough && byName["Over-smooth local (aL 0.75)"].Rough < hRow.Rough));
checks.Add(new("Compactness metric responds to the global order: unclosed global needs more modes",
    unclosed.Compact > hRow.Compact && byName["Unclosed global (aG 0.5)"].Compact > unclosed.Compact));
checks.Add(new("Prediction: an unclosed global stage (aG 0.75) gives steeper discounting",
    unclosed.Disc < hRow.Disc));
checks.Add(new("Prediction: an unclosed global stage (aG 0.75) raises the Slow-4 share",
    unclosed.S4 > hRow.S4));
checks.Add(new("Prediction: a rough local stage alone does not give the Slow-4 signature",
    rough.S4 <= hRow.S4 + 0.002));

var all = checks.ToImmutable();
foreach (var c in all) Console.WriteLine($"   [{(c.Passed ? "pass" : "FAIL")}] {c.Name}");
Console.WriteLine($"{all.Count(c => c.Passed)}/{all.Length} checks passed");

record Config(string Name, double AL, double AG, double Balance);
record Row(string Name, double Rough, double Compact, double Sd, double S4, double Disc, double SdNorm);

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
