// Four memory timescales as bands of one Riesz memory kernel. Immutable data, pure functions, hash-based random numbers.
//
// D. P. Ghosh, 25 Dec 2026: "Brain split time in different frequency. Below 2 s in sensory memory, then episode in the
// thalamic loop (~90 s), then basal ganglia (10 min). More than that goes to neocortex. Smoothness is required."
//
// The memory kernel is the causal Riesz kernel K(t) = t^(alpha-1) (fractional integration of order alpha), written in
// the Laplace domain as a mixture of decays: K(t) = (1/Gamma(1-alpha)) * integral s^-alpha e^(-s t) ds.
// Three ways to split it into four tiers with cuts at 2 s, 90 s and 600 s:
//   A. by age (time bins): tier i holds exactly the part of the trace with age in [T(i-1), T(i));
//   B. by decay rate, hard cut (Laplace bands): tier i holds the decays with rate in [1/T(i), 1/T(i-1));
//   C. by decay rate, smooth partition of unity in log rate (a Littlewood-Paley split in the Laplace domain).
// All three add up to the same kernel. The test: what happens when the tiers do not agree exactly (gain mismatch),
// how an event is handed from tier to tier, and how much state each tier needs.
using System.Collections.Immutable;
using System.Numerics;

const double Dt = 0.1;            // seconds per sample
const double Horizon = 3600;      // one hour
const double Alpha = 0.5;
var n = (int)(Horizon / Dt);
var cuts = ImmutableArray.Create(2.0, 90.0, 600.0);
var gains = ImmutableArray.Create(1.1, 0.9, 1.1, 0.9);   // each tier 10% off, alternating
var names = ImmutableArray.Create("sensory <2 s", "thalamic ~90 s", "basal g. ~10 min", "neocortex");
var checks = ImmutableArray.CreateBuilder<Check>();

var ages = Enumerable.Range(0, n).Select(i => (i + 1) * Dt).ToImmutableArray();
var exact = ages.Select(t => Math.Pow(t, Alpha - 1)).ToImmutableArray();
var mix = Mixture.Create(Alpha, uLo: Math.Log(1e-12), uHi: Math.Log(1e3), k: 131);
var mixKernel = ages.Select(mix.Kernel).ToImmutableArray();
var fitErr = mixKernel.Zip(exact, (a, b) => Math.Abs(a / b - 1)).Max();
Console.WriteLine($"Kernel t^({Alpha - 1:F1}) on 0.1 s .. 1 h; Laplace mixture of {mix.Rates.Length} decays fits it to max relative error {fitErr:E1}.");
checks.Add(new("Laplace mixture reproduces the Riesz kernel over 4.6 decades (< 0.1%)", fitErr < 1e-3));

// Tier membership.
int TierOfAge(double t) => cuts.Count(c => t >= c);
int TierOfRate(double s) => cuts.Count(c => s < 1 / c);
// Smooth partition in u = ln s: logistic steps of width 0.5 (in ln units) at each cut; sums to 1 exactly.
double Step(double u, double cut) => 1 / (1 + Math.Exp((u - Math.Log(1 / cut)) / 0.5)); // ~1 for slower decays
ImmutableArray<double> Soft(double s)
{
    var u = Math.Log(s);
    var st = cuts.Select(c => Step(u, c)).ToImmutableArray(); // st[i] = share belonging to tiers beyond i
    return Enumerable.Range(0, 4).Select(i => (i == 0 ? 1 : st[i - 1]) - (i == 3 ? 0 : st[i])).ToImmutableArray();
}

var tiersA = Enumerable.Range(0, 4).Select(i => ages.Select((t, j) => TierOfAge(t) == i ? exact[j] : 0).ToImmutableArray()).ToImmutableArray();
var tiersB = Enumerable.Range(0, 4).Select(i => ages.Select(t => mix.Kernel(t, s => TierOfRate(s) == i ? 1 : 0)).ToImmutableArray()).ToImmutableArray();
var tiersC = Enumerable.Range(0, 4).Select(i => ages.Select(t => mix.Kernel(t, s => Soft(s)[i])).ToImmutableArray()).ToImmutableArray();
var ideal = ImmutableDictionary.CreateRange(new[] {
    KeyValuePair.Create("A", exact), KeyValuePair.Create("B", mixKernel), KeyValuePair.Create("C", mixKernel) });
var split = ImmutableDictionary.CreateRange(new[] {
    KeyValuePair.Create("A", tiersA), KeyValuePair.Create("B", tiersB), KeyValuePair.Create("C", tiersC) });
var label = ImmutableDictionary.CreateRange(new[] {
    KeyValuePair.Create("A", "A. by age (time bins)"), KeyValuePair.Create("B", "B. by rate, hard cut"), KeyValuePair.Create("C", "C. by rate, smooth") });
foreach (var key in split.Keys)
{
    var sum = Enumerable.Range(0, n).Max(j => Math.Abs(split[key].Sum(tr => tr[j]) - ideal[key][j]) / ideal[key][j]);
    checks.Add(new($"{label[key]}: tiers add up to the kernel", sum < 1e-12));
}

// ---------------------------------------------------------------------------------------------
Console.WriteLine();
Console.WriteLine("1. Where each rate tier actually holds its trace (age range with 10% .. 90% of the tier's mass within the hour)");
foreach (var (key, tiers) in new[] { ("B", tiersB), ("C", tiersC) })
{
    Console.WriteLine($"   {label[key]}");
    for (var i = 0; i < 4; i++)
    {
        var cum = tiers[i].Aggregate(ImmutableList<double>.Empty, (acc, v) => acc.Add((acc.IsEmpty ? 0 : acc[^1]) + v));
        var total = cum[^1];
        var lo = ages[cum.FindIndex(v => v >= 0.1 * total)];
        var hi = ages[cum.FindIndex(v => v >= 0.9 * total)];
        Console.WriteLine($"      {names[i],-18} {lo,8:F1} s .. {hi,8:F1} s   decays: {mix.Rates.Count(s => key == "B" ? TierOfRate(s) == i : Soft(s)[i] > 0.01)}");
    }
}
Console.WriteLine("   a rate tier is not an age bin: each decay spreads over all ages, so tiers overlap in time by construction.");

// ---------------------------------------------------------------------------------------------
Console.WriteLine();
Console.WriteLine("2. Hand-off of one event: share of its remaining trace held by each tier at a given age");
Console.WriteLine("      age      " + string.Join("", names.Select(s => s.PadLeft(18))));
foreach (var (key, tiers) in new[] { ("A", tiersA), ("C", tiersC) })
{
    Console.WriteLine($"   {label[key]}");
    foreach (var t in ImmutableArray.Create(1.0, 1.9, 2.1, 30.0, 89.0, 91.0, 300.0, 1800.0))
    {
        var j = (int)Math.Round(t / Dt) - 1;
        var tot = tiers.Sum(tr => tr[j]);
        Console.WriteLine($"   {t,8:F1} s  " + string.Join("", tiers.Select(tr => (tr[j] / tot).ToString("F3").PadLeft(18))));
    }
}

// ---------------------------------------------------------------------------------------------
Console.WriteLine();
Console.WriteLine($"3. Tiers that disagree: gains {string.Join(", ", gains)} (each tier 10% off)");
var events = Enumerable.Range(0, n).Select(i => Rng.Uniform(7, i) < 0.02 ? (Rng.Uniform(8, i) < 0.5 ? -1.0 : 1.0) : 0.0).ToImmutableArray();
Console.WriteLine("      split                    largest step in kernel / ideal step   error power above 0.5 Hz   error spectrum slope (0.05-5 Hz)   total RMS error");
var hf = ImmutableDictionary.CreateBuilder<string, double>();
var stepRatio = ImmutableDictionary.CreateBuilder<string, double>();
foreach (var key in ImmutableArray.Create("A", "B", "C"))
{
    var tiers = split[key];
    var kg = Enumerable.Range(0, n).Select(j => Enumerable.Range(0, 4).Sum(i => gains[i] * tiers[i][j])).ToImmutableArray();
    var steps = Enumerable.Range(0, n - 1).Max(j => Math.Abs(kg[j + 1] - kg[j]) / Math.Abs(ideal[key][j + 1] - ideal[key][j]));
    var diff = kg.Zip(ideal[key], (a, b) => a - b).ToImmutableArray();
    var err = Fourier.CausalConvolve(events, diff);
    var outIdeal = Fourier.CausalConvolve(events, ideal[key]);
    var spec = Fourier.PowerSpectrum(err);
    var freqs = Enumerable.Range(0, spec.Length).Select(k => k / (spec.Length * 2 * Dt)).ToImmutableArray(); // one-sided, Hz
    var high = Enumerable.Range(0, spec.Length).Where(k => freqs[k] > 0.5).Sum(k => spec[k]) / spec.Sum();
    var bandPts = Enumerable.Range(0, 10).Select(b =>
    {
        var f0 = 0.05 * Math.Pow(100, b / 10.0); var f1 = 0.05 * Math.Pow(100, (b + 1) / 10.0);
        var ks = Enumerable.Range(1, spec.Length - 1).Where(k => freqs[k] >= f0 && freqs[k] < f1).ToImmutableArray();
        return (Math.Log(Math.Sqrt(f0 * f1)), Math.Log(ks.Average(k => spec[k])));
    }).ToImmutableArray();
    var slope = Stats.Slope(bandPts);
    var rms = Math.Sqrt(err.Sum(v => v * v) / outIdeal.Sum(v => v * v));
    hf[key] = high; stepRatio[key] = steps;
    Console.WriteLine($"      {label[key],-24} {steps,20:F1} {high,30:E2} {slope,30:F2} {rms,22:F3}");
}
checks.Add(new("Age bins put jumps into a mismatched kernel (largest step > 10x the ideal)", stepRatio["A"] > 10));
checks.Add(new("A smooth rate split keeps the mismatched kernel smooth (largest step < 1.5x the ideal)", stepRatio["C"] < 1.5));
checks.Add(new("Prediction: age bins leak far more error into fast frequencies than the smooth rate split (> 10x above 0.5 Hz)", hf["A"] > 10 * hf["C"]));

// ---------------------------------------------------------------------------------------------
Console.WriteLine();
Console.WriteLine("4. State per channel");
var binState = (int)(cuts[^1] / Dt);
Console.WriteLine($"   by age: knowing exact age needs a delay line over the first three tiers, {binState} samples, plus the neocortical store");
Console.WriteLine($"   by rate: one leaky integrator per decay, {mix.Rates.Count(s => s >= 1 / Horizon / 10)} for the whole hour (each tier a few), updated y <- e^(-s dt) y + x");
checks.Add(new("Rate tiers need far less state than age bins (decays with rate above 1/(10 h) vs delay line, > 50x)", binState > 50 * mix.Rates.Count(s => s >= 1 / Horizon / 10)));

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
    // One-sided periodogram (Hann window) of a real signal, zero-padded to a power of two.
    public static ImmutableArray<double> PowerSpectrum(ImmutableArray<double> x)
    {
        var m = Pow2(x.Length);
        var f = Fft(Enumerable.Range(0, m).Select(i => new Complex(i < x.Length ? x[i] * (0.5 - 0.5 * Math.Cos(2 * Math.PI * i / x.Length)) : 0, 0)).ToArray(), false);
        return f.Take(m / 2).Select(c => c.Magnitude * c.Magnitude).ToImmutableArray();
    }
}
