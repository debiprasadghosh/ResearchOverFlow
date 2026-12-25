// From Littlewood-Paley to a PDE for Vocabucapillary memory. Immutable data, pure functions, hash-based random numbers.
//
// D. P. Ghosh, 25 Dec 2026: "Littlewood-Paley theory -> Riesz potential -> Sobolev and Besov spaces -> partial
// differential equation in Vocabucapillary memory."
//
// A Vocabucapillary code is a vector on the vocabulary simplex: nonnegative, unit sum, sparse support (Ghosh 2026c,
// Definition 1). Here the vocabulary is arranged on a ring of N addresses ordered by similarity, so that circulant
// operators are diagonal in Fourier and every step below is exact.
//   1. Littlewood-Paley bands define Besov norms B^s_(2,2), equivalent to Sobolev H^s with constants 1 and 2^(2s).
//   2. The Riesz potential I_a maps H^s onto H^(s+a) isometrically (homogeneous norms) and shifts every band by 2^(-ja).
//   3. The PDE. Memory u(t) over addresses obeys a time-fractional, space-fractional equation
//          D_t^a u = -(-Lap)^s u + c(t),
//      where c(t) is the stream of codes, D_t^a is the Grunwald (Riesz-in-time) derivative of the companion paper and
//      (-Lap)^s the fractional graph Laplacian on the vocabulary. We check what it preserves: mass, positivity, sparsity.
using System.Collections.Immutable;
using System.Numerics;

const int N = 256;
var checks = ImmutableArray.CreateBuilder<Check>();
double Freq(int k) => k <= N / 2 ? k : k - N;                         // signed frequency
double Lam(int k, double s) => Math.Pow(2 * Math.Sin(Math.PI * k / N), 2 * s); // symbol of the discrete (-Lap)^s on the ring

// ---------------------------------------------------------------------------------------------
Console.WriteLine("1. Littlewood-Paley -> Besov = Sobolev: ratio ||f||^2_B(s) / ||f||^2_H(s) over 60 random signals (bound [1, 2^(2s)])");
{
    foreach (var s in ImmutableArray.Create(0.5, 1.0, 1.5))
    {
        var ratios = Enumerable.Range(0, 60).Select(i =>
        {
            var slope = -2 + 3 * Rng.Uniform(1, i);   // random spectral slope, from rough to smooth
            var spec = Enumerable.Range(0, N).Select(k => k == 0 ? 0 : Math.Pow(Math.Abs(Freq(k)), slope / 2) * Rng.Gauss(2, (long)i * N + k)).ToImmutableArray();
            var h = Enumerable.Range(1, N - 1).Sum(k => Math.Pow(Math.Abs(Freq(k)), 2 * s) * spec[k] * spec[k]);
            var b = Enumerable.Range(1, N - 1).Sum(k => { var j = Math.Floor(Math.Log2(Math.Abs(Freq(k))) + 1e-12); return Math.Pow(2, 2 * j * s) * spec[k] * spec[k]; });
            return h / b;
        }).ToImmutableArray();
        Console.WriteLine($"      s = {s:F1}: ratio H/B from {ratios.Min():F3} to {ratios.Max():F3}  (bound 1 .. {Math.Pow(2, 2 * s):F3})");
        checks.Add(new($"Besov (LP bands) and Sobolev norms equivalent with constants 1 and 2^(2s), s = {s}", ratios.All(r => r >= 1 - 1e-12 && r <= Math.Pow(2, 2 * s) + 1e-12)));
    }
}
Console.WriteLine();

// ---------------------------------------------------------------------------------------------
Console.WriteLine("2. Riesz potential between spaces: ||I_a f||_H(s+a) = ||f||_H(s) (homogeneous norms), band gains 2^(-ja) within [2^-a, 1]");
{
    var f = Enumerable.Range(0, N).Select(k => k == 0 ? 0 : Rng.Gauss(3, k)).ToImmutableArray(); // white spectrum
    foreach (var (a, s) in new[] { (0.5, 0.0), (0.5, 1.0), (1.0, 0.5) })
    {
        double Hn(Func<int, double> spec, double order) => Math.Sqrt(Enumerable.Range(1, N - 1).Sum(k => Math.Pow(Math.Abs(Freq(k)), 2 * order) * spec(k) * spec(k)));
        var lhs = Hn(k => Math.Pow(Math.Abs(Freq(k)), -a) * f[k], s + a);
        var rhs = Hn(k => f[k], s);
        Console.WriteLine($"      a = {a:F1}, s = {s:F1}: ||I_a f||_H({s + a:F1}) = {lhs:F6}, ||f||_H({s:F1}) = {rhs:F6}, gap {Math.Abs(lhs - rhs) / rhs:E1}");
        checks.Add(new($"Riesz potential is an isometry H^s -> H^(s+a) (a {a}, s {s})", Math.Abs(lhs - rhs) / rhs < 1e-12));
    }
    Console.WriteLine("      so the Riesz order is the exchange rate between smoothness spaces: a stage of order a buys exactly a orders of Sobolev smoothness.");
}
Console.WriteLine();

// ---------------------------------------------------------------------------------------------
Console.WriteLine("3. Space part alone: fractional heat flow u(t) = exp(-t (-Lap)^s) u0 on sparse simplex codes (support 4 of 256)");
Console.WriteLine("      s      t     mass gap     min entry      support (> 1e-9)   Besov B^1 norm / at t = 0.1");
var heat = ImmutableDictionary.CreateBuilder<(double, double), (double Mass, double Min, int Supp)>();
foreach (var s in ImmutableArray.Create(0.5, 1.0, 1.5))
{
    var u0 = SparseCode(0, 4);
    double B1(ImmutableArray<double> u) { var spec = Fourier.Fft(u); return Math.Sqrt(Enumerable.Range(1, N - 1).Sum(k => Math.Pow(2, 2 * Math.Floor(Math.Log2(Math.Abs(Freq(k))) + 1e-12)) * spec[k].Magnitude * spec[k].Magnitude)); }
    var ref0 = B1(Fourier.ApplySymbol(u0, k => Math.Exp(-0.1 * Lam(k, s))));
    foreach (var t in ImmutableArray.Create(0.1, 1.0, 10.0))
    {
        var u = Fourier.ApplySymbol(u0, k => Math.Exp(-t * Lam(k, s)));
        var mass = Math.Abs(u.Sum() - 1);
        var min = u.Min();
        var supp = u.Count(v => Math.Abs(v) > 1e-9);
        heat[(s, t)] = (mass, min, supp);
        Console.WriteLine($"      {s,3:F1} {t,6:F1} {mass,12:E1} {min,13:E2} {supp,15} {B1(u) / ref0,22:F4}");
    }
}
var hz = heat.ToImmutable();
checks.Add(new("Mass is conserved exactly for every order s", hz.Values.All(v => v.Mass < 1e-12)));
checks.Add(new("Positivity is preserved for s <= 1 (min entry >= -1e-12)", hz.Where(kv => kv.Key.Item1 <= 1).All(kv => kv.Value.Min >= -1e-12)));
checks.Add(new("Prediction: positivity fails for s = 1.5 (negative entries appear)", hz.Where(kv => kv.Key.Item1 > 1).Any(kv => kv.Value.Min < -1e-9)));
checks.Add(new("Sparsity is not preserved: support becomes the whole vocabulary by t = 1 (s <= 1)", hz[(1.0, 1.0)].Supp == N && hz[(0.5, 1.0)].Supp == N));
Console.WriteLine("   reading: the flow keeps codes on the simplex only if s <= 1 (a Markov semigroup, by subordination); it always destroys sparsity.");
Console.WriteLine();

Console.WriteLine("4. Restoring sparsity: keep the largest entries carrying mass 1 - eta, renormalise; total variation to the dense code");
{
    var u = Fourier.ApplySymbol(SparseCode(5, 4), k => Math.Exp(-1.0 * Lam(k, 1.0)));
    foreach (var eta in ImmutableArray.Create(0.01, 0.05, 0.2))
    {
        var order = u.Select((v, i) => (v, i)).OrderByDescending(x => x.v).ToImmutableArray();
        var kept = order.Aggregate((acc: ImmutableList<int>.Empty, m: 0.0), (st, x) => st.m >= 1 - eta ? st : (st.acc.Add(x.i), st.m + x.v));
        var keptSet = kept.acc.ToImmutableHashSet();
        var pruned = u.Select((v, i) => keptSet.Contains(i) ? v / kept.m : 0).ToImmutableArray();
        var tv = 0.5 * u.Zip(pruned, (a, b) => Math.Abs(a - b)).Sum();
        var discarded = 1 - kept.m;
        Console.WriteLine($"      eta {eta:F2}: support {keptSet.Count,3} of {N}, discarded mass {discarded:F4}, TV {tv:F4}");
        checks.Add(new($"Prune certificate TV = discarded mass (eta {eta})", Math.Abs(tv - discarded) < 1e-12));
    }
    Console.WriteLine("      (Ghosh 2026c states TV = eta for this pruning; here eta is the mass actually discarded, at most the target)");
}
Console.WriteLine();

// ---------------------------------------------------------------------------------------------
Console.WriteLine("5. The full PDE  D_t^a u = -(-Lap)^s u + c(t): implicit Grunwald scheme, one sparse code per step, 400 steps, h = 0.1");
Console.WriteLine("      a     s     min entry over run   max |mass - I_a(input mass)|   support at end   share of mass in 4 strongest bands");
var pde = ImmutableArray.CreateBuilder<(double A, double S, double Min, double MassGap)>();
foreach (var a in ImmutableArray.Create(0.5, 1.0))
    foreach (var s in ImmutableArray.Create(0.5, 1.0))
    {
        const int Steps = 400; const double H = 0.1;
        // coefficients of (1 - z)^a: w0 = 1, w_j = w_(j-1) (j - 1 - a) / j  (negative for j >= 1 when 0 < a <= 1)
        var w = Enumerable.Range(1, Steps).Aggregate(ImmutableList.Create(1.0), (acc, j) => acc.Add(acc[^1] * (j - 1 - a) / j)).ToImmutableArray();
        var ha = Math.Pow(H, a);
        var history = Enumerable.Range(1, Steps).Aggregate(ImmutableList<ImmutableArray<double>>.Empty, (hist, n) =>
        {
            var c = SparseCode(100 + n, 3);
            // (w0 + h^a L^s) u_n = h^a c_n - sum_(j=1..n-1) w_j u_(n-j)
            var rhs = Enumerable.Range(0, N).Select(i => ha * c[i] - Enumerable.Range(1, hist.Count).Sum(j => w[j] * hist[hist.Count - j][i])).ToImmutableArray();
            return hist.Add(Fourier.ApplySymbol(rhs, k => 1 / (1 + ha * Lam(k, s))));
        });
        var min = history.Min(u => u.Min());
        // mass recursion: m_n = h^a - sum w_j m_(n-j)  (the Laplacian removes no mass)
        var massRef = Enumerable.Range(1, Steps).Aggregate(ImmutableList<double>.Empty, (m, n) => m.Add(ha - Enumerable.Range(1, m.Count).Sum(j => w[j] * m[m.Count - j])));
        var gap = Enumerable.Range(0, Steps).Max(n => Math.Abs(history[n].Sum() - massRef[n]));
        var last = history[^1];
        var spec = Fourier.Fft(last);
        var bandE = Enumerable.Range(0, 8).Select(j => Enumerable.Range(1, N - 1).Where(k => (int)Math.Floor(Math.Log2(Math.Abs(Freq(k))) + 1e-12) == j).Sum(k => spec[k].Magnitude * spec[k].Magnitude)).ToImmutableArray();
        var low = bandE.Take(4).Sum() / bandE.Sum();
        pde.Add((a, s, min, gap));
        Console.WriteLine($"      {a,3:F1} {s,5:F1} {min,20:E2} {gap,30:E1} {last.Count(v => v > 1e-9),16} {low,30:P1}");
    }
var pd = pde.ToImmutable();
checks.Add(new("The full scheme keeps memory nonnegative for a, s in (0, 1]", pd.All(x => x.Min >= -1e-12)));
checks.Add(new("Total memory mass equals the Riesz (Grunwald) integral of the input mass exactly", pd.All(x => x.MassGap < 1e-10)));
Console.WriteLine("   reading: time order a sets how long memory lasts (local -> global, the companion paper); space order s sets how far a code");
Console.WriteLine("   spreads to similar addresses. Both must be at most 1 for the memory to stay on the positive cone; sparsity must be restored by pruning.");
Console.WriteLine();

var all = checks.ToImmutable();
foreach (var c in all) Console.WriteLine($"   [{(c.Passed ? "pass" : "FAIL")}] {c.Name}");
Console.WriteLine($"{all.Count(c => c.Passed)}/{all.Length} checks passed");

static ImmutableArray<double> SparseCode(int seed, int support)
{
    var idx = Enumerable.Range(0, 4 * support).Select(i => (int)(Rng.Uniform((ulong)(900 + seed), i) * N)).Distinct().Take(support).ToImmutableArray();
    var raw = idx.Select((_, i) => 0.2 + Rng.Uniform((ulong)(901 + seed), i)).ToImmutableArray();
    var z = raw.Sum();
    return Enumerable.Range(0, N).Select(i => { var p = idx.IndexOf(i); return p >= 0 ? raw[p] / z : 0.0; }).ToImmutableArray();
}

record Check(string Name, bool Passed);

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

static class Fourier
{
    public static ImmutableArray<Complex> Fft(ImmutableArray<double> x) => Fft(x.Select(v => new Complex(v, 0)).ToArray(), false).ToImmutableArray();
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
    // Multiply by a real symbol sigma(k) on the ring (k = 0..N-1, symmetric in k and N - k).
    public static ImmutableArray<double> ApplySymbol(ImmutableArray<double> f, Func<int, double> sigma)
    {
        var n = f.Length;
        var ff = Fft(f.Select(v => new Complex(v, 0)).ToArray(), false);
        var y = Fft(ff.Select((c, k) => c * sigma(k)).ToArray(), true);
        return y.Select(c => c.Real / n).ToImmutableArray();
    }
}
