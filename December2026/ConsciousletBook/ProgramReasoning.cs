// Reasoning tokens as a finite subcover of the context. Immutable data, pure functions, hash-based random numbers.
//
// D. P. Ghosh, 25 Dec 2026: "The reasoning model generates reasoning tokens for the compactness requirement of context.
// Every open cover has a finite subcover." (Conjecture; this program tests one concrete reading.)
//
// Reading. The context is M chunks with unit keys in R^d. A question needs Q of them (the facts). Each chunk key k
// defines an open set, the queries whose best match is k; together they cover the context. A reasoning token is one
// written vector, here the normalised sum (bundle) of b fact keys. It "covers" its b facts if the b highest-scoring
// chunks for that token are exactly those facts. The subcover is the set of reasoning tokens that covers all Q facts.
// Question: how many reasoning tokens are needed as the context grows? Compactness would mean: bounded, or nearly so.
// Expected from signal-to-noise: a bundle of b gives each member score ~ 1/sqrt(b) against crosstalk ~ 1/sqrt(d), and
// the largest of M distractors is ~ sqrt(2 ln M / d), so capacity b* ~ d / (2 ln M) and tokens ~ Q * 2 ln M / d.
using System.Collections.Immutable;

const int Q = 32;
var checks = ImmutableArray.CreateBuilder<Check>();
var sizes = ImmutableArray.Create(64, 256, 1024, 4096, 16384);
var dims = ImmutableArray.Create(64, 256);

Console.WriteLine($"Q = {Q} facts per question; capacity b* = largest bundle size whose members are all retrieved in >= 95% of trials");
Console.WriteLine();
Console.WriteLine("      d      M   capacity b*   reasoning tokens for Q   predicted d/(2 ln M)   tokens / M");
var cap = ImmutableDictionary.CreateBuilder<(int, int), int>();
foreach (var d in dims)
    foreach (var m in sizes)
    {
        var trials = m >= 4096 ? 100 : 200;
        var keys = Enumerable.Range(0, m).Select(i => Vec.Unit(Enumerable.Range(0, d).Select(j => Rng.Gauss((ulong)(d * 7 + m), (long)i * d + j)).ToArray())).ToImmutableArray();
        int Capacity()
        {
            var best = 0;
            for (var b = 1; b <= 64; b++)
            {
                var ok = Enumerable.Range(0, trials).AsParallel().Count(t =>
                {
                    // b distinct facts chosen by hashing
                    var facts = Enumerable.Range(0, 4 * b).Select(i => (int)(Rng.Uniform((ulong)(b * 1000 + t), i) * m)).Distinct().Take(b).ToImmutableArray();
                    if (facts.Length < b) return false;
                    var token = Vec.Unit(Enumerable.Range(0, d).Select(j => facts.Sum(f => keys[f][j])).ToArray());
                    var top = Enumerable.Range(0, m).Select(i => (i, s: Vec.Dot(token, keys[i]))).OrderByDescending(x => x.s).Take(b).Select(x => x.i).ToImmutableHashSet();
                    return facts.All(top.Contains);
                });
                if (ok >= 0.95 * trials) best = b; else break;
            }
            return best;
        }
        var c = Capacity();
        cap[(d, m)] = c;
        var tokens = (int)Math.Ceiling((double)Q / Math.Max(1, c));
        Console.WriteLine($"   {d,4} {m,6} {c,13} {tokens,24} {d / (2 * Math.Log(m)),22:F1} {(double)tokens / m,12:P2}");
    }
var cp = cap.ToImmutable();
Console.WriteLine();
checks.Add(new("Capacity falls as the context grows (each d)", dims.All(d => cp[(d, 16384)] < cp[(d, 64)])));
checks.Add(new("Subcover grows far slower than the context: 256x more chunks need at most 3x more reasoning tokens (each d)",
    dims.All(d => Math.Ceiling((double)Q / cp[(d, 16384)]) <= 3 * Math.Ceiling((double)Q / cp[(d, 64)]))));
checks.Add(new("Prediction: capacity within a factor 2 of d / (2 ln M) everywhere",
    dims.All(d => sizes.All(m => { var p = d / (2 * Math.Log(m)); return cp[(d, m)] >= p / 2 && cp[(d, m)] <= 2 * p; }))));
checks.Add(new("Wider keys hold more facts per reasoning token (d 256 above d 64 at every M)", sizes.All(m => cp[(256, m)] > cp[(64, m)])));
Console.WriteLine("Reading: a finite subcover exists and is small, but it is not bounded: it grows like ln M (one more reasoning token");
Console.WriteLine("per few-fold growth of the context), and shrinks with key width d. Q facts always need at least Q / b* tokens.");
Console.WriteLine();
var all = checks.ToImmutable();
foreach (var c in all) Console.WriteLine($"   [{(c.Passed ? "pass" : "FAIL")}] {c.Name}");
Console.WriteLine($"{all.Count(c => c.Passed)}/{all.Length} checks passed");

record Check(string Name, bool Passed);

static class Vec
{
    public static ImmutableArray<double> Unit(double[] v) { var n = Math.Sqrt(v.Sum(x => x * x)); return v.Select(x => x / n).ToImmutableArray(); }
    public static double Dot(ImmutableArray<double> a, ImmutableArray<double> b) { var s = 0.0; for (var i = 0; i < a.Length; i++) s += a[i] * b[i]; return s; }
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
