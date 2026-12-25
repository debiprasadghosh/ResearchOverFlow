// Local-then-global chunk attention check. Immutable data, pure functions, hash-based random numbers
// (the same seed always gives the same numbers, in any order of evaluation).
//
// Question (D. P. Ghosh, 25 Dec 2026): single-layer theory is token-level, but maybe the unit should be the chunk.
// Sparse attention may need a local stage that forms chunks (cortical layers 2/3) before a global stage
// that selects among chunks (layers 5/6 through the thalamus).
//
// Task: a context of M chunks (words). Each chunk is a short sequence of primitive tokens. The lexicon is built
// so that many words are anagrams of each other (same tokens, different order). A query names one word that
// occurs exactly once; the head must find it. Every context token is written with noise.
//
// Methods, all one attention layer, no training:
//   Tok-bag dense / top-k : the query is the bag of the word's tokens; it scores every token.
//   Tok-slot dense / top-k: token keys carry their slot inside the true word (so boundaries are given free).
//   Block-B               : fixed blocks of B tokens pooled with slot binding from the block start; top-1 block.
//   L>G bag               : local stage cuts chunks at detected boundaries and pools tokens without order;
//                           global stage picks the best chunk.
//   L>G bound             : as above, but the local stage binds each token to its slot in the chunk.
//
// Part 2 carries Ran-Milo's attention-sink result (single-layer softmax must park mass on a sink when a
// trigger-conditional head has nothing to read) to the global chunk stage.
using System.Collections.Immutable;
using System.Runtime.InteropServices;

const int D = 64;          // key width
const int Alphabet = 24;   // primitive tokens
const int MaxSlots = 64;   // slot codes (merged chunks and Riesz windows can exceed the longest word)
const int Trials = 300;

var space = Space.Create(D, Alphabet, MaxSlots, seed: 11);
var lexicon = Lexicon.Create(bases: 128, maxPerms: 4, Alphabet, seed: 23);
var checks = ImmutableArray.CreateBuilder<Check>();

Console.WriteLine($"Lexicon: {lexicon.Words.Length} word types, lengths 2-6, mean {lexicon.Words.Average(w => w.Length):F2} tokens; " +
                  $"{lexicon.Words.Count(w => lexicon.Anagrams(w).Length > 0)} have at least one anagram partner. d = {D}, {Trials} trials per cell.");
Console.WriteLine();

// ---------------------------------------------------------------------------------------------
Console.WriteLine("0. Exact identities");
{
    var scores = Enumerable.Range(0, 40).Select(i => 6 * Rng.Uniform(5, i) - 3).ToImmutableArray();
    var starts = ImmutableArray.Create(0, 3, 7, 8, 15, 22, 30, 40);
    var tokenMass = Attention.Softmax(scores, 1.0);
    var perChunkFromTokens = Enumerable.Range(0, starts.Length - 1).Select(c => Enumerable.Range(starts[c], starts[c + 1] - starts[c]).Sum(i => tokenMass[i])).ToImmutableArray();
    var chunkScores = Enumerable.Range(0, starts.Length - 1).Select(c => Attention.LogSumExp(Enumerable.Range(starts[c], starts[c + 1] - starts[c]).Select(i => scores[i]))).ToImmutableArray();
    var perChunk = Attention.Softmax(chunkScores, 1.0);
    var gap = perChunk.Zip(perChunkFromTokens, (a, b) => Math.Abs(a - b)).Max();
    Console.WriteLine($"   chunk softmax with chunk score = log-sum-exp of its token scores vs token softmax summed per chunk: max gap {gap:E1}");
    checks.Add(new("Chunk-level softmax with LSE scores reproduces token softmax exactly", gap < 1e-14));

    var anagramPair = lexicon.Words.Select((w, i) => (w, i)).First(x => lexicon.Anagrams(x.w).Length > 0);
    var partner = lexicon.Anagrams(anagramPair.w)[0];
    var bagGap = Math.Abs(Vec.Dot(space.BagKey(anagramPair.w, null), space.BagKey(anagramPair.w, null)) - Vec.Dot(space.BagKey(anagramPair.w, null), space.BagKey(partner, null)));
    var boundSelf = Vec.Dot(space.BoundKey(anagramPair.w, null), space.BoundKey(anagramPair.w, null));
    var boundOther = Vec.Dot(space.BoundKey(anagramPair.w, null), space.BoundKey(partner, null));
    Console.WriteLine($"   noiseless {Show(anagramPair.w)} vs anagram {Show(partner)}: bag score gap {bagGap:E1}; bound score self {boundSelf:F3}, anagram {boundOther:F3}");
    checks.Add(new("Bag keys cannot separate anagrams (exact tie)", bagGap < 1e-12));
    checks.Add(new("Bound keys separate anagrams", boundSelf - boundOther > 0.2));
}
Console.WriteLine();

// ---------------------------------------------------------------------------------------------
Console.WriteLine("1. Retrieval of one word among M chunks (fraction correct; noise sigma, boundary error p)");
var sizes = ImmutableArray.Create(64, 256, 1024, 4096);
var methods = ImmutableArray.Create("Tok-bag", "Tok-bag k8", "Tok-slot", "Tok-slot k8", "Block-4", "L>G bag", "L>G bound");
var results = ImmutableDictionary.CreateBuilder<(double, int, string), double>();
foreach (var sigma in ImmutableArray.Create(0.5, 1.0))
{
    Console.WriteLine($"   sigma = {sigma:F1}, p = 0");
    Console.WriteLine("      M     " + string.Join("", methods.Select(m => m.PadLeft(12))));
    foreach (var m in sizes)
    {
        var row = Enumerable.Range(0, Trials).AsParallel().Select(t =>
        {
            var ctx = Context.Create(lexicon, space, m, sigma, boundaryError: 0, seed: Rng.Seed(1, m, t, (int)(sigma * 10)));
            return Methods.All(ctx, space);
        }).ToImmutableArray();
        var means = Enumerable.Range(0, methods.Length).Select(j => row.Average(r => r[j] ? 1.0 : 0.0)).ToImmutableArray();
        for (var j = 0; j < methods.Length; j++) results[(sigma, m, methods[j])] = means[j];
        Console.WriteLine($"   {m,6}     " + string.Join("", means.Select(v => v.ToString("F3").PadLeft(12))));
    }
}
var r = results.ToImmutable();
checks.Add(new("L>G bound beats every token-level method at every M (sigma 0.5 and 1.0)",
    sizes.All(m => ImmutableArray.Create(0.5, 1.0).All(s => methods.Take(4).All(t => r[(s, m, "L>G bound")] >= r[(s, m, t)])))));
checks.Add(new("Grouping alone is not enough: L>G bag below L>G bound everywhere",
    sizes.All(m => r[(0.5, m, "L>G bag")] < r[(0.5, m, "L>G bound")])));
checks.Add(new("Fixed blocks lose to content-aligned chunks (Block-4 below L>G bound everywhere)",
    sizes.All(m => r[(0.5, m, "Block-4")] < r[(0.5, m, "L>G bound")])));
Console.WriteLine();

Console.WriteLine("2. How good must the local stage's chunking be? L>G bound, sigma 0.5, M = 1024");
Console.WriteLine("      p      L>G bound   L>G bag    (each true boundary missed with prob p, spurious cut inside a word with prob p/2 per gap)");
var robust = ImmutableArray.CreateBuilder<double>();
foreach (var p in ImmutableArray.Create(0.0, 0.05, 0.1, 0.2, 0.4))
{
    var row = Enumerable.Range(0, Trials).AsParallel().Select(t =>
    {
        var ctx = Context.Create(lexicon, space, 1024, 0.5, p, Rng.Seed(2, 1024, t, (int)(p * 100)));
        return (Methods.LocalGlobal(ctx, space, bound: true), Methods.LocalGlobal(ctx, space, bound: false));
    }).ToImmutableArray();
    var b = row.Average(x => x.Item1 ? 1.0 : 0.0);
    robust.Add(b);
    Console.WriteLine($"   {p,6:F2}      {b,8:F3}   {row.Average(x => x.Item2 ? 1.0 : 0.0),8:F3}");
}
Console.WriteLine($"   reference: Block-4 at p = 0 scored {r[(0.5, 1024, "Block-4")]:F3}; best token method {methods.Take(4).Max(t => r[(0.5, 1024, t)]):F3}");
checks.Add(new("Chunking quality matters: accuracy falls monotonically with boundary error", robust.Zip(robust.Skip(1), (a, b) => a >= b).All(x => x)));
Console.WriteLine();

Console.WriteLine("3. Cost per query (multiply-adds), mean chunk length taken from the lexicon");
{
    var meanLen = lexicon.Words.Average(w => w.Length);
    Console.WriteLine("      M   tokens N   token dense   token top-k   Block-4      L>G global   ratio dense/L>G");
    foreach (var m in sizes)
    {
        var n = m * meanLen;
        var dense = n * D;
        var topk = n * D + 8 * D;
        var block = n / 4 * D + 4 * D;
        var lg = m * D + meanLen * D;
        Console.WriteLine($"   {m,6} {n,10:F0} {dense,13:E2} {topk,13:E2} {block,11:E2} {lg,13:E2} {dense / lg,10:F2}");
    }
    Console.WriteLine($"   local stage (write side): about {meanLen:F1} x d multiply-adds per chunk, paid once when the chunk is written, not per query.");
    Console.WriteLine("   note: token top-k still scores every token unless an index is added; sparsity in the read is not sparsity in the search.");
}
Console.WriteLine();

// ---------------------------------------------------------------------------------------------
Console.WriteLine("4. Ran-Milo's sink at chunk level: the queried word is present in half the trials; output its value, else zero");
Console.WriteLine("   (global stage over L>G bound chunk keys, M = 256, sigma 0.5, beta = 30; null chunk has fixed score theta and value 0)");
{
    var contexts = Enumerable.Range(0, 2 * Trials).AsParallel().AsOrdered().Select(t =>
        (present: t % 2 == 0, ctx: Context.Create(lexicon, space, 256, 0.5, 0, Rng.Seed(4, 256, t, 0), targetPresent: t % 2 == 0))).ToImmutableArray();
    var scoreStats = contexts.AsParallel().AsOrdered().Select(x => Sink.Scores(x.ctx, space)).ToImmutableArray();
    var matchScores = contexts.Zip(scoreStats).Where(x => x.First.present).Select(x => x.Second[x.First.ctx.TargetChunk]).OrderBy(v => v).ToImmutableArray();
    var maxDistractor = contexts.Zip(scoreStats).Select(x => x.Second.Where((_, i) => i != x.First.ctx.TargetChunk).Max()).OrderBy(v => v).ToImmutableArray();
    Console.WriteLine($"   exact-match score: min {matchScores[0]:F3}, median {matchScores[matchScores.Length / 2]:F3}; best distractor per context: median {maxDistractor[maxDistractor.Length / 2]:F3}, max {maxDistractor[^1]:F3}");
    Console.WriteLine("      head                          MSE present   MSE absent   null mass present   null mass absent");
    var bestNull = double.MaxValue;
    foreach (var theta in ImmutableArray.Create(0.6, 0.65, 0.7, 0.75, 0.8))
    {
        var rows = contexts.AsParallel().Select(x => (x.present, res: Sink.Run(x.ctx, space, beta: 30, theta))).ToImmutableArray();
        var pres = rows.Where(x => x.present).Select(x => x.res).ToImmutableArray();
        var abs = rows.Where(x => !x.present).Select(x => x.res).ToImmutableArray();
        if (theta == 0.6)
        {
            Console.WriteLine($"      {"softmax, no null chunk",-29} {pres.Average(x => x.SoftNoNull),11:F4} {abs.Average(x => x.SoftNoNull),12:F4} {0,19:F4} {0,18:F4}");
            checks.Add(new("Without a sink the idle chunk query reads a distractor (absent MSE > 0.3)", abs.Average(x => x.SoftNoNull) > 0.3));
        }
        Console.WriteLine($"      {$"softmax + null, theta {theta:F2}",-29} {pres.Average(x => x.SoftNull),11:F4} {abs.Average(x => x.SoftNull),12:F4} {pres.Average(x => x.NullMass),19:F4} {abs.Average(x => x.NullMass),18:F4}");
        Console.WriteLine($"      {$"ReLU, threshold {theta:F2}",-29} {pres.Average(x => x.Relu),11:F4} {abs.Average(x => x.Relu),12:F4} {"-",19} {"-",18}");
        bestNull = Math.Min(bestNull, Math.Max(pres.Average(x => x.SoftNull), abs.Average(x => x.SoftNull)));
    }
    checks.Add(new("Some null score theta makes softmax right both ways (present and absent MSE < 0.05)", bestNull < 0.05));
    Console.WriteLine("   note: the null score is a detection threshold. Too low and distractors outbid it; too high and true matches lose mass to it.");

    // Who has to sink? In a causal stream every token position issues a global query in a token-level layer.
    // In local-then-global, the local stage always has content to pool (its own chunk), so it never idles;
    // only one global query per chunk is issued.
    var stream = Context.Create(lexicon, space, 4096, 0.5, 0, Rng.Seed(4, 9, 9, 9));
    var tokens = stream.Tokens.Length;
    var chunks = stream.TrueStarts.Length;
    Console.WriteLine($"   global queries that may need a sink per 1,000 tokens: token-level {1000.0:F0}, local-then-global {1000.0 * chunks / tokens:F0} " +
                      $"(one per chunk; local pooling over a non-empty chunk is never idle)");
}
Console.WriteLine();

// ---------------------------------------------------------------------------------------------
Console.WriteLine("5. Local attention as a Riesz potential: weight of a token at distance r is r^(alpha-1) (1-D Riesz kernel |x-y|^(alpha-n), n = 1)");
Console.WriteLine("   In softmax form this is a log-distance bias: softmax(q.k - (1-alpha) ln r) = exp(q.k) r^(alpha-1) / Z, a content-gated Riesz potential.");
{
    // 5a. Is it local? Share of normalised kernel mass within r <= 8 of a query, causal window of N tokens.
    var alphas = ImmutableArray.Create(-0.5, 0.0, 0.25, 0.5, 0.75);
    var ns = ImmutableArray.Create(64, 1024, 16384, 262144);
    Console.WriteLine("   5a. share of kernel mass within distance 8 (rows alpha, columns window N)");
    Console.WriteLine("        alpha " + string.Join("", ns.Select(n => $"N={n}".PadLeft(12))) + "   large-N law");
    foreach (var a in alphas)
    {
        var shares = ns.Select(n => Riesz.Mass(a, 8) / Riesz.Mass(a, n)).ToImmutableArray();
        var law = a < 0 ? "tends to a constant" : a == 0 ? "~ ln 8 / ln N" : $"~ (8/N)^{a}";
        Console.WriteLine($"        {a,5:F2} " + string.Join("", shares.Select(v => v.ToString("F4").PadLeft(12))) + "   " + law);
    }
    var half = ns.Select(n => Riesz.Mass(0.5, 8) / Riesz.Mass(0.5, n)).ToImmutableArray();
    checks.Add(new("For 0 < alpha < 1 the Riesz kernel is not local: near mass vanishes as N grows (alpha 0.5)", half[^1] < 0.01 && half.Zip(half.Skip(1), (x, y) => y < x).All(b => b)));
    var neg = ns.Select(n => Riesz.Mass(-0.5, 8) / Riesz.Mass(-0.5, n)).ToImmutableArray();
    checks.Add(new("For alpha < 0 (summable kernel) near mass stays bounded below (> 0.7)", neg.All(v => v > 0.7)));
    var ratio = ImmutableArray.Create(1, 4, 64, 1024).Select(r => Math.Pow(2.0 * r, -0.5) / Math.Pow(r, -0.5)).ToImmutableArray();
    checks.Add(new("Scale-free: w(2r)/w(r) = 2^(alpha-1) at every scale", ratio.All(v => Math.Abs(v - Math.Pow(2, -0.5)) < 1e-12)));

    // 5b. Retrieval without boundaries: every token is an anchor whose key pools the next R tokens with Riesz weights and
    // slot binding; the query pools its own word the same way. Success: the best anchor is the target's first token.
    const int M5 = 256;
    Console.WriteLine($"   5b. no boundaries, every token an anchor, M = {M5} words (~{M5 * lexicon.Words.Average(w => w.Length):F0} anchors), sigma 0.5; fraction correct");
    var windows = ImmutableArray.Create(16, 64);
    var kernels = alphas.Select(a => ($"Riesz a={a:F2}", (Func<int, double>)(r => Math.Pow(r + 1, a - 1)))).ToImmutableArray()
        .Add(("flat, 6 tokens", r => r < 6 ? 1.0 : 0.0))
        .Add(("exponential, mean 4", r => Math.Exp(-r / 4.0)));
    Console.WriteLine("        kernel              " + string.Join("", windows.Select(w => $"R={w}".PadLeft(10))));
    var anchorAcc = ImmutableDictionary.CreateBuilder<(string, int), double>();
    var ctx5 = Enumerable.Range(0, Trials).AsParallel().AsOrdered().Select(t => Context.Create(lexicon, space, M5, 0.5, 0, Rng.Seed(5, M5, t, 0))).ToImmutableArray();
    foreach (var (name, w) in kernels)
    {
        var accs = windows.Select(rw => ctx5.AsParallel().Average(c => Riesz.AnchorHit(c, space, w, rw) ? 1.0 : 0.0)).ToImmutableArray();
        for (var i = 0; i < windows.Length; i++) anchorAcc[(name, windows[i])] = accs[i];
        Console.WriteLine($"        {name,-20}" + string.Join("", accs.Select(v => v.ToString("F3").PadLeft(10))));
    }
    var oracle = ctx5.AsParallel().Average(c => Riesz.AnchorHit(c, space, r => 1.0, 0) ? 1.0 : 0.0);
    Console.WriteLine($"        {"oracle (true length)",-20}{oracle,10:F3}   (each anchor pools exactly the word that starts there; needs the boundary)");
    var aa = anchorAcc.ToImmutable();
    checks.Add(new("Without boundaries, a decaying window beats a long flat one: best Riesz at R=64 above Riesz alpha 0.75 at R=64",
        alphas.Max(a => aa[($"Riesz a={a:F2}", 64)]) > aa[("Riesz a=0.75", 64)]));

    // 5c. Boundaries with errors, anchors only at detected starts. Hard chunk (cut at the next detected start) against
    // a soft Riesz tail that ignores the next cut. Spurious cuts inside the target no longer truncate its key.
    Console.WriteLine("   5c. anchors at detected chunk starts, M = 1024, sigma 0.5: hard chunk vs soft Riesz tail (R = 16)");
    Console.WriteLine("        p      hard chunk   Riesz a=-0.5   Riesz a=0   ceiling 1 - P(target start missed)");
    var soft = ImmutableArray.CreateBuilder<(double, double)>();
    foreach (var p in ImmutableArray.Create(0.0, 0.05, 0.1, 0.2, 0.4))
    {
        var row = Enumerable.Range(0, Trials).AsParallel().Select(t =>
        {
            var ctx = Context.Create(lexicon, space, 1024, 0.5, p, Rng.Seed(2, 1024, t, (int)(p * 100)));
            return (hard: Methods.LocalGlobal(ctx, space, bound: true),
                    riesz: Riesz.StartHit(ctx, space, r => Math.Pow(r + 1, -1.5), 16),
                    riesz0: Riesz.StartHit(ctx, space, r => Math.Pow(r + 1, -1.0), 16),
                    startKept: ctx.DetectedStarts.Contains(ctx.TrueStarts[ctx.TargetChunk]));
        }).ToImmutableArray();
        var h = row.Average(x => x.hard ? 1.0 : 0.0);
        var rz = row.Average(x => x.riesz ? 1.0 : 0.0);
        var rz0 = row.Average(x => x.riesz0 ? 1.0 : 0.0);
        soft.Add((h, Math.Max(rz, rz0)));
        Console.WriteLine($"        {p,4:F2}  {h,10:F3}   {rz,12:F3}   {rz0,9:F3}   {row.Average(x => x.startKept ? 1.0 : 0.0),10:F3}");
    }
    checks.Add(new("Prediction: a soft Riesz tail (alpha -0.5 or 0) tolerates boundary errors better than a hard chunk (p = 0.1 and 0.2)", soft[2].Item2 > soft[2].Item1 && soft[3].Item2 > soft[3].Item1));
    Console.WriteLine("   cost: an anchor at every token (5b) gives N global candidates, no saving over token level; the saving needs anchors at chunk starts (5c).");
}
Console.WriteLine();

var all = checks.ToImmutable();
foreach (var c in all) Console.WriteLine($"   [{(c.Passed ? "pass" : "FAIL")}] {c.Name}");
Console.WriteLine($"{all.Count(c => c.Passed)}/{all.Length} checks passed");

static string Show(ImmutableArray<int> w) => string.Concat(w.Select(t => (char)('a' + t)));

// =============================================================================================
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
    public static ulong Seed(params int[] parts) => parts.Aggregate(0x1234567UL, (h, p) => Mix(h ^ (ulong)(uint)p));
    public static double Uniform(ulong seed, long i) => (Mix(seed ^ Mix((ulong)i)) >> 11) * (1.0 / (1UL << 53));
    public static double Gauss(ulong seed, long i)
    {
        var u1 = Math.Max(Uniform(seed, 2 * i), 1e-300);
        var u2 = Uniform(seed, 2 * i + 1);
        return Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2);
    }
    public static int Int(ulong seed, long i, int n) => (int)(Uniform(seed, i) * n);
}

static class Vec
{
    public static double Dot(ImmutableArray<double> a, ImmutableArray<double> b)
    {
        var s = 0.0;
        for (var i = 0; i < a.Length; i++) s += a[i] * b[i];
        return s;
    }
    public static ImmutableArray<double> Normalize(double[] v)
    {
        var n = Math.Sqrt(v.Sum(x => x * x));
        return ImmutableArray.CreateRange(v.Select(x => x / n));
    }
}

static class Attention
{
    public static double LogSumExp(IEnumerable<double> xs)
    {
        var a = xs.ToImmutableArray();
        var m = a.Max();
        return m + Math.Log(a.Sum(x => Math.Exp(x - m)));
    }
    public static ImmutableArray<double> Softmax(ImmutableArray<double> s, double beta)
    {
        var m = s.Max();
        var e = s.Select(x => Math.Exp(beta * (x - m))).ToImmutableArray();
        var z = e.Sum();
        return e.Select(x => x / z).ToImmutableArray();
    }
}

// Token embeddings E[a] (Gaussian, about unit norm) and slot codes P[s] (random signs). Binding: E[a] * P[s] elementwise.
sealed record Space(int D, ImmutableArray<ImmutableArray<double>> Embed, ImmutableArray<ImmutableArray<double>> Slot)
{
    public static Space Create(int d, int alphabet, int slots, ulong seed) => new(d,
        Enumerable.Range(0, alphabet).Select(a => Enumerable.Range(0, d).Select(i => Rng.Gauss(seed, a * d + i) / Math.Sqrt(d)).ToImmutableArray()).ToImmutableArray(),
        Enumerable.Range(0, slots).Select(s => Enumerable.Range(0, d).Select(i => Rng.Uniform(seed + 1, s * d + i) < 0.5 ? -1.0 : 1.0).ToImmutableArray()).ToImmutableArray());

    // Keys from token vectors: either the clean embeddings of a word, or noisy written vectors taken from a context.
    public ImmutableArray<double> BoundKey(ImmutableArray<int> word, Func<int, ImmutableArray<double>>? vec)
    {
        var acc = new double[D];
        for (var s = 0; s < word.Length; s++)
        {
            var x = vec is null ? Embed[word[s]] : vec(s);
            for (var i = 0; i < D; i++) acc[i] += x[i] * Slot[s][i];
        }
        return Vec.Normalize(acc);
    }
    public ImmutableArray<double> BagKey(ImmutableArray<int> word, Func<int, ImmutableArray<double>>? vec)
    {
        var acc = new double[D];
        for (var s = 0; s < word.Length; s++)
        {
            var x = vec is null ? Embed[word[s]] : vec(s);
            for (var i = 0; i < D; i++) acc[i] += x[i];
        }
        return Vec.Normalize(acc);
    }
}

sealed record Lexicon(ImmutableArray<ImmutableArray<int>> Words, ImmutableArray<int> BaseOf)
{
    // Each base is a multiset of 2-6 tokens; up to maxPerms distinct orderings of it become word types.
    public static Lexicon Create(int bases, int maxPerms, int alphabet, ulong seed)
    {
        var words = ImmutableArray.CreateBuilder<ImmutableArray<int>>();
        var baseOf = ImmutableArray.CreateBuilder<int>();
        var seen = new HashSet<string>();
        for (var b = 0; b < bases; b++)
        {
            var len = 2 + Rng.Int(seed, b * 100, 5);
            var tokens = Enumerable.Range(0, len).Select(i => Rng.Int(seed, b * 100 + 1 + i, alphabet)).ToImmutableArray();
            for (var p = 0; p < maxPerms; p++)
            {
                var perm = tokens.Select((t, i) => (t, key: Rng.Uniform(seed + 7, b * 1000 + p * 10 + i))).OrderBy(x => p == 0 ? 0 : x.key).Select(x => x.t).ToImmutableArray();
                if (seen.Add(string.Join(",", perm))) { words.Add(perm); baseOf.Add(b); }
            }
        }
        return new(words.ToImmutable(), baseOf.ToImmutable());
    }
    public ImmutableArray<ImmutableArray<int>> Anagrams(ImmutableArray<int> w)
    {
        var idx = Words.IndexOf(w, SeqEq.Instance);
        return Enumerable.Range(0, Words.Length).Where(i => i != idx && BaseOf[i] == BaseOf[idx]).Select(i => Words[i]).ToImmutableArray();
    }
    public int IndexOf(ImmutableArray<int> w) => Words.IndexOf(w, SeqEq.Instance);
}

sealed class SeqEq : IEqualityComparer<ImmutableArray<int>>
{
    public static readonly SeqEq Instance = new();
    public bool Equals(ImmutableArray<int> a, ImmutableArray<int> b) => a.SequenceEqual(b);
    public int GetHashCode(ImmutableArray<int> a) => a.Aggregate(17, (h, x) => h * 31 + x);
}

// A context: chunk types, flattened tokens, noisy written token vectors, true chunk starts, detected chunk starts.
sealed record Context(
    ImmutableArray<int> Types, ImmutableArray<int> Tokens, ImmutableArray<double> Written,
    ImmutableArray<int> TrueStarts, ImmutableArray<int> DetectedStarts, int TargetType, int TargetChunk,
    ImmutableArray<int> Query)
{
    public ImmutableArray<double> TokenVec(int pos, int d) => Written.Slice(pos * d, d);
    public int TrueEnd(int c) => c + 1 < TrueStarts.Length ? TrueStarts[c + 1] : Tokens.Length;

    public static Context Create(Lexicon lex, Space sp, int m, double sigma, double boundaryError, ulong seed, bool targetPresent = true)
    {
        var target = Rng.Int(seed, -1, lex.Words.Length);
        var targetWord = lex.Words[target];
        var anagrams = lex.Anagrams(targetWord).Select(lex.IndexOf).ToImmutableArray();
        // Distractors: draw uniformly, never the target; then plant up to two anagram partners (hard negatives).
        var types = Enumerable.Range(0, m).Select(c =>
        {
            var t = Rng.Int(seed, c, lex.Words.Length - 1);
            return t >= target ? t + 1 : t;
        }).ToArray();
        for (var a = 0; a < Math.Min(2, anagrams.Length); a++) types[Rng.Int(seed, 10_000 + a, m)] = anagrams[a];
        var targetChunk = Rng.Int(seed, 20_000, m);
        if (targetPresent) types[targetChunk] = target;
        else if (types[targetChunk] == target) types[targetChunk] = (target + 1) % lex.Words.Length;

        var tokens = types.SelectMany(t => lex.Words[t]).ToImmutableArray();
        var lengths = types.Select(t => lex.Words[t].Length).ToImmutableArray();
        var starts = lengths.Aggregate(ImmutableList<int>.Empty.Add(0), (acc, len) => acc.Add(acc[^1] + len)).Take(m).ToImmutableArray();
        var d = sp.D;
        var written = new double[tokens.Length * d];
        for (var p = 0; p < tokens.Length; p++)
            for (var i = 0; i < d; i++)
                written[p * d + i] = sp.Embed[tokens[p]][i] + sigma * Rng.Gauss(seed + 3, (long)p * d + i) / Math.Sqrt(d);

        // Local stage boundary detector with errors: miss a true boundary with prob p; cut inside a word with prob p/2 per gap.
        var startSet = starts.ToHashSet();
        var detected = Enumerable.Range(0, tokens.Length).Where(pos =>
            pos == 0 ||
            (startSet.Contains(pos) ? Rng.Uniform(seed + 5, pos) >= boundaryError : Rng.Uniform(seed + 6, pos) < boundaryError / 2)).ToImmutableArray();

        return new(types.ToImmutableArray(), tokens, ImmutableCollectionsMarshal.AsImmutableArray(written), starts, detected,
            target, targetPresent ? targetChunk : -1, targetWord);
    }
}

static class Methods
{
    public static ImmutableArray<bool> All(Context c, Space sp) => ImmutableArray.Create(
        Token(c, sp, slot: false, k: 0), Token(c, sp, slot: false, k: 8),
        Token(c, sp, slot: true, k: 0), Token(c, sp, slot: true, k: 8),
        Block(c, sp, 4), LocalGlobal(c, sp, bound: false), LocalGlobal(c, sp, bound: true));

    // Success for any method that selects a token span: the span holds the target's first token and at least half
    // of its tokens belong to the target word.
    static bool Hits(Context c, int from, int to)
    {
        var ts = c.TrueStarts[c.TargetChunk];
        var te = c.TrueEnd(c.TargetChunk);
        var inside = Math.Max(0, Math.Min(to, te) - Math.Max(from, ts));
        return from <= ts && ts < to && 2 * inside >= to - from;
    }

    static int ChunkOf(Context c, int pos)
    {
        var i = c.TrueStarts.BinarySearch(pos);
        return i >= 0 ? i : ~i - 1;
    }

    // Token-level single layer: score every token, softmax (beta 10), optional top-k, pick the true chunk with most mass.
    public static bool Token(Context c, Space sp, bool slot, int k)
    {
        var d = sp.D;
        var q = slot ? sp.BoundKey(c.Query, null) : sp.BagKey(c.Query, null);
        var scores = Enumerable.Range(0, c.Tokens.Length).Select(p =>
        {
            var x = c.TokenVec(p, d);
            var s = 0.0;
            if (slot)
            {
                var sl = sp.Slot[Math.Min(p - c.TrueStarts[ChunkOf(c, p)], sp.Slot.Length - 1)];
                for (var i = 0; i < d; i++) s += q[i] * x[i] * sl[i];
            }
            else for (var i = 0; i < d; i++) s += q[i] * x[i];
            return s;
        }).ToImmutableArray();
        var kept = k > 0 ? scores.Select((s, p) => (s, p)).OrderByDescending(x => x.s).Take(k).Select(x => x.p).ToImmutableHashSet()
                         : Enumerable.Range(0, scores.Length).ToImmutableHashSet();
        var w = Attention.Softmax(scores, 10);
        var mass = kept.GroupBy(p => ChunkOf(c, p)).Select(g => (chunk: g.Key, m: g.Sum(p => w[p]))).MaxBy(x => x.m);
        return mass.chunk == c.TargetChunk;
    }

    // Fixed blocks of B tokens, pooled with slot binding from the block start (no knowledge of word boundaries).
    public static bool Block(Context c, Space sp, int b)
    {
        var q = sp.BoundKey(c.Query, null);
        var best = Enumerable.Range(0, (c.Tokens.Length + b - 1) / b).Select(blk =>
        {
            var from = blk * b;
            var to = Math.Min(from + b, c.Tokens.Length);
            var key = sp.BoundKey(c.Tokens.Slice(from, to - from), s => c.TokenVec(from + s, sp.D));
            return (from, to, s: Vec.Dot(q, key));
        }).MaxBy(x => x.s);
        return Hits(c, best.from, best.to);
    }

    // Local stage forms chunks at detected boundaries (bound or bag pooling); global stage picks the best chunk.
    public static bool LocalGlobal(Context c, Space sp, bool bound)
    {
        var q = bound ? sp.BoundKey(c.Query, null) : sp.BagKey(c.Query, null);
        var starts = c.DetectedStarts;
        var best = Enumerable.Range(0, starts.Length).Select(i =>
        {
            var from = starts[i];
            var to = i + 1 < starts.Length ? starts[i + 1] : c.Tokens.Length;
            var len = Math.Min(to - from, sp.Slot.Length);
            var toks = c.Tokens.Slice(from, len);
            var key = bound ? sp.BoundKey(toks, s => c.TokenVec(from + s, sp.D)) : sp.BagKey(toks, s => c.TokenVec(from + s, sp.D));
            return (from, to, s: Vec.Dot(q, key));
        }).MaxBy(x => x.s);
        return Hits(c, best.from, best.to);
    }
}

record SinkResult(double SoftNoNull, double SoftNull, double NullMass, double Relu);

static class Sink
{
    // Value of each word type: a random unit vector. Target output: the queried word's value if present, else zero.
    static ImmutableArray<double> Value(int type, int d) =>
        Vec.Normalize(Enumerable.Range(0, d).Select(i => Rng.Gauss(0xABCDEF, (long)type * d + i)).ToArray());

    public static ImmutableArray<double> Scores(Context c, Space sp)
    {
        var q = sp.BoundKey(c.Query, null);
        return Enumerable.Range(0, c.TrueStarts.Length).Select(ch =>
        {
            var from = c.TrueStarts[ch];
            var toks = c.Tokens.Slice(from, c.TrueEnd(ch) - from);
            return Vec.Dot(q, sp.BoundKey(toks, s => c.TokenVec(from + s, sp.D)));
        }).ToImmutableArray();
    }

    public static SinkResult Run(Context c, Space sp, double beta, double theta)
    {
        var d = sp.D;
        var scores = Scores(c, sp);
        var values = c.Types.Select(t => Value(t, d)).ToImmutableArray();
        var target = c.TargetChunk >= 0 ? Value(c.TargetType, d) : ImmutableArray.CreateRange(new double[d]);

        double Mse(IEnumerable<double> w)
        {
            var wa = w.ToImmutableArray();
            var o = new double[d];
            for (var j = 0; j < values.Length; j++) for (var i = 0; i < d; i++) o[i] += wa[j] * values[j][i];
            return Enumerable.Range(0, d).Sum(i => (o[i] - target[i]) * (o[i] - target[i]));
        }

        var noNull = Attention.Softmax(scores, beta);
        var withNull = Attention.Softmax(scores.Add(theta), beta); // last entry is the null chunk, value 0
        var relu = scores.Select(s => Math.Max(0, s - theta) / (1 - theta));
        // ReLU weights are scaled so a clean exact match (score 1) gets weight 1; a noisy match gets less, which shows as amplitude loss.
        return new(Mse(noNull), Mse(withNull.Take(scores.Length)), withNull[^1], Mse(relu));
    }
}

static class Riesz
{
    // Sum of r^(alpha-1) for r = 1..n (the discrete 1-D Riesz kernel mass over a causal window of n tokens).
    public static double Mass(double alpha, int n)
    {
        var s = 0.0;
        for (var r = 1; r <= n; r++) s += Math.Pow(r, alpha - 1);
        return s;
    }

    static ImmutableArray<double> Key(Context c, Space sp, int from, int len, Func<int, double> w)
    {
        var acc = new double[sp.D];
        for (var s = 0; s < len; s++)
        {
            var x = c.TokenVec(from + s, sp.D);
            var ws = w(s);
            for (var i = 0; i < sp.D; i++) acc[i] += ws * x[i] * sp.Slot[s][i];
        }
        return Vec.Normalize(acc);
    }

    static ImmutableArray<double> QueryKey(Context c, Space sp, Func<int, double> w)
    {
        var acc = new double[sp.D];
        for (var s = 0; s < c.Query.Length; s++)
            for (var i = 0; i < sp.D; i++) acc[i] += w(s) * sp.Embed[c.Query[s]][i] * sp.Slot[s][i];
        return Vec.Normalize(acc);
    }

    // window 0 means oracle: pool exactly the true word that starts at the anchor (anchors inside words pool to their word end).
    public static bool AnchorHit(Context c, Space sp, Func<int, double> w, int window)
    {
        var q = QueryKey(c, sp, w);
        var best = Enumerable.Range(0, c.Tokens.Length).Select(p =>
        {
            var chunk = c.TrueStarts.BinarySearch(p);
            var end = chunk >= 0 ? c.TrueEnd(chunk) : c.TrueEnd(~chunk - 1);
            var len = window == 0 ? end - p : Math.Min(window, c.Tokens.Length - p);
            return (p, s: Vec.Dot(q, Key(c, sp, p, len, w)));
        }).MaxBy(x => x.s);
        return best.p == c.TrueStarts[c.TargetChunk];
    }

    public static bool StartHit(Context c, Space sp, Func<int, double> w, int window)
    {
        var q = QueryKey(c, sp, w);
        var best = c.DetectedStarts.Select(p => (p, s: Vec.Dot(q, Key(c, sp, p, Math.Min(window, c.Tokens.Length - p), w)))).MaxBy(x => x.s);
        return best.p == c.TrueStarts[c.TargetChunk];
    }
}
