// Debi Prasad Ghosh | Attention, memory and reasoning | Combined research checks
// Synthetic experiments. See --list for IDs. No external packages.
using System;
using System.Linq;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Globalization;
using System.Text.Json;
using System.IO;

namespace AttentionMemory;

internal sealed record Check(string Name, bool Passed);
internal sealed record Study(string Id, string Title, Func<ImmutableArray<Check>> Run);
internal sealed record Outcome(string Id, ImmutableArray<Check> Checks, string? Error);

internal static class Program
{
    private static readonly ImmutableArray<Study> Studies =
    [
        new("chunks", "Local then global chunk retrieval", StudyLocalThenGlobal.Run),
        new("tonelet", "Riesz kernels in the Tonelet domain", StudyRiesz0.Run),
        new("global", "Spectral compactness of global attention", StudyGlobalAttention.Run),
        new("reasoning", "Reasoning tokens as a finite cover", StudyReasoning.Run),
        new("timescales", "Four timescales of memory", StudyMemoryTime.Run),
        new("adhd-tiers", "ADHD model with four memory tiers", StudyADHD0.Run),
        new("trn", "Thalamic reticular gain model", StudyThalamic.Run),
        new("adhd-orders", "ADHD model with two fractional orders", StudyADHD.Run),
        new("diffusion", "Fractional diffusion of vocabulary codes", StudyRiesz.Run),
    ];

    public static int Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (args.Any(x => x is "--help" or "-h" or "--list"))
        {
            Console.WriteLine("AttentionMemory [all | ID ...] [--json PATH]");
            foreach (var s in Studies) Console.WriteLine($"  {s.Id,-18} {s.Title}");
            return 0;
        }
        var ids = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        string? path = null;
        for (int i = 0; i < args.Length; ++i)
        {
            if (args[i] == "--json" && path == null && i+1 < args.Length && !args[i+1].StartsWith("--"))
                path = args[++i];
            else if (args[i] == "all" || Studies.Any(s => s.Id.Equals(args[i], StringComparison.OrdinalIgnoreCase)))
                ids.Add(args[i]);
            else
            {
                Console.Error.WriteLine($"Invalid argument '{args[i]}'. See --help.");
                return 2;
            }
        }
        var results = ImmutableArray.CreateBuilder<Outcome>();
        foreach (var study in Studies)
        {
            if (ids.Count > 0 && !ids.Contains("all") && !ids.Contains(study.Id)) continue;
            Console.WriteLine($"\n=== {study.Id} | {study.Title} ===");
            try
            {
                var checks = study.Run();
                if (checks.IsDefaultOrEmpty) throw new InvalidOperationException("No checks collected.");
                results.Add(new(study.Id, checks, null));
            }
            catch (Exception ex)
            {
                results.Add(new(study.Id, ImmutableArray<Check>.Empty, ex.Message));
                Console.Error.WriteLine(ex);
            }
        }
        Console.WriteLine("\n=== Summary ===");
        foreach (var r in results)
            Console.WriteLine($"{r.Id,-18} {r.Checks.Count(x=>x.Passed),3}/{r.Checks.Length,-3} {r.Error}");
        var total = results.Sum(r=>r.Checks.Length);
        var passed = results.Sum(r=>r.Checks.Count(c=>c.Passed));
        int errors = results.Count(r=>r.Error != null);
        Console.WriteLine($"{results.Count} studies, {passed}/{total} checks passed, {errors} execution errors");
        if (path != null)
        {
            try
            {
                using var file = new FileStream(path, FileMode.CreateNew, FileAccess.Write);
                JsonSerializer.Serialize(file, new { total, passed, errors, studies = results.ToImmutable() },
                    new JsonSerializerOptions { WriteIndented = true });
            }
            catch (Exception ex) { Console.Error.WriteLine(ex.Message); return 2; }
        }
        return errors > 0 ? 2 : passed == total ? 0 : 1;
    }
}

// Source: ProgramLocalThengGlobal.cs
internal static class StudyLocalThenGlobal
{
    internal static ImmutableArray<Check> Run()
    {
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
        return all;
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
}

// Source: ProgramRiesz0.cs
internal static class StudyRiesz0
{
    internal static ImmutableArray<Check> Run()
    {
        // Riesz local attention in the Tonelet domain (Fourier, Laplace / z, wavelet). Immutable data, pure functions,
        // hash-based random numbers.
        //
        // Follow-up to LocalGlobalChunkCheck (D. P. Ghosh, 25 Dec 2026): "consider local attention as a Riesz potential",
        // "move to the Tonelet domain (Laplace, wavelet, Fourier); it becomes algebraic (multiplication)",
        // "smoothness through partial integration".
        //
        // The Riesz potential of order alpha is a convolution with |r|^(alpha-1) (one dimension). A convolution becomes a
        // multiplication in the Fourier domain (symbol ~ |xi|^-alpha), its causal form (Riemann-Liouville) becomes s^-alpha in
        // the Laplace domain and (1 - z^-1)^-alpha in the z domain, and in a wavelet basis it is close to a multiplication by
        // 2^(j alpha) at scale j. Each claim is checked numerically, together with what breaks it: the content gate exp(q.k).


        var checks = ImmutableArray.CreateBuilder<Check>();
        var alphas = ImmutableArray.Create(0.25, 0.5, 0.75);

        // ---------------------------------------------------------------------------------------------
        Console.WriteLine("1. Fourier: convolution with the Riesz kernel equals multiplication of spectra");
        {
            const int N = 1024;
            var f = Enumerable.Range(0, N).Select(i => Rng.Gauss(1, i)).ToImmutableArray();
            Console.WriteLine("      alpha   direct vs FFT (circular)   direct vs FFT (causal, zero-padded)   symbol exponent: naive log-log slope, fit A|xi|^-p + B (expect -alpha)");
            foreach (var a in alphas)
            {
                var kCirc = Enumerable.Range(0, N).Select(r => Math.Pow(Math.Min(r, N - r) + 1, a - 1)).ToImmutableArray();
                var direct = Conv.Circular(f, kCirc);
                var viaFft = Fourier.CircularConvolve(f, kCirc);
                var gap = direct.Zip(viaFft, (x, y) => Math.Abs(x - y)).Max() / direct.Max(Math.Abs);

                var kCausal = Enumerable.Range(0, N).Select(r => Math.Pow(r + 1, a - 1)).ToImmutableArray();
                var causalDirect = Conv.Causal(f, kCausal);
                var causalFft = Fourier.CircularConvolve(f.AddRange(new double[N]), kCausal.AddRange(new double[N])).Take(N).ToImmutableArray();
                var gapCausal = causalDirect.Zip(causalFft, (x, y) => Math.Abs(x - y)).Max() / causalDirect.Max(Math.Abs);

                // Symbol of the discrete kernel against |xi|^-alpha over mid frequencies (8..N/8).
                // The kernel is even, so its DFT is real. A lattice power law has symbol A |xi|^-alpha + B (B from the zeta-function
                // constant of the lattice sum), so a pure log-log slope is biased; fit A |xi|^-p + B and report p.
                var spectrum = Fourier.Fft(kCirc.Select(x => new Complex(x, 0)).ToImmutableArray());
                var pts = Enumerable.Range(4, N / 8 - 4).Select(k => ((double)k, spectrum[k].Real)).ToImmutableArray();
                var naive = Stats.Slope(pts.Select(q => (Math.Log(q.Item1), Math.Log(Math.Abs(q.Item2)))).ToImmutableArray());
                var slope = -Stats.PowerPlusConstant(pts);
                Console.WriteLine($"      {a,5:F2}   {gap,24:E1}   {gapCausal,35:E1}   {naive,14:F3}, {slope,7:F3}");
                checks.Add(new($"Convolution = spectral multiplication, alpha {a}", gap < 1e-10 && gapCausal < 1e-10));
                checks.Add(new($"Prediction: naive lattice kernel (r+1)^(alpha-1) has symbol A|xi|^-alpha + B (exponent within 0.05), alpha {a}", Math.Abs(slope + a) < 0.05));
            }
            Console.WriteLine($"      cost per sequence: direct {N * N:E2} multiply-adds, FFT about {3 * 2 * N * Math.Log2(2 * N) * 4:E2} real operations");
        }
        Console.WriteLine();

        // ---------------------------------------------------------------------------------------------
        Console.WriteLine("2. Laplace / z domain: the causal Riesz kernel with an exact algebra");
        {
            // Grunwald-Letnikov weights: coefficients of (1 - z)^-alpha. They are the discrete Riemann-Liouville integral.
            const int R = 2048;
            Console.WriteLine("      Grunwald weights g_r of (1 - z)^-alpha against the Riesz kernel r^(alpha-1) / Gamma(alpha):");
            Console.WriteLine("      alpha    r = 10     r = 100    r = 1000   (ratio, expect -> 1)");
            foreach (var a in alphas)
            {
                var g = Laplace.Grunwald(a, R);
                var ratios = ImmutableArray.Create(10, 100, 1000).Select(r => g[r] / (Math.Pow(r, a - 1) / Laplace.Gamma(a))).ToImmutableArray();
                Console.WriteLine($"      {a,5:F2}  {ratios[0],8:F4}   {ratios[1],8:F4}   {ratios[2],8:F4}");
                checks.Add(new($"Grunwald weights approach the Riesz kernel (ratio at r=1000 within 0.1%), alpha {a}", Math.Abs(ratios[2] - 1) < 1e-3));
            }
            // Semigroup: two local stages of orders a and b = one stage of order a + b (product of symbols).
            var pairs = ImmutableArray.Create((0.25, 0.25), (0.25, 0.5), (0.5, 0.5), (0.5, 0.75));
            Console.WriteLine("      composition: g(a) * g(b) against g(a + b), first 2,048 coefficients (max relative gap)");
            foreach (var (a, b) in pairs)
            {
                var composed = Conv.Causal(Laplace.Grunwald(a, R), Laplace.Grunwald(b, R));
                var direct = Laplace.Grunwald(a + b, R);
                var gap = composed.Zip(direct, (x, y) => Math.Abs(x - y) / Math.Abs(y)).Max();
                Console.WriteLine($"         {a:F2} then {b:F2} = order {a + b:F2}: gap {gap:E1}");
                checks.Add(new($"Semigroup I_a I_b = I_(a+b) exactly in the z domain ({a}, {b})", gap < 1e-11));
            }
            Console.WriteLine("      so stacking local Riesz stages raises the order: local (small alpha) composes into global (alpha near 1 and beyond).");

            // Laplace mixture: r^(alpha-1) = (1/Gamma(1-alpha)) * integral of s^-alpha e^(-s r) ds. Discretise s on a log grid:
            // K decaying exponentials, i.e. K recurrent states per channel instead of the whole history.
            Console.WriteLine("      Laplace mixture: K exponentials e^(-s_k r) fitted to r^(alpha-1) on 1 <= r <= 10,000 (max relative error)");
            Console.WriteLine("      alpha    K = 8      K = 16     K = 32     K = 64");
            var fitErrors = ImmutableDictionary.CreateBuilder<(double, int), double>();
            foreach (var a in alphas)
            {
                var errs = ImmutableArray.Create(8, 16, 32, 64).Select(k =>
                {
                    var e = Laplace.Mixture(a, k).MaxRelError(a, 10_000);
                    fitErrors[(a, k)] = e;
                    return e;
                }).ToImmutableArray();
                Console.WriteLine($"      {a,5:F2}  " + string.Join("", errs.Select(e => e.ToString("E2").PadLeft(11))));
            }
            var fe = fitErrors.ToImmutable();
            checks.Add(new("Riesz kernel fitted to 1% with 64 exponentials over four decades (all alpha)", alphas.All(a => fe[(a, 64)] < 0.01)));

            // The fitted mixture run as a recurrence equals causal convolution with the fitted kernel, at O(K) per token.
            const int T = 4096;
            var x = Enumerable.Range(0, T).Select(i => Rng.Gauss(2, i)).ToImmutableArray();
            var mix = Laplace.Mixture(0.5, 32);
            var recurrent = mix.Run(x);
            var convFitted = Conv.Causal(x, Enumerable.Range(0, T).Select(r => mix.Kernel(r + 1)).ToImmutableArray());
            var convExact = Conv.Causal(x, Enumerable.Range(0, T).Select(r => Math.Pow(r + 1, -0.5)).ToImmutableArray());
            var gapRec = recurrent.Zip(convFitted, (p, q) => Math.Abs(p - q)).Max() / convFitted.Max(Math.Abs);
            var relOut = Math.Sqrt(recurrent.Zip(convExact, (p, q) => (p - q) * (p - q)).Sum() / convExact.Sum(v => v * v));
            Console.WriteLine($"      alpha 0.5, K = 32, T = {T}: recurrence vs convolution with fitted kernel {gapRec:E1}; vs exact Riesz output, relative RMS {relOut:E2}");
            Console.WriteLine($"      cost per token: recurrence {32} states, convolution grows with t (mean {T / 2})");
            checks.Add(new("K-state recurrence reproduces the fitted causal convolution exactly", gapRec < 1e-10));
            checks.Add(new("K = 32 recurrence matches exact Riesz attention to 1% RMS", relOut < 0.01));
        }
        Console.WriteLine();

        // ---------------------------------------------------------------------------------------------
        Console.WriteLine("3. Wavelet domain: Riesz operator (symbol |xi|^-alpha) is nearly a multiplication by scale");
        {
            const int N = 256;
            Console.WriteLine("      share of operator energy on the diagonal (Fourier is exactly 1)");
            Console.WriteLine("      alpha   Haar diag   Haar same-scale   D4 diag   D4 same-scale   level-to-level gain (coarser/finer; expect 2^alpha)");
            foreach (var a in alphas)
            {
                var op = Fourier.SymbolOperator(N, xi => xi == 0 ? 0 : Math.Pow(Math.Abs(xi), -a));
                foreach (var (name, w) in new[] { ("Haar", Wavelet.Haar), ("D4", Wavelet.D4) })
                {
                    var (basis, level) = Wavelet.Basis(N, w);
                    var b = Mat.Mul(Mat.Mul(basis, op), Mat.Transpose(basis));
                    var total = b.SelectMany(r => r).Sum(v => v * v);
                    var diag = Enumerable.Range(0, N).Sum(i => b[i][i] * b[i][i]) / total;
                    var sameScale = Enumerable.Range(0, N).Sum(i => Enumerable.Range(0, N).Where(j => level[j] == level[i]).Sum(j => b[i][j] * b[i][j])) / total;
                    var levels = level.Where(l => l >= 0).Distinct().OrderBy(l => l).ToImmutableArray();
                    var means = levels.Select(l => Enumerable.Range(0, N).Where(i => level[i] == l).Average(i => b[i][i])).ToImmutableArray();
                    var gains = means.Zip(means.Skip(1), (fine, coarse) => coarse / fine).Take(levels.Length - 2).ToImmutableArray(); // skip the two coarsest
                    if (name == "Haar") Console.Write($"      {a,5:F2}   {diag,9:F3}   {sameScale,15:F3}");
                    else
                    {
                        Console.WriteLine($"   {diag,7:F3}   {sameScale,13:F3}   {string.Join(" ", gains.Select(g => g.ToString("F3")))}  (2^a = {Math.Pow(2, a):F3})");
                        checks.Add(new($"D4 wavelet: Riesz operator mostly within scale (> 0.85), alpha {a}", sameScale > 0.85));
                        checks.Add(new($"Gain per level is about 2^alpha (fine levels within 10%), alpha {a}", gains.Take(4).All(g => Math.Abs(g / Math.Pow(2, a) - 1) < 0.1)));
                    }
                }
            }
        }
        Console.WriteLine();

        // ---------------------------------------------------------------------------------------------
        Console.WriteLine("4. What breaks the multiplication: the content gate. Operator A_ij = exp(beta q_i.k_j) r^(alpha-1), rows normalised");
        {
            const int N = 128;
            const int Dk = 16;
            var keys = Enumerable.Range(0, N).Select(i => Enumerable.Range(0, Dk).Select(j => Rng.Gauss(3, i * Dk + j) / Math.Sqrt(Dk)).ToImmutableArray()).ToImmutableArray();
            var queries = Enumerable.Range(0, N).Select(i => Enumerable.Range(0, Dk).Select(j => Rng.Gauss(6, i * Dk + j) / Math.Sqrt(Dk)).ToImmutableArray()).ToImmutableArray();
            Console.WriteLine("      beta    share of energy on the Fourier diagonal (1 = pure multiplication); queries independent of keys");
            var shares = ImmutableArray.CreateBuilder<double>();
            foreach (var beta in ImmutableArray.Create(0.0, 1.0, 3.0, 10.0))
            {
                var a = Enumerable.Range(0, N).Select(i =>
                {
                    var row = Enumerable.Range(0, N).Select(j => Math.Exp(beta * Dot(queries[i], keys[j])) * Math.Pow(Math.Min(Math.Abs(i - j), N - Math.Abs(i - j)) + 1, -0.5)).ToImmutableArray();
                    var z = row.Sum();
                    return row.Select(v => v / z).ToImmutableArray();
                }).ToImmutableArray();
                var share = Fourier.DiagonalShare(a);
                shares.Add(share);
                Console.WriteLine($"      {beta,4:F1}    {share:F4}");
            }
            checks.Add(new("Position-only Riesz (beta 0) is exactly diagonal in Fourier", Math.Abs(shares[0] - 1) < 1e-10));
            checks.Add(new("Content gating leaves the Fourier diagonal (share < 0.5 at beta 10)", shares[^1] < 0.5));
            Console.WriteLine("      the position kernel multiplies; the content gate is a product in time, i.e. a convolution across frequencies.");
        }
        Console.WriteLine();

        // ---------------------------------------------------------------------------------------------
        Console.WriteLine("5. Smoothness through partial (fractional) integration");
        {
            // A rough token stream: one random value per token held for 4 samples (piecewise constant, like a token sequence),
            // plus white noise. Fractional integration of order alpha should steepen the power spectrum by 2 alpha and raise the
            // increment (Holder) exponent by alpha.
            const int N = 8192;
            var white = Enumerable.Range(0, N).Select(i => Rng.Gauss(4, i)).ToImmutableArray();
            var orders = ImmutableArray.Create(0.0, 0.25, 0.5, 0.75, 1.0, 1.25);
            Console.WriteLine("      alpha   spectral slope (expect -2 alpha)   increment exponent H (expect alpha - 0.5, for alpha in (0.5, 1.5))   lag-1 correlation");
            foreach (var a in orders)
            {
                var y = a == 0 ? white : Fourier.ApplySymbol(white, xi => xi == 0 ? 0 : Math.Pow(Math.Abs(xi) * 2 * Math.PI / N, -a));
                var spec = Fourier.Fft(y.Select(v => new Complex(v, 0)).ToImmutableArray());
                var bands = Enumerable.Range(0, 8).Select(bnd =>
                {
                    var lo = 4 << bnd; var hi = Math.Min(N / 2, 8 << bnd);
                    return (Math.Log((lo + hi) / 2.0), Math.Log(Enumerable.Range(lo, hi - lo).Average(k => spec[k].Magnitude * spec[k].Magnitude)));
                }).Where(p => p.Item1 < Math.Log(N / 4)).ToImmutableArray();
                var slope = Stats.Slope(bands);
                var incr = ImmutableArray.Create(1, 2, 4, 8, 16).Select(h => (Math.Log(h), 0.5 * Math.Log(Enumerable.Range(0, N).Average(i => Math.Pow(y[(i + h) % N] - y[i], 2))))).ToImmutableArray();
                var hurst = Stats.Slope(incr);
                var mean = y.Average();
                var lag1 = Enumerable.Range(0, N).Sum(i => (y[i] - mean) * (y[(i + 1) % N] - mean)) / y.Sum(v => (v - mean) * (v - mean));
                Console.WriteLine($"      {a,5:F2}   {slope,24:F3}   {hurst,44:F3}   {lag1,30:F3}");
                checks.Add(new($"Spectrum steepens by 2 alpha (within 0.25), alpha {a}", Math.Abs(slope + 2 * a) < 0.25));
                if (a > 0.5 && a < 1.5) checks.Add(new($"Increment exponent rises to alpha - 0.5 (within 0.1), alpha {a}", Math.Abs(hurst - (a - 0.5)) < 0.1));
            }
            Console.WriteLine("      reading: each unit of alpha buys one order of smoothness; the price is resolution. Section 5 of LocalGlobalChunkCheck");
            Console.WriteLine("      shows the same trade in retrieval: alpha above about 0.25 blurs neighbouring words into the chunk key.");
        }
        Console.WriteLine();

        // ---------------------------------------------------------------------------------------------
        Console.WriteLine("6. Littlewood-Paley decomposition: dyadic bands, Riesz as one multiplier per band");
        {
            // Sharp dyadic bands: Delta_j keeps |xi| in [2^j, 2^(j+1)); Delta_-1 keeps xi = 0. Sum of bands = identity.
            const int N = 8192;
            var f = Enumerable.Range(0, N).Select(i => Rng.Gauss(5, i)).ToImmutableArray();
            var bandsJ = Enumerable.Range(0, 12).ToImmutableArray(); // 2^12 = N/2
            Func<int, int> bandOf = xi => xi == 0 ? -1 : (int)Math.Floor(Math.Log2(Math.Abs(xi)) + 1e-12);
            var pieces = bandsJ.Prepend(-1).Append(12).Select(j => Fourier.ApplySymbol(f, xi => bandOf(xi) == j ? 1.0 : 0.0)).ToImmutableArray();
            var recon = Enumerable.Range(0, N).Select(i => pieces.Sum(pc => pc[i])).ToImmutableArray();
            var reconGap = recon.Zip(f, (a, b) => Math.Abs(a - b)).Max();
            var orth = pieces.SelectMany((pa, a) => pieces.Skip(a + 1).Select(pb => Math.Abs(pa.Zip(pb, (x, y) => x * y).Sum()))).Max();
            Console.WriteLine($"      sum of bands = signal: max gap {reconGap:E1}; bands mutually orthogonal: max |<D_a f, D_b f>| {orth:E1}");
            checks.Add(new("Littlewood-Paley bands reconstruct the signal and are orthogonal", reconGap < 1e-10 && orth < 1e-6));

            Console.WriteLine("      alpha   band-wise ratio ||I_a D_j f|| / (2^(-j a) ||D_j f||), j = 0..11 (bound [2^-a, 1])      dyadic step multiplier: relative error");
            foreach (var a in alphas)
            {
                Func<int, double> riesz = xi => xi == 0 ? 0 : Math.Pow(Math.Abs(xi), -a);
                var ratios = bandsJ.Select(j =>
                {
                    var dj = Fourier.ApplySymbol(f, xi => bandOf(xi) == j ? 1.0 : 0.0);
                    var idj = Fourier.ApplySymbol(dj, riesz);
                    return Math.Sqrt(idj.Sum(v => v * v)) / (Math.Pow(2, -j * a) * Math.Sqrt(dj.Sum(v => v * v)));
                }).ToImmutableArray();
                // Replace |xi|^-a by the constant 2^(-j a) on band j (one number per band) and compare outputs.
                var exact = Fourier.ApplySymbol(f, riesz);
                var stepped = Fourier.ApplySymbol(f, xi => xi == 0 ? 0 : Math.Pow(2, -bandOf(xi) * a));
                var midpoint = Fourier.ApplySymbol(f, xi => xi == 0 ? 0 : Math.Pow(1.5 * Math.Pow(2, bandOf(xi)), -a));
                double Rel(ImmutableArray<double> y) => Math.Sqrt(y.Zip(exact, (p, q) => (p - q) * (p - q)).Sum() / exact.Sum(v => v * v));
                Console.WriteLine($"      {a,5:F2}   {string.Join(" ", ratios.Select(r => r.ToString("F2")))}   left edge {Rel(stepped):F3}, band centre {Rel(midpoint):F3}");
                checks.Add(new($"Every band ratio lies in [2^-alpha, 1], alpha {a}", ratios.All(r => r >= Math.Pow(2, -a) - 1e-9 && r <= 1 + 1e-9)));
            }
            Console.WriteLine("      so in the Littlewood-Paley (Tonelet) domain a Riesz stage is one gain per octave, 2^(-j alpha), exact to within the factor 2^alpha");
            Console.WriteLine("      across each octave; the smoothness gain of Section 5 is this octave-by-octave attenuation (a Besov-norm shift by alpha).");

            // Composition is exact per band too: gains multiply.
            var g1 = Fourier.ApplySymbol(Fourier.ApplySymbol(f, xi => xi == 0 ? 0 : Math.Pow(Math.Abs(xi), -0.25)), xi => xi == 0 ? 0 : Math.Pow(Math.Abs(xi), -0.5));
            var g2 = Fourier.ApplySymbol(f, xi => xi == 0 ? 0 : Math.Pow(Math.Abs(xi), -0.75));
            var compGap = g1.Zip(g2, (a, b) => Math.Abs(a - b)).Max() / g2.Max(Math.Abs);
            Console.WriteLine($"      I_0.25 then I_0.5 against I_0.75 (Fourier symbols): gap {compGap:E1}");
            checks.Add(new("Riesz orders add under composition in the Fourier domain", compGap < 1e-10));
        }
        Console.WriteLine();

        var all = checks.ToImmutable();
        foreach (var c in all) Console.WriteLine($"   [{(c.Passed ? "pass" : "FAIL")}] {c.Name}");
        Console.WriteLine($"{all.Count(c => c.Passed)}/{all.Length} checks passed");

        static double Dot(ImmutableArray<double> a, ImmutableArray<double> b) => a.Zip(b, (x, y) => x * y).Sum();

        // =============================================================================================
        return all;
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
        // Least squares y = A x^-p + B over a grid of p (A, B linear for each p); returns the best p.
        public static double PowerPlusConstant(ImmutableArray<(double X, double Y)> pts) =>
            Enumerable.Range(1, 2000).Select(i => i / 1000.0).MinBy(p =>
            {
                var z = pts.Select(q => Math.Pow(q.X, -p)).ToImmutableArray();
                var mz = z.Average(); var my = pts.Average(q => q.Y);
                var a = z.Zip(pts, (zi, q) => (zi - mz) * (q.Y - my)).Sum() / z.Sum(zi => (zi - mz) * (zi - mz));
                var b = my - a * mz;
                return z.Zip(pts, (zi, q) => Math.Pow(q.Y - a * zi - b, 2)).Sum();
            });

        public static double Slope(ImmutableArray<(double X, double Y)> p)
        {
            var mx = p.Average(v => v.X); var my = p.Average(v => v.Y);
            return p.Sum(v => (v.X - mx) * (v.Y - my)) / p.Sum(v => (v.X - mx) * (v.X - mx));
        }
    }

    static class Conv
    {
        public static ImmutableArray<double> Circular(ImmutableArray<double> f, ImmutableArray<double> k) =>
            Enumerable.Range(0, f.Length).Select(i => Enumerable.Range(0, f.Length).Sum(j => k[((i - j) % f.Length + f.Length) % f.Length] * f[j])).ToImmutableArray();
        public static ImmutableArray<double> Causal(ImmutableArray<double> f, ImmutableArray<double> k) =>
            Enumerable.Range(0, f.Length).Select(i => { var s = 0.0; for (var j = 0; j <= i; j++) s += k[i - j] * f[j]; return s; }).ToImmutableArray();
    }

    static class Fourier
    {
        public static ImmutableArray<Complex> Fft(ImmutableArray<Complex> x, bool inverse = false)
        {
            var n = x.Length;
            if (n == 1) return x;
            var even = Fft(Enumerable.Range(0, n / 2).Select(i => x[2 * i]).ToImmutableArray(), inverse);
            var odd = Fft(Enumerable.Range(0, n / 2).Select(i => x[2 * i + 1]).ToImmutableArray(), inverse);
            var sign = inverse ? 1 : -1;
            var tw = Enumerable.Range(0, n / 2).Select(k => Complex.FromPolarCoordinates(1, sign * 2 * Math.PI * k / n) * odd[k]).ToImmutableArray();
            return Enumerable.Range(0, n).Select(k => k < n / 2 ? even[k] + tw[k] : even[k - n / 2] - tw[k - n / 2]).ToImmutableArray();
        }
        static ImmutableArray<double> Inverse(ImmutableArray<Complex> s) => Fft(s, inverse: true).Select(c => c.Real / s.Length).ToImmutableArray();

        public static ImmutableArray<double> CircularConvolve(ImmutableArray<double> f, ImmutableArray<double> k)
        {
            var ff = Fft(f.Select(v => new Complex(v, 0)).ToImmutableArray());
            var kk = Fft(k.Select(v => new Complex(v, 0)).ToImmutableArray());
            return Inverse(ff.Zip(kk, (a, b) => a * b).ToImmutableArray());
        }
        // Multiply by a real even symbol sigma(xi), xi the signed integer frequency.
        public static ImmutableArray<double> ApplySymbol(ImmutableArray<double> f, Func<int, double> sigma)
        {
            var n = f.Length;
            var ff = Fft(f.Select(v => new Complex(v, 0)).ToImmutableArray());
            return Inverse(ff.Select((c, k) => c * sigma(k <= n / 2 ? k : k - n)).ToImmutableArray());
        }
        public static ImmutableArray<ImmutableArray<double>> SymbolOperator(int n, Func<int, double> sigma)
        {
            var cols = Enumerable.Range(0, n).Select(j => ApplySymbol(Enumerable.Range(0, n).Select(i => i == j ? 1.0 : 0.0).ToImmutableArray(), sigma)).ToImmutableArray();
            return Enumerable.Range(0, n).Select(i => Enumerable.Range(0, n).Select(j => cols[j][i]).ToImmutableArray()).ToImmutableArray();
        }
        // Share of ||F A F*||^2 on its diagonal (F unitary DFT). 1 exactly for any circulant (shift-invariant) A.
        public static double DiagonalShare(ImmutableArray<ImmutableArray<double>> a)
        {
            var n = a.Length;
            var colsF = Enumerable.Range(0, n).Select(j => Fft(Enumerable.Range(0, n).Select(i => new Complex(a[i][j], 0)).ToImmutableArray())).ToImmutableArray(); // F A, by columns
            var rows = Enumerable.Range(0, n).Select(k => Fft(Enumerable.Range(0, n).Select(j => Complex.Conjugate(colsF[j][k])).ToImmutableArray())).ToImmutableArray(); // conj of (F A F*) rows
            var total = rows.SelectMany(r => r).Sum(c => c.Magnitude * c.Magnitude);
            return Enumerable.Range(0, n).Sum(k => rows[k][k].Magnitude * rows[k][k].Magnitude) / total;
        }
    }

    static class Laplace
    {
        public static ImmutableArray<double> Grunwald(double alpha, int n) =>
            Enumerable.Range(1, n - 1).Aggregate(ImmutableList.Create(1.0), (acc, r) => acc.Add(acc[^1] * (r - 1 + alpha) / r)).ToImmutableArray();

        // Lanczos approximation (g = 7), accurate to about 1e-15 for positive arguments.
        public static double Gamma(double x)
        {
            if (x < 0.5) return Math.PI / (Math.Sin(Math.PI * x) * Gamma(1 - x));
            double[] c = { 0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
                           12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7 };
            x -= 1;
            var a = c[0];
            var t = x + 7.5;
            for (var i = 1; i < 9; i++) a += c[i] / (x + i);
            return Math.Sqrt(2 * Math.PI) * Math.Pow(t, x + 0.5) * Math.Exp(-t) * a;
        }

        // r^(alpha-1) = (1/Gamma(1-alpha)) * int_0^inf s^-alpha e^(-s r) ds; with s = e^u, ds = s du: trapezoid on u.
        public static Mixture Mixture(double alpha, int k)
        {
            const double uLo = -36.0, uHi = 4.0; // s from 2e-16 to 55: the heavy tail needs very slow rates (truncation ~ (s_min r)^(1-alpha))
            var h = (uHi - uLo) / (k - 1);
            var nodes = Enumerable.Range(0, k).Select(i => Math.Exp(uLo + i * h)).ToImmutableArray();
            var weights = nodes.Select((s, i) => (i == 0 || i == k - 1 ? 0.5 : 1.0) * h * Math.Pow(s, 1 - alpha) / Gamma(1 - alpha)).ToImmutableArray();
            return new(nodes, weights);
        }
    }

    sealed record Mixture(ImmutableArray<double> Rates, ImmutableArray<double> Weights)
    {
        public double Kernel(double r) => Rates.Zip(Weights, (s, w) => w * Math.Exp(-s * r)).Sum();
        public double MaxRelError(double alpha, int rMax) =>
            Enumerable.Range(1, rMax).Max(r => Math.Abs(Kernel(r) / Math.Pow(r, alpha - 1) - 1));
        // y_k(t) = e^(-s_k) y_k(t-1) + e^(-s_k) x(t) with output sum w_k y_k(t): kernel sum_k w_k e^(-s_k (r+1)) at lag r.
        public ImmutableArray<double> Run(ImmutableArray<double> x)
        {
            var decay = Rates.Select(s => Math.Exp(-s)).ToImmutableArray();
            return x.Aggregate((state: ImmutableArray.CreateRange(new double[Rates.Length]), outs: ImmutableList<double>.Empty), (acc, xt) =>
            {
                var next = acc.state.Select((y, k) => decay[k] * (y + xt)).ToImmutableArray();
                return (next, acc.outs.Add(next.Zip(Weights, (y, w) => y * w).Sum()));
            }).outs.ToImmutableArray();
        }
    }

    static class Wavelet
    {
        public static readonly ImmutableArray<double> Haar = ImmutableArray.Create(1 / Math.Sqrt(2), 1 / Math.Sqrt(2));
        public static readonly ImmutableArray<double> D4 = ImmutableArray.Create(
            (1 + Math.Sqrt(3)) / (4 * Math.Sqrt(2)), (3 + Math.Sqrt(3)) / (4 * Math.Sqrt(2)),
            (3 - Math.Sqrt(3)) / (4 * Math.Sqrt(2)), (1 - Math.Sqrt(3)) / (4 * Math.Sqrt(2)));

        // Periodic orthonormal DWT down to 4 approximation coefficients. Output order: details of level 0 (finest) first,
        // then coarser levels, then the approximation. Level label -1 marks the approximation.
        static ImmutableArray<double> Transform(ImmutableArray<double> x, ImmutableArray<double> h)
        {
            var g = Enumerable.Range(0, h.Length).Select(k => (k % 2 == 0 ? 1 : -1) * h[h.Length - 1 - k]).ToImmutableArray();
            ImmutableArray<double> Step(ImmutableArray<double> a, ImmutableArray<double> filt) =>
                Enumerable.Range(0, a.Length / 2).Select(i => Enumerable.Range(0, filt.Length).Sum(k => filt[k] * a[(2 * i + k) % a.Length])).ToImmutableArray();
            var details = ImmutableArray<double>.Empty;
            var approx = x;
            while (approx.Length > 4)
            {
                details = details.AddRange(Step(approx, g));
                approx = Step(approx, h);
            }
            return details.AddRange(approx);
        }
        public static (ImmutableArray<ImmutableArray<double>> Basis, ImmutableArray<int> Level) Basis(int n, ImmutableArray<double> h)
        {
            var cols = Enumerable.Range(0, n).Select(j => Transform(Enumerable.Range(0, n).Select(i => i == j ? 1.0 : 0.0).ToImmutableArray(), h)).ToImmutableArray();
            var w = Enumerable.Range(0, n).Select(i => Enumerable.Range(0, n).Select(j => cols[j][i]).ToImmutableArray()).ToImmutableArray();
            var level = ImmutableArray.CreateBuilder<int>();
            var len = n / 2; var l = 0;
            while (2 * len > 4) { level.AddRange(Enumerable.Repeat(l, len)); len /= 2; l++; }
            level.AddRange(Enumerable.Repeat(-1, n - level.Count));
            return (w, level.ToImmutable());
        }
    }

    static class Mat
    {
        public static ImmutableArray<ImmutableArray<double>> Transpose(ImmutableArray<ImmutableArray<double>> a) =>
            Enumerable.Range(0, a[0].Length).Select(j => Enumerable.Range(0, a.Length).Select(i => a[i][j]).ToImmutableArray()).ToImmutableArray();
        public static ImmutableArray<ImmutableArray<double>> Mul(ImmutableArray<ImmutableArray<double>> a, ImmutableArray<ImmutableArray<double>> b)
        {
            var bt = Transpose(b);
            return a.Select(r => bt.Select(c => { var s = 0.0; for (var k = 0; k < r.Length; k++) s += r[k] * c[k]; return s; }).ToImmutableArray()).ToImmutableArray();
        }
    }
}

// Source: ProgramGlobalAttention.cs
internal static class StudyGlobalAttention
{
    internal static ImmutableArray<Check> Run()
    {
        // Global attention as compactness. Immutable data, pure functions, no random numbers.
        //
        // D. P. Ghosh, 25 Dec 2026: "The role of global attention is compactness" (after: local attention supplies smoothness).
        // Reading tested here (an interpretation): the global stage is a compact operator, so a context of any length is
        // summarised by a fixed, finite number of modes. For the Riesz memory of order alpha:
        //   * operator-norm compactness: the error of keeping the K strongest modes is sigma_(K+1)/sigma_1, which should not
        //     depend on the context length N (true for every alpha > 0);
        //   * Hilbert-Schmidt (energy) compactness: the number of modes holding 99% of the energy should stay bounded as N grows,
        //     which needs sum sigma^2 < infinity, i.e. alpha > 1/2.
        // Part 1 uses the periodic operator (singular values |k|^-alpha exactly). Part 2 checks the causal Grunwald operator
        // (lower-triangular Toeplitz) by a Jacobi eigen-decomposition of A^T A.

        var checks = ImmutableArray.CreateBuilder<Check>();
        var alphas = ImmutableArray.Create(0.25, 0.5, 0.75, 1.0);
        var sizes = ImmutableArray.Create(256, 1024, 4096, 16384, 65536);

        Console.WriteLine("1. Periodic Riesz operator, singular values |k|^-alpha (k = +-1, +-2, ...), context length N");
        Console.WriteLine("   (a) modes needed for 99% of the energy (Hilbert-Schmidt)");
        Console.WriteLine("      alpha " + string.Join("", sizes.Select(n => $"N={n}".PadLeft(10))) + "   share of N at the largest N");
        var hs = ImmutableDictionary.CreateBuilder<(double, int), int>();
        foreach (var a in alphas)
        {
            var counts = sizes.Select(n => Spectra.ModesFor(Spectra.Periodic(a, n), 0.99)).ToImmutableArray();
            for (var i = 0; i < sizes.Length; i++) hs[(a, sizes[i])] = counts[i];
            Console.WriteLine($"      {a,5:F2} " + string.Join("", counts.Select(c => c.ToString().PadLeft(10))) + $"   {(double)counts[^1] / sizes[^1],8:P2}");
        }
        var h = hs.ToImmutable();
        checks.Add(new("Prediction: alpha > 1/2: energy mode count is bounded (grows < 25% from N = 4,096 to 65,536)",
            new[] { 0.75, 1.0 }.All(a => h[(a, 65536)] < 1.25 * h[(a, 4096)])));
        checks.Add(new("alpha < 1/2: energy mode count grows in proportion to N (share of N roughly constant, ratio of shares 0.8-1.25)",
            Math.Abs((double)h[(0.25, 65536)] / 65536 / ((double)h[(0.25, 4096)] / 4096) - 1) < 0.25));

        Console.WriteLine("   (b) modes needed for operator-norm error 1% (sigma_(K+1) / sigma_1 <= 0.01); expected 2 * 100^(1/alpha)");
        Console.WriteLine("      alpha " + string.Join("", sizes.Select(n => $"N={n}".PadLeft(10))));
        foreach (var a in alphas)
        {
            var counts = sizes.Select(n => Spectra.ModesForNorm(Spectra.Periodic(a, n), 0.01)).ToImmutableArray();
            Console.WriteLine($"      {a,5:F2} " + string.Join("", counts.Select(c => (c < 0 ? "all" : c.ToString()).PadLeft(10))) + $"   (expected {2 * Math.Pow(100, 1 / a):F0})");
        }
        var k1 = Spectra.ModesForNorm(Spectra.Periodic(1.0, 4096), 0.01);
        var k2 = Spectra.ModesForNorm(Spectra.Periodic(1.0, 65536), 0.01);
        checks.Add(new("Operator-norm mode count does not depend on N once N is large enough (alpha 1)", k1 == k2));
        Console.WriteLine("   reading: in norm, every alpha > 0 gives a compact operator, but for small alpha the fixed number of modes is huge");
        Console.WriteLine("   (2 * 100^4 = 2e8 at alpha 0.25), so in practice the summary is compact only for alpha near or above 1/2.");
        Console.WriteLine();

        Console.WriteLine("2. Causal Grunwald operator (lower-triangular Toeplitz, coefficients of (1 - z^-1)^-alpha), singular values by Jacobi");
        Console.WriteLine("      alpha    N    modes for 99% energy   share of N   sigma_10/sigma_1   sigma_50/sigma_1");
        var causal = ImmutableDictionary.CreateBuilder<(double, int), int>();
        foreach (var a in alphas)
            foreach (var n in ImmutableArray.Create(64, 128, 256))
            {
                var sv = Spectra.Causal(a, n);
                var c = Spectra.ModesFor(sv, 0.99);
                causal[(a, n)] = c;
                Console.WriteLine($"      {a,5:F2} {n,5} {c,20} {(double)c / n,12:P1} {sv[9] / sv[0],18:E2} {sv[49] / sv[0],18:E2}");
            }
        var cz = causal.ToImmutable();
        checks.Add(new("Causal form agrees: share of N needed for 99% energy falls as N grows when alpha = 1, stays when alpha = 0.25",
            (double)cz[(1.0, 256)] / 256 < (double)cz[(1.0, 64)] / 64 && (double)cz[(0.25, 256)] / 256 > 0.8 * cz[(0.25, 64)] / 64.0));
        Console.WriteLine();
        Console.WriteLine("Summary: local stages with small alpha are smooth but not compact (their summary grows with the context);");
        Console.WriteLine("stacking them (orders add, TransformRieszCheck) past alpha = 1/2 gives a Hilbert-Schmidt operator whose summary");
        Console.WriteLine("has a bounded number of modes however long the context. That is the sense in which the global stage is compact.");
        Console.WriteLine();
        var all = checks.ToImmutable();
        foreach (var c in all) Console.WriteLine($"   [{(c.Passed ? "pass" : "FAIL")}] {c.Name}");
        Console.WriteLine($"{all.Count(c => c.Passed)}/{all.Length} checks passed");
        return all;
    }

    static class Spectra
    {
        // Singular values of the periodic Riesz operator on N points, sorted descending (the zero mode excluded).
        public static ImmutableArray<double> Periodic(double alpha, int n) =>
            Enumerable.Range(1, n / 2).SelectMany(k => k == n / 2 ? new[] { Math.Pow(k, -alpha) } : new[] { Math.Pow(k, -alpha), Math.Pow(k, -alpha) })
                .OrderByDescending(v => v).Take(n - 1).ToImmutableArray();

        public static int ModesFor(ImmutableArray<double> sv, double share)
        {
            var total = sv.Sum(v => v * v);
            var acc = 0.0;
            for (var i = 0; i < sv.Length; i++) { acc += sv[i] * sv[i]; if (acc >= share * total) return i + 1; }
            return sv.Length;
        }
        public static int ModesForNorm(ImmutableArray<double> sv, double tol)
        {
            for (var i = 0; i < sv.Length - 1; i++) if (sv[i + 1] / sv[0] <= tol) return i + 1;
            return -1;
        }

        // Singular values of the causal Grunwald Toeplitz matrix via cyclic Jacobi on B = A^T A (a private working copy).
        public static ImmutableArray<double> Causal(double alpha, int n)
        {
            var g = Enumerable.Range(1, n - 1).Aggregate(ImmutableList.Create(1.0), (acc, r) => acc.Add(acc[^1] * (r - 1 + alpha) / r)).ToImmutableArray();
            double A(int i, int j) => i >= j ? g[i - j] : 0;
            var b = new double[n, n];
            for (var i = 0; i < n; i++)
                for (var j = i; j < n; j++)
                {
                    var s = 0.0;
                    for (var k = Math.Max(i, j); k < n; k++) s += A(k, i) * A(k, j);
                    b[i, j] = s; b[j, i] = s;
                }
            for (var sweep = 0; sweep < 60; sweep++)
            {
                var off = 0.0;
                for (var p = 0; p < n; p++) for (var q = p + 1; q < n; q++) off += b[p, q] * b[p, q];
                if (off < 1e-22) break;
                for (var p = 0; p < n - 1; p++)
                    for (var q = p + 1; q < n; q++)
                    {
                        if (Math.Abs(b[p, q]) < 1e-300) continue;
                        var theta = (b[q, q] - b[p, p]) / (2 * b[p, q]);
                        var t = Math.Sign(theta) / (Math.Abs(theta) + Math.Sqrt(theta * theta + 1));
                        if (theta == 0) t = 1;
                        var c = 1 / Math.Sqrt(t * t + 1); var s = t * c;
                        for (var k = 0; k < n; k++)
                        {
                            var bkp = b[k, p]; var bkq = b[k, q];
                            b[k, p] = c * bkp - s * bkq; b[k, q] = s * bkp + c * bkq;
                        }
                        for (var k = 0; k < n; k++)
                        {
                            var bpk = b[p, k]; var bqk = b[q, k];
                            b[p, k] = c * bpk - s * bqk; b[q, k] = s * bpk + c * bqk;
                        }
                    }
            }
            return Enumerable.Range(0, n).Select(i => Math.Sqrt(Math.Max(0, b[i, i]))).OrderByDescending(v => v).ToImmutableArray();
        }
    }
}

// Source: ProgramReasoning.cs
internal static class StudyReasoning
{
    internal static ImmutableArray<Check> Run()
    {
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
        return all;
    }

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
}

// Source: ProgramMemoryTime.cs
internal static class StudyMemoryTime
{
    internal static ImmutableArray<Check> Run()
    {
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
        return all;
    }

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
}

// Source: ProgramADHD0.cs
internal static class StudyADHD0
{
    internal static ImmutableArray<Check> Run()
    {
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
        return all;
    }

    record Fault(string Name, ImmutableArray<double> Gains, bool Jagged);

    // =============================================================================================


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
}

// Source: ProgramThalamic.cs
internal static class StudyThalamic
{
    internal static ImmutableArray<Check> Run()
    {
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
        return all;
    }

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
}

// Source: ProgramADHD.cs
internal static class StudyADHD
{
    internal static ImmutableArray<Check> Run()
    {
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
        return all;
    }

    record Config(string Name, double AL, double AG, double Balance);
    record Row(string Name, double Rough, double Compact, double Sd, double S4, double Disc, double SdNorm);

    // =============================================================================================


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
}

// Source: ProgramRiesz.cs
internal static class StudyRiesz
{
    internal static ImmutableArray<Check> Run()
    {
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
        return all;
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
}
