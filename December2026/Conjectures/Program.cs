using System.Collections.Immutable;

// Boundary probe for the bounded-coefficient-memory conjecture (synthetic key -> value recall).
// State: association matrix C (N x V), read a^T C / a^T C 1. Budget N*V is fixed before n.
const int N = 64, V = 16, S = 4, Seeds = 20, Queries = 200;
var lengths = ImmutableArray.Create(64, 256, 1024, 4096, 16384, 65536);

Console.WriteLine($"identity: max |aggregate - tokenwise| = {Probe.IdentityGap(N, V, S, 400, 0.99):E2}");
Console.WriteLine($"order:    max |read(h) - read(shuffled h)|, no recency = {Probe.OrderGap(N, V, S, 400):E2}");
Console.WriteLine($"budget {N * V} numbers; equal-budget window = {N * V / (2 * S + 1)} records; chance = {1.0 / V:F4}");
Console.WriteLine("task            gamma    " + string.Join("", lengths.Select(n => $"{n,9}")) + "   | window " + string.Join("", lengths.Select(n => $"{n,9}")));

var cases = ImmutableArray.Create(
    new Case("A fixed K=32", 32, 0.0, 1.0),
    new Case("A fixed K=256", 256, 0.0, 1.0),
    new Case("B novel K=n", null, 0.0, 1.0),
    new Case("C rebinding", 32, 0.02, 1.0),
    new Case("C rebinding", 32, 0.02, 0.99),
    new Case("D noisy K=32", 32, 0.0, 1.0, 0.8),
    new Case("D noisy K=32", 32, 0.0, 0.99, 0.8));

foreach (var c in cases)
{
    var r = lengths.Select(n => Enumerable.Range(0, Seeds).AsParallel().AsOrdered()
        .Select(seed => Probe.Accuracy(c, n, N, V, S, Queries, (ulong)seed)).ToImmutableArray()).ToImmutableArray();
    Console.WriteLine($"{c.Name,-15} {c.Gamma,5:F2}    " + string.Join("", r.Select(x => $"{x.Average(y => y.Memory),9:F3}"))
        + "   |        " + string.Join("", r.Select(x => $"{Math.Max(x.Average(y => y.Last), x.Average(y => y.Vote)),9:F3}")));
}

// Noise = probability that a written value is a uniform random draw instead of the binding.
public sealed record Case(string Name, int? Keys, double Rebind, double Gamma, double Noise = 0.0);
public readonly record struct Score(double Memory, double Last, double Vote);
public readonly record struct Atom(int Index, double Mass);
public readonly record struct Write(int Key, int Value, int Truth);

public readonly record struct Rng(ulong State)
{
    public (ulong Bits, Rng Next) Draw()
    {
        var s = unchecked(State + 0x9E3779B97F4A7C15UL);
        var z = unchecked((s ^ (s >> 30)) * 0xBF58476D1CE4E5B9UL);
        z = unchecked((z ^ (z >> 27)) * 0x94D049BB133111EBUL);
        return (z ^ (z >> 31), new Rng(s));
    }
    public static ulong Hash(params ulong[] xs) => xs.Aggregate(17UL, (h, x) => new Rng(h ^ x).Draw().Bits);
    public static double Unit(ulong b) => (b >> 11) * (1.0 / (1UL << 53));
}

public sealed record Memory(ImmutableArray<double> C, int N, int V)
{
    public static Memory Empty(int n, int v) => new(ImmutableArray.CreateRange(Enumerable.Repeat(0.0, n * v)), n, v);

    public Memory Add(ImmutableArray<Atom> code, int value, double gamma)
    {
        var next = C.ToBuilder();                       // local builder; never escapes
        if (gamma < 1.0) for (var i = 0; i < next.Count; i++) next[i] *= gamma;
        foreach (var a in code) next[a.Index * V + value] += a.Mass;
        return this with { C = next.MoveToImmutable() };
    }

    public ImmutableArray<double> Read(ImmutableArray<Atom> q)
    {
        var raw = Enumerable.Range(0, V).Select(v => q.Sum(a => a.Mass * C[a.Index * V + v])).ToImmutableArray();
        var z = raw.Sum();
        return z > 0 ? raw.Select(x => x / z).ToImmutableArray() : raw;
    }
}

public static class Probe
{
    // Sparse simplex code: S distinct addresses, positive unit mass, a pure function of the key.
    public static ImmutableArray<Atom> Code(int key, ulong seed, int n, int s)
    {
        var picks = Enumerable.Range(0, 1000).Select(j => (int)(Rng.Hash(seed, 1, (ulong)key, (ulong)j) % (ulong)n)).Distinct().Take(s).ToImmutableArray();
        var w = picks.Select((_, j) => 0.2 + Rng.Unit(Rng.Hash(seed, 2, (ulong)key, (ulong)j))).ToImmutableArray();
        var z = w.Sum();
        return picks.Select((p, j) => new Atom(p, w[j] / z)).ToImmutableArray();
    }

    static int Best(ImmutableArray<double> p) => p.IndexOf(p.Max());

    // Every K consecutive writes visit the K keys once, so all keys are seen when n >= K.
    static ImmutableArray<Write> History(Case c, int n, int v, ulong seed) =>
        Enumerable.Range(0, n).Aggregate(
            (Bind: ImmutableDictionary<int, int>.Empty, Out: ImmutableList<Write>.Empty),
            (st, t) =>
            {
                var k = t % (c.Keys ?? n);
                var fresh = !st.Bind.TryGetValue(k, out var old) || Rng.Unit(Rng.Hash(seed, 3, (ulong)t)) < c.Rebind;
                var val = fresh ? (int)(Rng.Hash(seed, 4, (ulong)t) % (ulong)v) : old;
                var shown = Rng.Unit(Rng.Hash(seed, 6, (ulong)t)) < c.Noise ? (int)(Rng.Hash(seed, 8, (ulong)t) % (ulong)v) : val;
                return (st.Bind.SetItem(k, val), st.Out.Add(new Write(k, shown, val)));
            }).Out.ToImmutableArray();

    public static Score Accuracy(Case c, int n, int N, int V, int S, int queries, ulong seed)
    {
        var h = History(c, n, V, seed);
        var codes = h.Select(w => w.Key).Distinct().ToImmutableDictionary(k => k, k => Code(k, seed, N, S));
        var mem = h.Aggregate(Memory.Empty(N, V), (m, w) => m.Add(codes[w.Key], w.Value, c.Gamma));
        var truth = h.Aggregate(ImmutableDictionary<int, int>.Empty, (d, w) => d.SetItem(w.Key, w.Truth));
        var kept = h.TakeLast(N * V / (2 * S + 1)).ToImmutableArray();
        var last = kept.Aggregate(ImmutableDictionary<int, int>.Empty, (d, w) => d.SetItem(w.Key, w.Value));
        var vote = kept.GroupBy(w => w.Key).ToImmutableDictionary(g => g.Key, g => g.GroupBy(w => w.Value).MaxBy(x => x.Count())!.Key);
        double Acc(ImmutableDictionary<int, int> d, ImmutableArray<int> ks) => ks.Average(k => d.TryGetValue(k, out var x) ? (x == truth[k] ? 1.0 : 0.0) : 1.0 / V);
        var seen = Math.Min(c.Keys ?? n, n);
        var qs = Enumerable.Range(0, queries).Select(j => (int)(Rng.Hash(seed, 5, (ulong)j) % (ulong)seen)).ToImmutableArray();
        return new Score(
            qs.Average(k => Best(mem.Read(codes[k])) == truth[k] ? 1.0 : 0.0),
            Acc(last, qs), Acc(vote, qs));
    }

    static ImmutableArray<double> Tokenwise(ImmutableArray<Write> h, int q, int N, int V, int S, double g)
    {
        var a = Code(q, 7, N, S).ToImmutableDictionary(x => x.Index, x => x.Mass);
        var w = h.Select((x, i) => Math.Pow(g, h.Length - 1 - i) * Code(x.Key, 7, N, S).Sum(b => a.GetValueOrDefault(b.Index) * b.Mass)).ToImmutableArray();
        var z = w.Sum();
        return Enumerable.Range(0, V).Select(v => h.Select((x, i) => x.Value == v ? w[i] : 0).Sum() / z).ToImmutableArray();
    }

    static Memory Fold(IEnumerable<Write> h, int N, int V, int S, double g) =>
        h.Aggregate(Memory.Empty(N, V), (m, w) => m.Add(Code(w.Key, 7, N, S), w.Value, g));

    static double Gap(ImmutableArray<double> x, ImmutableArray<double> y) => x.Zip(y, (a, b) => Math.Abs(a - b)).Max();

    public static double IdentityGap(int N, int V, int S, int n, double g)
    {
        var h = History(new Case("", 50, 0.1, g), n, V, 7);
        var m = Fold(h, N, V, S, g);
        return Enumerable.Range(0, 50).Max(q => Gap(m.Read(Code(q, 7, N, S)), Tokenwise(h, q, N, V, S, g)));
    }

    public static double OrderGap(int N, int V, int S, int n)
    {
        var h = History(new Case("", 50, 0.1, 1), n, V, 7);
        var (m, r) = (Fold(h, N, V, S, 1), Fold(h.Select((x, i) => (x, i)).OrderBy(p => Rng.Hash(9, (ulong)p.i)).Select(p => p.x), N, V, S, 1));
        return Enumerable.Range(0, 50).Max(q => Gap(m.Read(Code(q, 7, N, S)), r.Read(Code(q, 7, N, S))));
    }
}
