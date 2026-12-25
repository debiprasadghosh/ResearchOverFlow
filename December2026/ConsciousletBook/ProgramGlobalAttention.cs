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
using System.Collections.Immutable;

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

record Check(string Name, bool Passed);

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
