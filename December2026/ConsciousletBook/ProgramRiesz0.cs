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
using System.Collections.Immutable;
using System.Numerics;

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
