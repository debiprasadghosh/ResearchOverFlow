// LibraryUnconsciousness.cs
// Illustrative reference sketch for the paper "Library Unconsciousness" (SCA series).
// Target: C# 12 / .NET 8. Not compiled or benchmarked; the arithmetic was
// cross-checked against an independent mirror of the same algorithm.
using System;

namespace Sca.Library;

// ------------------------------------------ Listing 1: interval arithmetic
/// <summary>Closed interval with outward rounding. Each operation widens its
/// round-to-nearest result by one ulp in each direction, which encloses the
/// exact result.</summary>
public readonly record struct Interval(double Lo, double Hi)
{
    public static Interval Point(double x) => new(x, x);
    public static Interval Symmetric(double radius) => new(-radius, radius);

    static double Dn(double x) => Math.BitDecrement(x);
    static double Up(double x) => Math.BitIncrement(x);

    public static Interval operator +(Interval a, Interval b) =>
        new(Dn(a.Lo + b.Lo), Up(a.Hi + b.Hi));

    public static Interval operator -(Interval a, Interval b) =>
        new(Dn(a.Lo - b.Hi), Up(a.Hi - b.Lo));

    public static Interval operator *(Interval a, Interval b)
    {
        double p = a.Lo * b.Lo, q = a.Lo * b.Hi, r = a.Hi * b.Lo, s = a.Hi * b.Hi;
        return new(Dn(Math.Min(Math.Min(p, q), Math.Min(r, s))),
                   Up(Math.Max(Math.Max(p, q), Math.Max(r, s))));
    }

    public static Interval operator /(Interval a, Interval b)
    {
        if (b.Lo <= 0 && b.Hi >= 0)
            throw new DivideByZeroException("Divisor interval contains zero.");
        double p = a.Lo / b.Lo, q = a.Lo / b.Hi, r = a.Hi / b.Lo, s = a.Hi / b.Hi;
        return new(Dn(Math.Min(Math.Min(p, q), Math.Min(r, s))),
                   Up(Math.Max(Math.Max(p, q), Math.Max(r, s))));
    }

    public Interval Square()
    {
        double a = Math.Abs(Lo), b = Math.Abs(Hi);
        double lo = (Lo <= 0 && Hi >= 0) ? 0 : Math.Min(a, b);
        double hi = Math.Max(a, b);
        return new(Math.Max(0, Dn(lo * lo)), Up(hi * hi));
    }

    public Interval Sqrt() =>
        new(Lo <= 0 ? 0 : Dn(Math.Sqrt(Lo)), Up(Math.Sqrt(Hi)));

    public Interval? Intersect(Interval other)
    {
        double lo = Math.Max(Lo, other.Lo), hi = Math.Min(Hi, other.Hi);
        return lo <= hi ? new Interval(lo, hi) : null;
    }
}

// ------------------------------------------ Listing 2: contract types
public enum Verdict { Pass, Exceedance, Unresolved }

/// <summary>Requirement "J at most Limit". Supplied and versioned by the
/// executive, never by the adaptive session.</summary>
public sealed record UpperLimit(double Limit, string Unit, string PolicyVersion)
{
    public Verdict Judge(Interval j) =>
        j.Hi <= Limit ? Verdict.Pass
        : j.Lo > Limit ? Verdict.Exceedance
        : Verdict.Unresolved;
}

public sealed record ResponseEvidence(
    string SystemId, string FunctionalId, string Unit,
    double ResidualUpper, double DualResidualUpper, double EigenvalueLower,
    Interval Response, string ArithmeticMethod, string DerivationId)
{
    /// <summary>Checked factory: rejects nonfinite values, reversed endpoints,
    /// negative norm bounds and a nonpositive eigenvalue bound.</summary>
    public static ResponseEvidence Checked(
        string systemId, string functionalId, string unit,
        double residualUpper, double dualResidualUpper, double eigenvalueLower,
        Interval response, string arithmeticMethod, string derivationId)
    {
        double[] values = { residualUpper, dualResidualUpper, eigenvalueLower,
                            response.Lo, response.Hi };
        foreach (double x in values)
            if (!double.IsFinite(x))
                throw new ArgumentException("Evidence must be finite.");
        if (response.Lo > response.Hi)
            throw new ArgumentException("Reversed enclosure endpoints.");
        if (residualUpper < 0 || dualResidualUpper < 0)
            throw new ArgumentException("Negative norm bound.");
        if (eigenvalueLower <= 0)
            throw new ArgumentException("Eigenvalue bound must be positive.");
        return new(systemId, functionalId, unit, residualUpper, dualResidualUpper,
                   eigenvalueLower, response, arithmeticMethod, derivationId);
    }
}

public abstract record LibraryOutcome;
public sealed record Enclosed(ResponseEvidence Evidence, Verdict Verdict, string Level)
    : LibraryOutcome;
public sealed record Unsupported(string Reason) : LibraryOutcome;
public sealed record InconsistentEvidence(Interval Global, Interval Adjoint)
    : LibraryOutcome;

// ------------------------------------------ Listing 3: the enclosure operation
public static class ResponseEnclosure
{
    const string Arithmetic = "binary64; one-ulp outward rounding per operation";

    public static LibraryOutcome Evaluate(
        string systemId, string functionalId, string unit,
        double[,] k, double[] f, double[] c, double[] v, double[]? w,
        double alpha, UpperLimit requirement)
    {
        if (!IsSymmetric(k))
            return new Unsupported("Matrix is not symmetric; eigenvalue bound N/A.");
        if (!(alpha > 0) || !VerifiesEigenvalueLowerBound(k, alpha))
            return new Unsupported("No verified positive lower eigenvalue bound.");

        Interval[] r = Residual(k, f, v, transpose: false);    // r = f - K v
        double rUp = NormUpper(r);
        double cUp = NormUpper(Array.ConvertAll(c, Interval.Point));
        Interval jv = Dot(c, Array.ConvertAll(v, Interval.Point)); // J(v) = c^T v
        Interval a = Interval.Point(alpha);

        // Proposition 1: |J(u) - J(v)| <= ||c|| ||r|| / alpha
        double g = (Interval.Point(cUp) * Interval.Point(rUp) / a).Hi;
        Interval enclosure = jv + Interval.Symmetric(g);
        double dualUp = cUp;                                    // w = 0 gives s = c
        string level = "global";

        if (w is not null)
        {
            Interval[] s = Residual(k, c, w, transpose: true);  // s = c - K^T w
            double sUp = NormUpper(s);
            Interval m = jv + Dot(w, r);                        // m = c^T v + w^T r
            double b = (Interval.Point(sUp) * Interval.Point(rUp) / a).Hi;
            Interval adjoint = m + Interval.Symmetric(b);       // Theorem 2

            Interval? both = enclosure.Intersect(adjoint);
            if (both is null) return new InconsistentEvidence(enclosure, adjoint);
            enclosure = both.Value;
            dualUp = sUp;
            level = "global ∩ adjoint";
        }

        var evidence = ResponseEvidence.Checked(
            systemId, functionalId, unit, rUp, dualUp, alpha, enclosure,
            Arithmetic, $"{systemId}/{functionalId}/{level}");
        return new Enclosed(evidence, requirement.Judge(enclosure), level);
    }

    /// <summary>Sufficient test: an interval Cholesky factorisation of
    /// K - alpha*I with strictly positive pivots proves that the smallest
    /// eigenvalue of K is at least alpha.</summary>
    public static bool VerifiesEigenvalueLowerBound(double[,] k, double alpha)
    {
        int n = k.GetLength(0);
        var l = new Interval[n, n];
        for (int j = 0; j < n; j++)
        {
            Interval d = Interval.Point(k[j, j]) - Interval.Point(alpha);
            for (int p = 0; p < j; p++) d -= l[j, p].Square();
            if (d.Lo <= 0) return false;
            l[j, j] = d.Sqrt();
            for (int i = j + 1; i < n; i++)
            {
                Interval t = Interval.Point(k[i, j]);
                for (int p = 0; p < j; p++) t -= l[i, p] * l[j, p];
                l[i, j] = t / l[j, j];
            }
        }
        return true;
    }

    static bool IsSymmetric(double[,] k)
    {
        int n = k.GetLength(0);
        if (k.GetLength(1) != n) return false;
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++)
                if (k[i, j] != k[j, i]) return false;
        return true;
    }

    static Interval[] Residual(double[,] k, double[] rhs, double[] x, bool transpose)
    {
        int n = rhs.Length;
        var r = new Interval[n];
        for (int i = 0; i < n; i++)
        {
            Interval acc = Interval.Point(rhs[i]);
            for (int j = 0; j < n; j++)
            {
                double kij = transpose ? k[j, i] : k[i, j];
                acc -= Interval.Point(kij) * Interval.Point(x[j]);
            }
            r[i] = acc;
        }
        return r;
    }

    static double NormUpper(Interval[] v)
    {
        Interval sum = Interval.Point(0);
        foreach (Interval e in v) sum += e.Square();
        return sum.Sqrt().Hi;
    }

    static Interval Dot(double[] a, Interval[] b)
    {
        Interval sum = Interval.Point(0);
        for (int i = 0; i < a.Length; i++) sum += Interval.Point(a[i]) * b[i];
        return sum;
    }
}

// ------------------------------------------ Listing 4: keys for memory
/// <summary>The numerical enclosure does not depend on the limit,
/// so its key omits T.</summary>
public sealed record EnclosureKey(
    string SystemId, string FunctionalId, string ProcedureId, string Arithmetic);

/// <summary>A cached verdict must carry the comparator, the limit
/// and the policy version.</summary>
public sealed record VerdictKey(
    EnclosureKey Enclosure, string Comparator, double Limit, string PolicyVersion);

// ------------------------------------------ Listing 5: worked example
public static class WorkedExample
{
    public static void Main()
    {
        var k = new double[,] { { 2, -1 }, { -1, 1 } };
        double[] f = { 0, 1 }, c = { 0, 1 };
        double[] v = { 0.98, 1.97 }, w = { 1, 1.99 };
        var limit = new UpperLimit(1.99, "dimensionless", "illustrative-limit-v1");
        double alpha = 1.0 / 3.0;

        Report(ResponseEnclosure.Evaluate("two-axial", "u2", "-",
            k, f, c, v, null, alpha, limit));
        Report(ResponseEnclosure.Evaluate("two-axial", "u2", "-",
            k, f, c, v, w, alpha, limit));
        // Expected:
        //   global: [1.927574, 2.012426] -> Unresolved
        //   global ∩ adjoint: [1.999300, 2.000500] -> Exceedance
    }

    static void Report(LibraryOutcome outcome)
    {
        string text = outcome switch
        {
            Enclosed e =>
                $"{e.Level}: J in [{e.Evidence.Response.Lo:F6}, " +
                $"{e.Evidence.Response.Hi:F6}] -> {e.Verdict}",
            Unsupported u => $"unsupported: {u.Reason}",
            InconsistentEvidence x => $"inconsistent: {x.Global} vs {x.Adjoint}",
            _ => "unknown outcome"
        };
        Console.WriteLine(text);
    }
}
