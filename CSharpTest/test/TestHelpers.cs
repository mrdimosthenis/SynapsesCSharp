using System;
using Xunit;

namespace CSharpTest.test
{
    internal static class TestHelpers
    {
        private static double Tolerance(double expected)
        {
            return Math.Max(1.0e-9, Math.Abs(expected) * 1.0e-9);
        }

        public static void AssertClose(double expected, double actual)
        {
            double delta = Tolerance(expected);
            Assert.InRange(actual, expected - delta, expected + delta);
        }

        public static void AssertClose(double[] expected, double[] actual)
        {
            Assert.Equal(expected.Length, actual.Length);

            for (int i = 0; i < expected.Length; i++)
            {
                double delta = Tolerance(expected[i]);
                Assert.InRange(actual[i], expected[i] - delta, expected[i] + delta);
            }
        }
    }
}
