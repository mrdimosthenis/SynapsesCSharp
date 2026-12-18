using SynapsesCSharp;
using Xunit;

namespace CSharpTest.test
{
    public class XorTest
    {
        private static readonly (double[] Input, double[] Expected)[] Samples =
        {
            (new[] { 0.0, 0.0 }, new[] { 0.0 }),
            (new[] { 0.0, 1.0 }, new[] { 1.0 }),
            (new[] { 1.0, 0.0 }, new[] { 1.0 }),
            (new[] { 1.0, 1.0 }, new[] { 0.0 })
        };

        [Fact]
        public void neuralNetworkLearnsXor()
        {
            NeuralNetwork network = new NeuralNetwork(new[] { 2, 3, 1 }, 42);

            for (int epoch = 0; epoch < 2000; epoch++)
            {
                foreach (var sample in Samples)
                {
                    network.fit(0.5, sample.Input, sample.Expected);
                }
            }

            Assert.True(network.prediction(new[] { 0.0, 0.0 })[0] < 0.5);
            Assert.True(network.prediction(new[] { 0.0, 1.0 })[0] > 0.5);
            Assert.True(network.prediction(new[] { 1.0, 0.0 })[0] > 0.5);
            Assert.True(network.prediction(new[] { 1.0, 1.0 })[0] < 0.5);
        }
    }
}
