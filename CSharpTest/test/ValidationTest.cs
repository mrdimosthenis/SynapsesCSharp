using SynapsesCSharp;
using Xunit;

namespace CSharpTest.test
{
    public class ValidationTest
    {
        NeuralNetwork network = new NeuralNetwork(new[] { 2, 3, 1 }, 1000);

        [Fact]
        public void predictionRejectsMismatchedInputSize()
        {
            Assert.Throws<Synapses.SizeNotMatch>(() =>
            {
                network.prediction(new[] { 0.2 });
            });
        }

        [Fact]
        public void errorsRejectsMismatchedInputSize()
        {
            Assert.Throws<Synapses.SizeNotMatch>(() =>
            {
                network.errors(0.1, new[] { 0.2 }, new[] { 0.9 });
            });
        }

        [Fact]
        public void errorsRejectsMismatchedExpectedOutputSize()
        {
            Assert.Throws<Synapses.SizeNotMatch>(() =>
            {
                network.errors(0.1, new[] { 0.2, 0.6 }, new[] { 0.9, 0.1 });
            });
        }

        [Fact]
        public void fitRejectsMismatchedInputSize()
        {
            Assert.Throws<Synapses.SizeNotMatch>(() =>
            {
                network.fit(0.1, new[] { 0.2 }, new[] { 0.9 });
            });
        }

        [Fact]
        public void fitRejectsMismatchedExpectedOutputSize()
        {
            Assert.Throws<Synapses.SizeNotMatch>(() =>
            {
                network.fit(0.1, new[] { 0.2, 0.6 }, new[] { 0.9, 0.1 });
            });
        }
    }
}
