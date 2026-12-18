using SynapsesCSharp;
using Xunit;

namespace CSharpTest.test
{
    public class ValidationTest
    {
        static NeuralNetwork network = NeuralNetwork.initWithSeed(1000, new[] { 2, 3, 1 });

        [Fact]
        public void predictionRejectsMismatchedInputSize()
        {
            Assert.Throws<Synapses.SizeNotMatch>(() =>
            {
                NeuralNetwork.prediction(network, new[] { 0.2 });
            });
        }

        [Fact]
        public void errorsRejectsMismatchedInputSize()
        {
            Assert.Throws<Synapses.SizeNotMatch>(() =>
            {
                NeuralNetwork.errors(network, 0.1, new[] { 0.2 }, new[] { 0.9 });
            });
        }

        [Fact]
        public void errorsRejectsMismatchedExpectedOutputSize()
        {
            Assert.Throws<Synapses.SizeNotMatch>(() =>
            {
                NeuralNetwork.errors(network, 0.1, new[] { 0.2, 0.6 }, new[] { 0.9, 0.1 });
            });
        }

        [Fact]
        public void fitRejectsMismatchedInputSize()
        {
            Assert.Throws<Synapses.SizeNotMatch>(() =>
            {
                NeuralNetwork.fit(network, 0.1, new[] { 0.2 }, new[] { 0.9 });
            });
        }

        [Fact]
        public void fitRejectsMismatchedExpectedOutputSize()
        {
            Assert.Throws<Synapses.SizeNotMatch>(() =>
            {
                NeuralNetwork.fit(network, 0.1, new[] { 0.2, 0.6 }, new[] { 0.9, 0.1 });
            });
        }
    }
}
