using SynapsesCSharp;
using Xunit;

namespace CSharpTest.test
{
    public class ParallelNetworkTest
    {
        static int[] layers = { 4, 6, 5, 3 };
        static double[] inputValues = { 1.0, 0.5625, 0.511111, 0.47619 };
        static double[] expectedOutput = { 0.2, 0.8, 0.01 };
        static double learningRate = 0.1;

        [Fact]
        public void parallelPredictionMatchesSerialPrediction()
        {
            NeuralNetwork network = new NeuralNetwork(layers, 1000);
            double[] serial = network.prediction(inputValues);
            double[] parallel = network.parPrediction(inputValues);
            TestHelpers.AssertClose(serial, parallel);
        }

        [Fact]
        public void parallelErrorsMatchSerialErrors()
        {
            NeuralNetwork network = new NeuralNetwork(layers, 1000);
            double[] serial =
                network.errors(learningRate, inputValues, expectedOutput);
            double[] parallel =
                network.parErrors(learningRate, inputValues, expectedOutput);
            TestHelpers.AssertClose(serial, parallel);
        }

        [Fact]
        public void parallelFitMatchesSerialFit()
        {
            NeuralNetwork serialNetwork = new NeuralNetwork(layers, 1000);
            NeuralNetwork parallelNetwork = new NeuralNetwork(layers, 1000);

            serialNetwork.fit(learningRate, inputValues, expectedOutput);
            parallelNetwork.parFit(learningRate, inputValues, expectedOutput);

            TestHelpers.AssertClose(
                serialNetwork.prediction(inputValues),
                parallelNetwork.prediction(inputValues)
            );
            Assert.Equal(serialNetwork.toJson(), parallelNetwork.toJson());
        }
    }
}
