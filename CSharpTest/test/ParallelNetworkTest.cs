using SynapsesCSharp;
using Xunit;

namespace CSharpTest.test
{
    public class ParallelNetworkTest
    {
        static int[] layers = { 4, 6, 5, 3 };
        static NeuralNetwork network = NeuralNetwork.initWithSeed(1000, layers);
        static double[] inputValues = { 1.0, 0.5625, 0.511111, 0.47619 };
        static double[] expectedOutput = { 0.2, 0.8, 0.01 };
        static double learningRate = 0.1;

        [Fact]
        public void parallelPredictionMatchesSerialPrediction()
        {
            double[] serial = NeuralNetwork.prediction(network, inputValues);
            double[] parallel = NeuralNetwork.parPrediction(network, inputValues);
            TestHelpers.AssertClose(serial, parallel);
        }

        [Fact]
        public void parallelErrorsMatchSerialErrors()
        {
            double[] serial =
                NeuralNetwork.errors(network, learningRate, inputValues, expectedOutput);
            double[] parallel =
                NeuralNetwork.parErrors(network, learningRate, inputValues, expectedOutput);
            TestHelpers.AssertClose(serial, parallel);
        }

        [Fact]
        public void parallelFitMatchesSerialFit()
        {
            NeuralNetwork serialFitted =
                NeuralNetwork.fit(network, learningRate, inputValues, expectedOutput);
            NeuralNetwork parallelFitted =
                NeuralNetwork.parFit(network, learningRate, inputValues, expectedOutput);
            double[] serial = NeuralNetwork.prediction(serialFitted, inputValues);
            double[] parallel = NeuralNetwork.prediction(parallelFitted, inputValues);
            TestHelpers.AssertClose(serial, parallel);
        }
    }
}
