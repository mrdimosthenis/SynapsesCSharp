using System;
using System.IO;
using SynapsesCSharp;
using Xunit;

namespace CSharpTest.test
{
    public class CustomizedNetworkTest
    {
        int[] layers = { 4, 6, 8, 5, 3 };

        ActivationFunction activationF(int layerIndex)
        {
            switch (layerIndex)
            {
                case 0:
                    return ActivationFunction.sigmoid;
                case 1:
                    return ActivationFunction.identity;
                case 2:
                    return ActivationFunction.leakyReLU;
                default:
                    return ActivationFunction.tanh;
            }
        }

        Random rnd = new Random(1000);

        double weightInitF(int _layerIndex)
        {
            return 1.0 - 2.0 * rnd.NextDouble();
        }

        NeuralNetwork justCreatedNeuralNetwork;

        string neuralNetworkJson = File.ReadAllText(
            Path.Combine(AppContext.BaseDirectory, "resources", "network.json"));

        string neuralNetworkSvg = File.ReadAllText(
            Path.Combine(AppContext.BaseDirectory, "resources", "drawing.svg"));

        NeuralNetwork neuralNetwork;

        double[] inputValues = { 1.0, 0.5625, 0.511111, 0.47619 };

        double[] expectedOutput = { 0.4, 0.05, 0.2 };

        double learningRate = 0.01;

        public CustomizedNetworkTest()
        {
            justCreatedNeuralNetwork =
                new NeuralNetwork(layers, activationF, weightInitF);
            neuralNetwork = new NeuralNetwork(neuralNetworkJson);
        }

        [Fact]
        public void neuralNetworkOfToJson()
        {
            string justCreatedNeuralNetworkJson = justCreatedNeuralNetwork.toJson();
            NeuralNetwork netJson = new NeuralNetwork(justCreatedNeuralNetworkJson);
            Assert.Equal(
                justCreatedNeuralNetworkJson,
                netJson.toJson()
            );
        }

        [Fact]
        public void neuralNetworkPrediction()
        {
            double[] expected = { -0.013959435951885571, -0.16770539176070537, 0.6127887629040738 };
            TestHelpers.AssertClose(expected, neuralNetwork.prediction(inputValues));
        }

        [Fact]
        public void neuralNetworkNormalErrors()
        {
            double[] expected =
            {
                0.14495700304044301,
                0.11960218732357267,
                -0.020697751199962006,
                0.16262549411136246
            };
            TestHelpers.AssertClose(
                expected,
                neuralNetwork.errors(learningRate, inputValues, expectedOutput)
            );
        }

        [Fact]
        public void neuralNetworkZeroErrors()
        {
            double[] expected = { 0.0, 0.0, 0.0, 0.0 };
            double[] prediction = neuralNetwork.prediction(inputValues);
            TestHelpers.AssertClose(
                expected,
                neuralNetwork.errors(learningRate, inputValues, prediction)
            );
        }

        [Fact]
        public void fitNeuralNetworkPrediction()
        {
            double[] expected =
            {
                0.042739578764603055,
                -0.15125974009365789,
                0.56323632123593514
            };

            neuralNetwork.fit(learningRate, inputValues, expectedOutput);

            TestHelpers.AssertClose(expected, neuralNetwork.prediction(inputValues));
        }

        [Fact]
        public void neuralNetworkOfToSvg()
        {
            Assert.Equal(
                neuralNetworkSvg,
                neuralNetwork.toSvg()
            );
        }
    }
}
