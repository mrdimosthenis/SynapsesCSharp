using System;
using System.IO;
using SynapsesCSharp;
using Xunit;

namespace CSharpTest.test
{
    public class CustomizedNetworkTest
    {
        static int[] layers = { 4, 6, 8, 5, 3 };

        static ActivationFunction activationF(int layerIndex)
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

        static Random rnd = new Random(1000);

        static double weightInitF(int _layerIndex)
        {
            return 1.0 - 2.0 * rnd.NextDouble();
        }

        static NeuralNetwork justCreatedNeuralNetwork = NeuralNetwork.customizedInit(
            layers,
            activationF,
            weightInitF
        );

        static string justCreatedNeuralNetworkJson = NeuralNetwork.toJson(justCreatedNeuralNetwork);

        [Fact]
        public void neuralNetworkOfToJson()
        {
            NeuralNetwork netJson = NeuralNetwork.ofJson(justCreatedNeuralNetworkJson);
            Assert.Equal(
                justCreatedNeuralNetworkJson,
                NeuralNetwork.toJson(netJson)
            );
        }

        static string neuralNetworkJson = File.ReadAllText(
            Path.Combine(AppContext.BaseDirectory, "resources", "network.json"));

        static string neuralNetworkSvg = File.ReadAllText(
            Path.Combine(AppContext.BaseDirectory, "resources", "drawing.svg"));

        static NeuralNetwork neuralNetwork = NeuralNetwork.ofJson(neuralNetworkJson);

        static double[] inputValues = { 1.0, 0.5625, 0.511111, 0.47619 };

        static double[] expectedOutput = { 0.4, 0.05, 0.2 };

        static double[] prediction = NeuralNetwork.prediction(neuralNetwork, inputValues);

        [Fact]
        public void neuralNetworkPrediction()
        {
            double[] expected = { -0.013959435951885571, -0.16770539176070537, 0.6127887629040738 };
            TestHelpers.AssertClose(expected, prediction);
        }

        static double learningRate = 0.01;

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
                NeuralNetwork.errors(neuralNetwork, learningRate, inputValues, expectedOutput)
            );
        }

        [Fact]
        public void neuralNetworkZeroErrors()
        {
            double[] expected = { 0.0, 0.0, 0.0, 0.0 };
            TestHelpers.AssertClose(
                expected,
                NeuralNetwork.errors(neuralNetwork, learningRate, inputValues, prediction)
            );
        }

        static NeuralNetwork fitNeuralNetwork = NeuralNetwork.fit(
            neuralNetwork,
            learningRate,
            inputValues,
            expectedOutput
        );

        [Fact]
        public void fitNeuralNetworkPrediction()
        {
            double[] expected =
            {
                0.042739578764603055,
                -0.15125974009365789,
                0.56323632123593514
            };
            TestHelpers.AssertClose(
                expected,
                NeuralNetwork.prediction(fitNeuralNetwork, inputValues)
            );
        }

        [Fact]
        public void neuralNetworkOfToSvg()
        {
            Assert.Equal(
                neuralNetworkSvg,
                NeuralNetwork.toSvg(neuralNetwork)
            );
        }
    }
}
