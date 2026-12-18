using System;
using System.Linq;
using FSharpx.Collections;
using Microsoft.FSharp.Collections;
using Microsoft.FSharp.Core;
using Synapses;
using Synapses.Model;
using Synapses.Model.NetElems;

namespace SynapsesCSharp
{
    /// <summary>
    /// A fully connected feed-forward neural network.
    /// </summary>
    /// <remarks>
    /// Calling <see cref="fit"/> or <see cref="parFit"/> adjusts the weights of
    /// the network in place.
    /// </remarks>
    public sealed class NeuralNetwork
    {
        LazyList<LazyList<Neuron.Neuron>> contents;

        /// <summary>
        /// Creates a randomly initialized neural network.
        /// </summary>
        /// <param name="layers">The size of each layer, from input to output.</param>
        public NeuralNetwork(int[] layers)
        {
            FSharpList<int> ls = ListModule.OfSeq(layers);
            contents = NeuralNetworkModule.init(ls);
        }

        /// <summary>
        /// Creates a deterministic neural network using a seed.
        /// </summary>
        /// <param name="layers">The size of each layer, from input to output.</param>
        /// <param name="seed">The pseudorandom number generator seed.</param>
        public NeuralNetwork(int[] layers, int seed)
        {
            FSharpList<int> ls = ListModule.OfSeq(layers);
            contents = NeuralNetworkModule.initWithSeed(seed, ls);
        }

        /// <summary>
        /// Creates a neural network with custom activation functions and weights.
        /// </summary>
        /// <param name="layers">The size of each layer, from input to output.</param>
        /// <param name="activationF">
        /// A function receiving the zero-based layer index and returning the
        /// activation function for that layer.
        /// </param>
        /// <param name="weightInitF">
        /// A function receiving the zero-based layer index and returning a
        /// weight for each synapse.
        /// </param>
        public NeuralNetwork(
            int[] layers,
            Func<int, ActivationFunction> activationF,
            Func<int, double> weightInitF)
        {
            FSharpList<int> ls = ListModule.OfSeq(layers);
            FSharpFunc<int, Activation.Function> actF =
                (Converter<int, Activation.Function>)(x => activationF(x).Contents);
            FSharpFunc<int, double> weightF =
                (Converter<int, double>)(x => weightInitF(x));
            contents = NeuralNetworkModule.customizedInit(ls, actF, weightF);
        }

        /// <summary>
        /// Creates a neural network by parsing its JSON representation.
        /// </summary>
        /// <param name="json">The JSON representation of the network.</param>
        public NeuralNetwork(string json)
        {
            contents = NeuralNetworkModule.ofJson(json);
        }

        /// <summary>
        /// Makes a prediction for the given input values.
        /// </summary>
        /// <param name="inputValues">
        /// One value per input node, matching the size of the input layer.
        /// </param>
        /// <returns>
        /// One value per output node, matching the size of the output layer.
        /// </returns>
        public double[] prediction(double[] inputValues)
        {
            FSharpList<double> ivs = ListModule.OfSeq(inputValues);
            return NeuralNetworkModule
                .prediction(contents, ivs)
                .ToArray();
        }

        /// <summary>
        /// Makes a prediction for the given input values in parallel.
        /// </summary>
        /// <param name="inputValues">
        /// One value per input node, matching the size of the input layer.
        /// </param>
        /// <returns>
        /// One value per output node, matching the size of the output layer.
        /// </returns>
        /// <remarks>
        /// Useful for networks with large layers. For small networks
        /// <see cref="prediction"/> is usually faster.
        /// </remarks>
        public double[] parPrediction(double[] inputValues)
        {
            FSharpList<double> ivs = ListModule.OfSeq(inputValues);
            return NeuralNetworkModule
                .parPrediction(contents, ivs)
                .ToArray();
        }

        /// <summary>
        /// Calculates the backpropagated errors for a single observation without
        /// modifying the network weights.
        /// </summary>
        /// <param name="learningRate">
        /// Learning rate parameter kept for API compatibility with
        /// <see cref="fit"/>; the returned error values do not depend on it.
        /// </param>
        /// <param name="inputValues">
        /// One value per input node, matching the size of the input layer.
        /// </param>
        /// <param name="expectedOutput">
        /// One expected value per output node, matching the size of the output
        /// layer.
        /// </param>
        /// <returns>One error value per input node.</returns>
        public double[] errors(
            double learningRate,
            double[] inputValues,
            double[] expectedOutput)
        {
            FSharpList<double> ivs = ListModule.OfSeq(inputValues);
            FSharpList<double> eos = ListModule.OfSeq(expectedOutput);
            return NeuralNetworkModule
                .errors(contents, learningRate, ivs, eos)
                .ToArray();
        }

        /// <summary>
        /// Calculates the backpropagated errors for a single observation in
        /// parallel without modifying the network weights.
        /// </summary>
        /// <param name="learningRate">
        /// Learning rate parameter kept for API compatibility with
        /// <see cref="parFit"/>; the returned error values do not depend on it.
        /// </param>
        /// <param name="inputValues">
        /// One value per input node, matching the size of the input layer.
        /// </param>
        /// <param name="expectedOutput">
        /// One expected value per output node, matching the size of the output
        /// layer.
        /// </param>
        /// <returns>One error value per input node.</returns>
        /// <remarks>
        /// Useful for networks with large layers. For small networks
        /// <see cref="errors"/> is usually faster.
        /// </remarks>
        public double[] parErrors(
            double learningRate,
            double[] inputValues,
            double[] expectedOutput)
        {
            FSharpList<double> ivs = ListModule.OfSeq(inputValues);
            FSharpList<double> eos = ListModule.OfSeq(expectedOutput);
            return NeuralNetworkModule
                .parErrors(contents, learningRate, ivs, eos)
                .ToArray();
        }

        /// <summary>
        /// Adjusts the weights of the network to a single observation.
        /// </summary>
        /// <param name="learningRate">
        /// Controls how strongly the weights are adjusted.
        /// </param>
        /// <param name="inputValues">
        /// One value per input node, matching the size of the input layer.
        /// </param>
        /// <param name="expectedOutput">
        /// One expected value per output node, matching the size of the output
        /// layer.
        /// </param>
        /// <remarks>
        /// The network is modified in place. To train with multiple observations,
        /// call this method for each observation in sequence.
        /// </remarks>
        public void fit(
            double learningRate,
            double[] inputValues,
            double[] expectedOutput)
        {
            FSharpList<double> ivs = ListModule.OfSeq(inputValues);
            FSharpList<double> eos = ListModule.OfSeq(expectedOutput);
            contents =
                NeuralNetworkModule.fit(contents, learningRate, ivs, eos);
        }

        /// <summary>
        /// Adjusts the weights of the network to a single observation in parallel.
        /// </summary>
        /// <param name="learningRate">
        /// Controls how strongly the weights are adjusted.
        /// </param>
        /// <param name="inputValues">
        /// One value per input node, matching the size of the input layer.
        /// </param>
        /// <param name="expectedOutput">
        /// One expected value per output node, matching the size of the output
        /// layer.
        /// </param>
        /// <remarks>
        /// The network is modified in place. Useful for networks with large
        /// layers. For small networks <see cref="fit"/> is usually faster.
        /// </remarks>
        public void parFit(
            double learningRate,
            double[] inputValues,
            double[] expectedOutput)
        {
            FSharpList<double> ivs = ListModule.OfSeq(inputValues);
            FSharpList<double> eos = ListModule.OfSeq(expectedOutput);
            contents =
                NeuralNetworkModule.parFit(contents, learningRate, ivs, eos);
        }

        /// <summary>
        /// Returns the JSON representation of the network.
        /// </summary>
        /// <returns>The JSON representation of the network.</returns>
        public string toJson()
        {
            return NeuralNetworkModule.toJson(contents);
        }

        /// <summary>
        /// Returns an SVG drawing of the neural network.
        /// </summary>
        /// <returns>The SVG drawing as a string.</returns>
        public string toSvg()
        {
            return NeuralNetworkModule.toSvg(contents);
        }
    }
}
