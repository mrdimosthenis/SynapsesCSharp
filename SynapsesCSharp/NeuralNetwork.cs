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
    /// Networks are immutable. Training functions return a new network and do
    /// not modify the original network.
    /// </remarks>
    public sealed class NeuralNetwork
    {
        internal readonly LazyList<LazyList<Neuron.Neuron>> Contents;

        internal NeuralNetwork(LazyList<LazyList<Neuron.Neuron>> contents)
        {
            Contents = contents;
        }

        /// <summary>
        /// Creates a randomly initialized neural network.
        /// </summary>
        /// <param name="layers">The size of each layer, from input to output.</param>
        /// <returns>A new neural network.</returns>
        public static NeuralNetwork init(int[] layers)
        {
            FSharpList<int> ls = ListModule.OfSeq(layers);
            LazyList<LazyList<Neuron.Neuron>> contents =
                NeuralNetworkModule.init(ls);
            return new NeuralNetwork(contents);
        }

        /// <summary>
        /// Creates a deterministic neural network using a seed.
        /// </summary>
        /// <param name="seed">The pseudorandom number generator seed.</param>
        /// <param name="layers">The size of each layer, from input to output.</param>
        /// <returns>A new deterministic neural network.</returns>
        public static NeuralNetwork initWithSeed(int seed, int[] layers)
        {
            FSharpList<int> ls = ListModule.OfSeq(layers);
            LazyList<LazyList<Neuron.Neuron>> contents =
                NeuralNetworkModule.initWithSeed(seed, ls);
            return new NeuralNetwork(contents);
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
        /// <returns>A new neural network.</returns>
        public static NeuralNetwork customizedInit(
            int[] layers,
            Func<int, ActivationFunction> activationF,
            Func<int, double> weightInitF)
        {
            FSharpList<int> ls = ListModule.OfSeq(layers);
            FSharpFunc<int, Activation.Function> actF =
                (Converter<int, Activation.Function>)(x => activationF(x).Contents);
            FSharpFunc<int, double> weightF =
                (Converter<int, double>)(x => weightInitF(x));
            LazyList<LazyList<Neuron.Neuron>> contents =
                NeuralNetworkModule.customizedInit(ls, actF, weightF);
            return new NeuralNetwork(contents);
        }

        /// <summary>
        /// Makes a prediction for the given input values.
        /// </summary>
        /// <param name="network">The neural network.</param>
        /// <param name="inputValues">
        /// One value per input node, matching the size of the input layer.
        /// </param>
        /// <returns>
        /// One value per output node, matching the size of the output layer.
        /// </returns>
        public static double[] prediction(NeuralNetwork network, double[] inputValues)
        {
            FSharpList<double> ivs = ListModule.OfSeq(inputValues);
            return NeuralNetworkModule
                .prediction(network.Contents, ivs)
                .ToArray();
        }

        /// <summary>
        /// Makes a prediction for the given input values in parallel.
        /// </summary>
        /// <param name="network">The neural network.</param>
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
        public static double[] parPrediction(NeuralNetwork network, double[] inputValues)
        {
            FSharpList<double> ivs = ListModule.OfSeq(inputValues);
            return NeuralNetworkModule
                .parPrediction(network.Contents, ivs)
                .ToArray();
        }

        /// <summary>
        /// Calculates the backpropagated errors for a single observation without
        /// modifying the network weights.
        /// </summary>
        /// <param name="network">The neural network.</param>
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
        public static double[] errors(
            NeuralNetwork network,
            double learningRate,
            double[] inputValues,
            double[] expectedOutput)
        {
            FSharpList<double> ivs = ListModule.OfSeq(inputValues);
            FSharpList<double> eos = ListModule.OfSeq(expectedOutput);
            return NeuralNetworkModule
                .errors(network.Contents, learningRate, ivs, eos)
                .ToArray();
        }

        /// <summary>
        /// Calculates the backpropagated errors for a single observation in
        /// parallel without modifying the network weights.
        /// </summary>
        /// <param name="network">The neural network.</param>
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
        public static double[] parErrors(
            NeuralNetwork network,
            double learningRate,
            double[] inputValues,
            double[] expectedOutput)
        {
            FSharpList<double> ivs = ListModule.OfSeq(inputValues);
            FSharpList<double> eos = ListModule.OfSeq(expectedOutput);
            return NeuralNetworkModule
                .parErrors(network.Contents, learningRate, ivs, eos)
                .ToArray();
        }

        /// <summary>
        /// Returns a new network with weights adjusted to a single observation.
        /// </summary>
        /// <param name="network">The neural network.</param>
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
        /// <returns>A new, trained neural network.</returns>
        public static NeuralNetwork fit(
            NeuralNetwork network,
            double learningRate,
            double[] inputValues,
            double[] expectedOutput)
        {
            FSharpList<double> ivs = ListModule.OfSeq(inputValues);
            FSharpList<double> eos = ListModule.OfSeq(expectedOutput);
            LazyList<LazyList<Neuron.Neuron>> contents =
                NeuralNetworkModule.fit(network.Contents, learningRate, ivs, eos);
            return new NeuralNetwork(contents);
        }

        /// <summary>
        /// Returns a new network with weights adjusted to a single observation in
        /// parallel.
        /// </summary>
        /// <param name="network">The neural network.</param>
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
        /// <returns>A new, trained neural network.</returns>
        /// <remarks>
        /// Useful for networks with large layers. For small networks
        /// <see cref="fit"/> is usually faster.
        /// </remarks>
        public static NeuralNetwork parFit(
            NeuralNetwork network,
            double learningRate,
            double[] inputValues,
            double[] expectedOutput)
        {
            FSharpList<double> ivs = ListModule.OfSeq(inputValues);
            FSharpList<double> eos = ListModule.OfSeq(expectedOutput);
            LazyList<LazyList<Neuron.Neuron>> contents =
                NeuralNetworkModule.parFit(network.Contents, learningRate, ivs, eos);
            return new NeuralNetwork(contents);
        }

        /// <summary>
        /// Returns the JSON representation of the network.
        /// </summary>
        /// <param name="network">The neural network.</param>
        /// <returns>The JSON representation of the network.</returns>
        public static string toJson(NeuralNetwork network)
        {
            return NeuralNetworkModule.toJson(network.Contents);
        }

        /// <summary>
        /// Parses a neural network from its JSON representation.
        /// </summary>
        /// <param name="json">The JSON representation of the network.</param>
        /// <returns>The parsed neural network.</returns>
        public static NeuralNetwork ofJson(string json)
        {
            LazyList<LazyList<Neuron.Neuron>> contents = NeuralNetworkModule.ofJson(json);
            return new NeuralNetwork(contents);
        }

        /// <summary>
        /// Returns an SVG drawing of the neural network.
        /// </summary>
        /// <param name="network">The neural network.</param>
        /// <returns>The SVG drawing as a string.</returns>
        public static string toSvg(NeuralNetwork network)
        {
            return NeuralNetworkModule.toSvg(network.Contents);
        }
    }
}
