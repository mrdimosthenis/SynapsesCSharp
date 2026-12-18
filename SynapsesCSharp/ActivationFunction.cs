using Synapses.Model.NetElems;

namespace SynapsesCSharp
{
    /// <summary>
    /// An activation function that can be assigned to neurons.
    /// </summary>
    public sealed class ActivationFunction
    {
        internal readonly Activation.Function Contents;

        internal ActivationFunction(Activation.Function contents)
        {
            Contents = contents;
        }

        /// <summary>
        /// Sigmoid activation function, mapping any real input to a value
        /// between 0.0 and 1.0.
        /// </summary>
        public static readonly ActivationFunction sigmoid =
            new ActivationFunction(Synapses.ActivationFunctionModule.sigmoid);

        /// <summary>
        /// Identity (linear) activation function, returning the input unchanged.
        /// </summary>
        public static readonly ActivationFunction identity =
            new ActivationFunction(Synapses.ActivationFunctionModule.identity);

        /// <summary>
        /// Hyperbolic tangent activation function, mapping any real input to a
        /// value between -1.0 and 1.0.
        /// </summary>
        public static readonly ActivationFunction tanh =
            new ActivationFunction(Synapses.ActivationFunctionModule.tanh);

        /// <summary>
        /// Leaky ReLU activation function, returning x for non-negative inputs
        /// and 0.01 * x for negative inputs.
        /// </summary>
        public static readonly ActivationFunction leakyReLU =
            new ActivationFunction(Synapses.ActivationFunctionModule.leakyReLU);
    }
}
