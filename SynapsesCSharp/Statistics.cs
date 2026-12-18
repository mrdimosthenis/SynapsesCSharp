using System;
using System.Collections.Generic;
using System.Linq;
using Microsoft.FSharp.Collections;

namespace SynapsesCSharp
{
    /// <summary>
    /// Evaluation metrics for neural networks.
    /// </summary>
    public static class Statistics
    {
        /// <summary>
        /// Returns the root-mean-square error (RMSE) for expected and predicted
        /// values.
        /// </summary>
        /// <param name="expectedValuesWithOutputValues">
        /// Pairs containing expected and predicted output arrays.
        /// </param>
        /// <returns>The root-mean-square error.</returns>
        public static double rootMeanSquareError(
            IEnumerable<(double[], double[])> expectedValuesWithOutputValues)
        {
            IEnumerable<Tuple<FSharpList<double>, FSharpList<double>>> expWithOuts =
                expectedValuesWithOutputValues.Select(exOut =>
                    new Tuple<FSharpList<double>, FSharpList<double>>(
                        ListModule.OfSeq(exOut.Item1),
                        ListModule.OfSeq(exOut.Item2)
                    )
                );
            return Synapses.Statistics.rootMeanSquareError(expWithOuts);
        }
    }
}
