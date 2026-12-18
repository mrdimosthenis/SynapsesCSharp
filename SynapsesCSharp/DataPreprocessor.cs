using System;
using System.Collections.Generic;
using System.Linq;
using FSharpx.Collections;
using Microsoft.FSharp.Collections;
using Synapses;
using Synapses.Model.Encoding;

namespace SynapsesCSharp
{
    /// <summary>
    /// A fitted data preprocessor that encodes and decodes datapoints.
    /// </summary>
    /// <remarks>
    /// A preprocessor one-hot encodes discrete attributes and min-max normalizes
    /// continuous attributes. Attribute order in encoded datapoints follows the
    /// order passed to the constructor.
    /// </remarks>
    public sealed class DataPreprocessor
    {
        readonly LazyList<Preprocessor.Attribute> contents;

        /// <summary>
        /// Creates a preprocessor by scanning a dataset.
        /// </summary>
        /// <param name="keysWithDiscreteFlags">
        /// Attribute names paired with true for discrete attributes and false for
        /// continuous attributes.
        /// </param>
        /// <param name="datapoints">
        /// String-valued datapoint dictionaries containing every attribute.
        /// </param>
        public DataPreprocessor(
            (string, bool)[] keysWithDiscreteFlags,
            IEnumerable<Dictionary<string, string>> datapoints)
        {
            FSharpList<Tuple<string, bool>> ksFls = ListModule
                .OfSeq(keysWithDiscreteFlags.Select(x =>
                    new Tuple<string, bool>(x.Item1, x.Item2))
                );
            LazyList<FSharpMap<string, string>> data = LazyList
                .ofSeq(datapoints
                    .Select(x =>
                        x.Aggregate(
                            new FSharpMap<string, string>(Enumerable.Empty<Tuple<string, string>>()),
                            (acc, kv) => acc.Add(kv.Key, kv.Value)
                        )
                    )
                );
            contents = DataPreprocessorModule.init(ksFls, data);
        }

        /// <summary>
        /// Creates a preprocessor by parsing its JSON representation.
        /// </summary>
        /// <param name="json">The JSON representation of the preprocessor.</param>
        public DataPreprocessor(string json)
        {
            contents = DataPreprocessorModule.ofJson(json);
        }

        /// <summary>
        /// Encodes a datapoint into values between 0.0 and 1.0.
        /// </summary>
        /// <param name="datapoint">A string-valued datapoint dictionary.</param>
        /// <returns>The encoded values in attribute order.</returns>
        public double[] encodedDatapoint(Dictionary<string, string> datapoint)
        {
            FSharpMap<string, string> point = datapoint.Aggregate(
                new FSharpMap<string, string>(Enumerable.Empty<Tuple<string, string>>()),
                (acc, kv) => acc.Add(kv.Key, kv.Value)
            );
            return DataPreprocessorModule
                .encodedDatapoint(contents, point)
                .ToArray();
        }

        /// <summary>
        /// Decodes encoded values back into a string-valued datapoint dictionary.
        /// </summary>
        /// <param name="encodedValues">The encoded values of a datapoint.</param>
        /// <returns>A dictionary mapping attribute names to decoded values.</returns>
        public Dictionary<string, string> decodedDatapoint(double[] encodedValues)
        {
            FSharpList<double> evs = ListModule.OfSeq(encodedValues);
            return DataPreprocessorModule
                .decodedDatapoint(contents, evs)
                .ToDictionary(x => x.Key, x => x.Value);
        }

        /// <summary>
        /// Returns the JSON representation of the preprocessor.
        /// </summary>
        /// <returns>The JSON representation of the preprocessor.</returns>
        public string toJson()
        {
            return DataPreprocessorModule.toJson(contents);
        }
    }
}
