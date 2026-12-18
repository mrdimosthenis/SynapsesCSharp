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
    /// order passed to <see cref="init"/>.
    /// </remarks>
    public sealed class DataPreprocessor
    {
        internal readonly LazyList<Preprocessor.Attribute> Contents;

        internal DataPreprocessor(LazyList<Preprocessor.Attribute> contents)
        {
            Contents = contents;
        }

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
        /// <returns>A fitted data preprocessor.</returns>
        public static DataPreprocessor init(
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
            LazyList<Preprocessor.Attribute> contents =
                DataPreprocessorModule.init(ksFls, data);
            return new DataPreprocessor(contents);
        }

        /// <summary>
        /// Encodes a datapoint into values between 0.0 and 1.0.
        /// </summary>
        /// <param name="dataPreprocessor">The fitted data preprocessor.</param>
        /// <param name="datapoint">A string-valued datapoint dictionary.</param>
        /// <returns>The encoded values in attribute order.</returns>
        public static double[] encodedDatapoint(
            DataPreprocessor dataPreprocessor,
            Dictionary<string, string> datapoint)
        {
            FSharpMap<string, string> point = datapoint.Aggregate(
                new FSharpMap<string, string>(Enumerable.Empty<Tuple<string, string>>()),
                (acc, kv) => acc.Add(kv.Key, kv.Value)
            );
            return DataPreprocessorModule
                .encodedDatapoint(dataPreprocessor.Contents, point)
                .ToArray();
        }

        /// <summary>
        /// Decodes encoded values back into a string-valued datapoint dictionary.
        /// </summary>
        /// <param name="dataPreprocessor">The fitted data preprocessor.</param>
        /// <param name="encodedValues">The encoded values of a datapoint.</param>
        /// <returns>A dictionary mapping attribute names to decoded values.</returns>
        public static Dictionary<string, string> decodedDatapoint(
            DataPreprocessor dataPreprocessor,
            double[] encodedValues)
        {
            FSharpList<double> evs = ListModule.OfSeq(encodedValues);
            return DataPreprocessorModule
                .decodedDatapoint(dataPreprocessor.Contents, evs)
                .ToDictionary(x => x.Key, x => x.Value);
        }

        /// <summary>
        /// Returns the JSON representation of the preprocessor.
        /// </summary>
        /// <param name="dataPreprocessor">The data preprocessor.</param>
        /// <returns>The JSON representation of the preprocessor.</returns>
        public static string toJson(DataPreprocessor dataPreprocessor)
        {
            return DataPreprocessorModule.toJson(dataPreprocessor.Contents);
        }

        /// <summary>
        /// Parses a preprocessor from its JSON representation.
        /// </summary>
        /// <param name="json">The JSON representation of the preprocessor.</param>
        /// <returns>The parsed data preprocessor.</returns>
        public static DataPreprocessor ofJson(string json)
        {
            LazyList<Preprocessor.Attribute> contents = DataPreprocessorModule.ofJson(json);
            return new DataPreprocessor(contents);
        }
    }
}
