# Synapses

A **neural networks** library for **C#**!

API documentation: <https://mrdimosthenis.github.io/SynapsesCSharp/>

```bash
dotnet add package SynapsesCSharp --version 8.0.0
```

## Neural Network

### Create a neural network

Import `SynapsesCSharp` and create a `NeuralNetwork` by providing the size of
each _layer_.

```csharp
using SynapsesCSharp;

int[] layers = { 4, 6, 5, 3 };
NeuralNetwork neuralNetwork = new NeuralNetwork(layers);
```

`neuralNetwork` has 4 layers. The first layer has 4 input nodes and the last
layer has 3 output nodes. There are 2 hidden layers with 6 and 5 neurons
respectively.

A reproducible network can be created by providing a seed:

```csharp
NeuralNetwork seededNetwork = new NeuralNetwork(layers, 1000);
```

A network can also be created from its JSON representation:

```csharp
NeuralNetwork loadedNetwork = new NeuralNetwork(json);
```

### Get a prediction

```csharp
double[] inputValues = { 1.0, 0.5625, 0.511111, 0.47619 };
double[] prediction = neuralNetwork.prediction(inputValues);
```

`prediction` should be something like `[ 0.8296, 0.6996, 0.4541 ]`.

Note that the lengths of `inputValues` and `prediction` equal the sizes of the
input and output layers respectively.

### Fit network

```csharp
double learningRate = 0.5;
double[] expectedOutput = { 0.0, 1.0, 0.0 };

neuralNetwork.fit(
    learningRate,
    inputValues,
    expectedOutput
);
```

`fit` adjusts the weights of `neuralNetwork` to a single observation in place.

To train a neural network, fit with multiple observations, for example by
looping over a dataset:

```csharp
IEnumerable<(double[] inputValues, double[] expectedOutput)> dataset = ...;

foreach (var sample in dataset)
{
    neuralNetwork.fit(
        learningRate,
        sample.inputValues,
        sample.expectedOutput
    );
}
```

### XOR example

A minimal test that a network with a hidden layer can learn the XOR function:

```csharp
var xorData = new (double[] Input, double[] Expected)[]
{
    (new[] { 0.0, 0.0 }, new[] { 0.0 }),
    (new[] { 0.0, 1.0 }, new[] { 1.0 }),
    (new[] { 1.0, 0.0 }, new[] { 1.0 }),
    (new[] { 1.0, 1.0 }, new[] { 0.0 })
};

NeuralNetwork xorNetwork = new NeuralNetwork(new[] { 2, 3, 1 }, 42);

for (int epoch = 0; epoch < 2000; epoch++)
{
    foreach (var sample in xorData)
    {
        xorNetwork.fit(0.5, sample.Input, sample.Expected);
    }
}

// [0, 0] -> ~0.0
// [0, 1] -> ~1.0
// [1, 0] -> ~1.0
// [1, 1] -> ~0.0
```

The same convergence check is covered by `XorTest`.

### Parallel operations

For networks with large layers, use the parallel counterparts of `prediction`,
`errors`, and `fit`:

```csharp
double[] parallelPrediction =
    neuralNetwork.parPrediction(inputValues);

double[] parallelErrors =
    neuralNetwork.parErrors(
        learningRate,
        inputValues,
        expectedOutput
    );

neuralNetwork.parFit(
    learningRate,
    inputValues,
    expectedOutput
);
```

For small networks, the serial versions are usually faster. Like `fit`,
`parFit` modifies the network in place.

> **Performance note:** Parallel operations allocate many short-lived objects.
> For allocation-heavy workloads, enable server garbage collection in your
> application project so parallel operations can benefit more from it:
>
> ```xml
> <PropertyGroup>
>     <ServerGarbageCollection>true</ServerGarbageCollection>
> </PropertyGroup>
> ```

### Create a customized neural network

The _activation function_ of the neurons created with `new NeuralNetwork(layers)`
is a sigmoid one. If you want to customize the _activation functions_ and the
_weight distribution_, pass them to the constructor.

```csharp
using System;

ActivationFunction activationF(int layerIndex) {
    switch (layerIndex) {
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

double weightInitF(int _layerIndex) {
    return 1.0 - 2.0 * rnd.NextDouble();
}

NeuralNetwork customizedNetwork =
    new NeuralNetwork(
        layers,
        activationF,
        weightInitF
    );
```

Available activation functions are `ActivationFunction.sigmoid`,
`ActivationFunction.identity`, `ActivationFunction.tanh`, and
`ActivationFunction.leakyReLU`.

## Visualization

Call `toSvg` to take a brief look at its _svg drawing_.

![Network Drawing](https://github.com/mrdimosthenis/SynapsesCSharp/blob/master/network-drawing.png?raw=true)

The color of each neuron depends on its _activation function_ while the
transparency of the synapses depends on their _weight_.

```csharp
string svg = customizedNetwork.toSvg();
```

## Save and load a neural network

JSON instances are **compatible** across platforms!
We can generate, train and save a neural network in Python
and then load and make predictions in JavaScript!

### toJson

Call `toJson` on a neural network and get a string representation of it.
Use it as you like. Save `json` in the file system or insert into a database
table.

```csharp
string json = customizedNetwork.toJson();
```

### ofJson

```csharp
NeuralNetwork loadedNetwork = new NeuralNetwork(json);
```

`new NeuralNetwork(json)` turns a json string into a neural network.

## Encoding and decoding

_One hot encoding_ is a process that turns discrete attributes into a list of
_0.0_ and _1.0_.
_Minmax normalization_ scales continuous attributes into values between _0.0_
and _1.0_.
You can use `DataPreprocessor` for datapoint encoding and decoding.

The first parameter of the `DataPreprocessor` constructor is a list of tuples
_(attributeName, discreteOrNot)_.

```csharp
using System.Collections.Generic;
using System.Linq;

Dictionary<string, string> setosaDatapoint =
    new Dictionary<string, string>()
        {
            {"petal_length", "1.5"},
            {"petal_width", "0.1"},
            {"sepal_length", "4.9"},
            {"sepal_width", "3.1"},
            {"species", "setosa"}
        };

Dictionary<string, string> versicolorDatapoint =
    new Dictionary<string, string>()
        {
            {"petal_length", "3.8"},
            {"petal_width", "1.1"},
            {"sepal_length", "5.5"},
            {"sepal_width", "2.4"},
            {"species", "versicolor"}
        };

Dictionary<string, string> virginicaDatapoint =
    new Dictionary<string, string>()
        {
            {"petal_length", "6.0"},
            {"petal_width", "2.2"},
            {"sepal_length", "5.0"},
            {"sepal_width", "1.5"},
            {"species", "virginica"}
        };

IEnumerable<Dictionary<string, string>> dataset =
    new List<Dictionary<string, string>>()
    {
        setosaDatapoint,
        versicolorDatapoint,
        virginicaDatapoint
    };

DataPreprocessor dataPreprocessor =
    new DataPreprocessor(
        new (string, bool)[]
            {
                ("petal_length", false),
                ("petal_width", false),
                ("sepal_length", false),
                ("sepal_width", false),
                ("species", true)
            },
        dataset
    );

IEnumerable<double[]> encodedDatapoints = dataset.Select(x =>
    dataPreprocessor.encodedDatapoint(x)
);
```

`encodedDatapoints` equals to:

```json
[ [ 0.0     , 0.0     , 0.0     , 1.0     , 0.0, 0.0, 1.0 ],
  [ 0.511111, 0.476190, 1.0     , 0.562500, 0.0, 1.0, 0.0 ],
  [ 1.0     , 1.0     , 0.166667, 0.0     , 1.0, 0.0, 0.0 ] ]
```

Save and load the preprocessor by calling `dataPreprocessor.toJson()` and
`new DataPreprocessor(json)`.

## Evaluation

To evaluate a neural network, you can call
`Statistics.rootMeanSquareError` and provide the expected and predicted values.

```csharp
IEnumerable<(double[], double[])> expectedWithOutputValues =
    new List<(double[], double[])>()
    {
        (new double[] { 0.0, 0.0, 1.0 }, new double[] { 0.0, 0.0, 1.0 }),
        (new double[] { 0.0, 0.0, 1.0 }, new double[] { 0.0, 1.0, 1.0 })
    };

double rmse = Statistics
    .rootMeanSquareError(expectedWithOutputValues);
```
