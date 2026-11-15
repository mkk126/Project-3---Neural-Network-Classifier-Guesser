import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from analysis import blockCount, getStates


# Neural network settings. Same as the logistic regression model for consistency in training and evaluation.
experimentFile = Path(__file__).resolve().parent / "runs" / "experiment1.json"
dataDirectory = Path(__file__).resolve().parent / "data"
figuresDirectory = Path(__file__).resolve().parent / "figures"
trainFraction = 0.8
randomSeed = 42
numberOfEpochs = 400


# Three inputs -> 1 layer with 16 neurons -> 1 output neuron for predicting the remaining movements.
# The model architecture is designed to capture non-linear relationships between the input features and the target variable.
def makeModel():
    return nn.Sequential(
        nn.Linear(3, 16),
        nn.ReLU(),
        nn.Linear(16, 1)
    )


# Train the model, evaluate its predictions on the test set, and convert the normalized outputs back into movement counts.
def main():
    with open(experimentFile, "r", encoding="utf-8") as file:
        experiment = json.load(file)

    features = []
    targets = []
    trialIds = []
    coordinates = np.linspace(0, 1, blockCount)

    # Iterate over all trials and runs, extracting the relevant features and targets for the improved Type B bot.
    for trial in experiment["trials"]:
        for run in trial["runs"]:
            if run["botType"] != "TypeBBotImproved" or not run["result"]["success"]:
                continue

            # Use the same three inputs as regression.py for a fair comparison.
            # largest cell belief, distance to the belief centroid, and average map block value are used as input features.
            for vector, measurements in getStates(trial, run):
                mapBlocks = vector[:blockCount ** 2]
                beliefBlocks = vector[blockCount ** 2:2 * blockCount ** 2]
                beliefBlocks = beliefBlocks.reshape(blockCount, blockCount)

                # compute the belief centroid coordinates for the current state
                beliefRow = np.sum(beliefBlocks.sum(axis=1) * coordinates)
                beliefCol = np.sum(beliefBlocks.sum(axis=0) * coordinates)
                distance = np.hypot(vector[-2] - beliefRow, vector[-1] - beliefCol)

                features.append([
                    measurements["maxProbability"],
                    distance,
                    mapBlocks.mean()
                ])
                # append the computed features to the features list
                targets.append(measurements["remainingMoves"])
                trialIds.append(trial["trial"])

        if trial["trial"] % 100 == 0:
            print(f"Processed {trial['trial']} trials")

    features = np.asarray(features, dtype=float)
    targets = np.asarray(targets, dtype=float)
    trialIds = np.asarray(trialIds)

    if len(features) == 0:
        raise ValueError("No improved Type B states were found.")

    #Shuffle the trial IDs to create a random train/test split while keeping all states from the same trial together.
    random = np.random.default_rng(randomSeed)
    trials = random.permutation(np.unique(trialIds))
    split = int(len(trials) * trainFraction)
    trainMask = np.isin(trialIds, trials[:split])
    testMask = ~trainMask

    if not trainMask.any() or not testMask.any():
        raise ValueError("Need at least two trials for training and testing.")

    #Standardize the input features and target variable using the training data statistics.
    mean = features[trainMask].mean(axis=0)
    deviation = features[trainMask].std(axis=0)
    deviation[deviation == 0] = 1
    xTrain = (features[trainMask] - mean) / deviation
    xTest = (features[testMask] - mean) / deviation

    yTrain = targets[trainMask]
    yTest = targets[testMask]
    targetMean = yTrain.mean()
    targetDeviation = yTrain.std() or 1.0

    # Initialize the neural network model, optimizer, and loss function for training.
    torch.manual_seed(randomSeed)
    torch.set_num_threads(1)
    model = makeModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    lossFunction = nn.MSELoss()

    trainInputs = torch.tensor(xTrain, dtype=torch.float32)
    trainTargets = torch.tensor(
        (yTrain - targetMean) / targetDeviation, dtype=torch.float32
    ).reshape(-1, 1)
    testInputs = torch.tensor(xTest, dtype=torch.float32)

    # Begin the training loop, iterating over the specified number of epochs.
    for epoch in range(numberOfEpochs):
        optimizer.zero_grad()
        predictions = model(trainInputs)
        loss = lossFunction(predictions, trainTargets)
        loss.backward()
        optimizer.step()

    # Convert normalized predictions back into movement counts.
    #Clip negative predictions to zero to ensure non-negative movement counts.
    model.eval()
    with torch.no_grad():
        trainPredictions = model(trainInputs).numpy().ravel() * targetDeviation + targetMean
        predictions = model(testInputs).numpy().ravel() * targetDeviation + targetMean
    trainPredictions = np.maximum(0, trainPredictions)
    predictions = np.maximum(0, predictions)

    # Compare predictions against baseline strategies
    baselinePredictions = np.full(len(yTest), targetMean)
    baselineMae = np.mean(np.abs(baselinePredictions - yTest))
    modelMae = np.mean(np.abs(predictions - yTest))
    trainMae = np.mean(np.abs(trainPredictions - yTrain))
    medianBaselineMae = np.mean(np.abs(yTest - np.median(yTrain)))
    baselineRmse = np.sqrt(np.mean((baselinePredictions - yTest) ** 2))
    medianBaselineRmse = np.sqrt(np.mean((np.median(yTrain) - yTest) ** 2))
    modelRmse = np.sqrt(np.mean((predictions - yTest) ** 2))

    print(f"Training states: {len(yTrain)}, testing states: {len(yTest)}")
    print(f"Constant baseline MAE: {baselineMae:.2f} movements")
    print(f"Median baseline MAE: {medianBaselineMae:.2f} movements")
    print(f"Neural network training MAE: {trainMae:.2f} movements")
    print(f"Neural network MAE: {modelMae:.2f} movements")
    print(f"Constant baseline RMSE: {baselineRmse:.2f} movements")
    print(f"Median baseline RMSE: {medianBaselineRmse:.2f} movements")
    print(f"Neural network RMSE: {modelRmse:.2f} movements")
    print(f"MAE improvement: {(baselineMae - modelMae) / baselineMae:.1%}")

    # Save the learned weights and normalization values
    dataDirectory.mkdir(exist_ok=True)
    modelPath = dataDirectory / "neuralNetwork.pt"
    torch.save({
        "weights": model.state_dict(),
        "featureMean": mean.tolist(),
        "featureDeviation": deviation.tolist(),
        "targetMean": float(targetMean),
        "targetDeviation": float(targetDeviation)
    }, modelPath)

    # Plot the held-out predictions against the actual remaining movements.
    figuresDirectory.mkdir(exist_ok=True)
    plt.scatter(yTest, predictions, s=8, alpha=0.35)
    limit = max(yTest.max(), predictions.max())
    plt.plot([0, limit], [0, limit], "k--", linewidth=1)
    plt.xlabel("Actual remaining movements")
    plt.ylabel("Predicted remaining movements")
    plt.title("Neural network on improved Type B states")
    plt.tight_layout()
    figurePath = figuresDirectory / "neuralNetwork.png"
    plt.savefig(figurePath, dpi=200)
    plt.close()

    print("Saved:", modelPath)
    print("Saved:", figurePath)


if __name__ == "__main__":
    main()
