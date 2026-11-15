import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from analysis import getStates


# Classify whether a recorded state came from the baseline or improved Type B bot using logistic regression.
experimentFile = Path(__file__).resolve().parent / "runs" / "experiment1.json"
trainFraction = 0.8
# Random seed for reproducibility of the train/test split and model initialization
randomSeed = 42
numberOfEpochs = 200

#Load the experiment data from the JSON file and extract the features and labels for classification.
def main():
    with open(experimentFile, "r", encoding="utf-8") as file:
        experiment = json.load(file)

    features = []
    labels = []
    trialIds = []

    # Sample five states from every successful episode, equally for both bots.
    for trial in experiment["trials"]:
        for run in trial["runs"]:
            if not run["result"]["success"]:
                continue
            if run["botType"] not in ("TypeBBot", "TypeBBotImproved"):
                continue

            label = int(run["botType"] == "TypeBBotImproved")
            for vector, measurements in getStates(trial, run):
                features.append(vector)
                labels.append(label)
                trialIds.append(trial["trial"])

        if trial["trial"] % 100 == 0:
            print(f"Processed {trial['trial']} trials")

    # Convert the collected features, labels, and trial IDs into NumPy arrays for further processing.
    features = np.asarray(features, dtype=float)
    labels = np.asarray(labels, dtype=np.float32)
    trialIds = np.asarray(trialIds)
    if len(features) == 0:
        raise ValueError("No Type B states were found.")

    #Shuffle the trial IDs to create a random train/test split while keeping all states from the same trial together.
    random = np.random.default_rng(randomSeed)
    trials = random.permutation(np.unique(trialIds))
    split = int(len(trials) * trainFraction)
    trainMask = np.isin(trialIds, trials[:split])
    testMask = ~trainMask

    if not trainMask.any() or not testMask.any():
        raise ValueError("Need at least two trials for training and testing.")

    #Standardize the features using the mean and standard deviation computed from the training states only.
    mean = features[trainMask].mean(axis=0)
    deviation = features[trainMask].std(axis=0)
    deviation[deviation == 0] = 1
    xTrain = torch.tensor((features[trainMask] - mean) / deviation, dtype=torch.float32)
    xTest = torch.tensor((features[testMask] - mean) / deviation, dtype=torch.float32)
    yTrain = torch.tensor(labels[trainMask].reshape(-1, 1))
    yTest = labels[testMask].astype(int)

    # A single linear layer with binary cross entropy
    # Initialize the logistic regression model with a single linear layer and set up the optimizer and loss function.
    torch.manual_seed(randomSeed)
    torch.set_num_threads(1)
    model = nn.Linear(xTrain.size(1), 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    lossFunction = nn.BCEWithLogitsLoss()

    # Train the logistic regression model using the training data for the specified number of epochs.
    for epoch in range(numberOfEpochs):
        optimizer.zero_grad()
        loss = lossFunction(model(xTrain), yTrain)
        loss.backward()
        optimizer.step()

    # A positive score predicts improved; a negative score predicts baseline.
    model.eval()
    with torch.no_grad():
        predictions = (model(xTest).numpy().ravel() >= 0).astype(int)

    # Evaluate the model's predictions on the test set and compute various accuracy metrics.
    accuracy = np.mean(predictions == yTest)
    baselineAccuracy = max(np.mean(yTest == 0), np.mean(yTest == 1))
    baselineCorrect = np.sum((yTest == 0) & (predictions == 0))
    baselineIncorrect = np.sum((yTest == 0) & (predictions == 1))
    improvedCorrect = np.sum((yTest == 1) & (predictions == 1))
    improvedIncorrect = np.sum((yTest == 1) & (predictions == 0))

    print(f"Training states: {len(xTrain)}, testing states: {len(xTest)}")
    print(f"Chance/majority baseline accuracy: {baselineAccuracy:.1%}")
    print(f"Logistic regression accuracy: {accuracy:.1%}")
    print(f"Baseline correctly identified: {baselineCorrect}, misidentified: {baselineIncorrect}")
    print(f"Improved correctly identified: {improvedCorrect}, misidentified: {improvedIncorrect}")


if __name__ == "__main__":
    main()
