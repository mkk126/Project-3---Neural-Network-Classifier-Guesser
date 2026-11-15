import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from analysis import blockCount, getStates


# Regression settings.
experimentFile = Path(__file__).resolve().parent / "runs" / "experiment1.json"
figuresDirectory = Path(__file__).resolve().parent / "figures"
trainFraction = 0.8
randomSeed = 42


# Use the improved bot's recorded states to predict its remaining movement actions.
def main():
    with open(experimentFile, "r", encoding="utf-8") as file:
        experiment = json.load(file)

    features = []
    targets = []
    trialIds = []
    coordinates = np.linspace(0, 1, blockCount)

    for trial in experiment["trials"]:
        for run in trial["runs"]:
            if run["botType"] != "TypeBBotImproved" or not run["result"]["success"]:
                continue

            # Reuse the sampled states and probability updates from Question 1.
            for vector, measurements in getStates(trial, run):
                mapBlocks = vector[:blockCount ** 2]
                beliefBlocks = vector[blockCount ** 2:2 * blockCount ** 2]
                beliefBlocks = beliefBlocks.reshape(blockCount, blockCount)

                # Use three simple measurements of the map, beliefs, and position.
                # The belief center is the probability-weighted average location.
                beliefRow = np.sum(beliefBlocks.sum(axis=1) * coordinates)
                beliefCol = np.sum(beliefBlocks.sum(axis=0) * coordinates)
                distance = np.hypot(vector[-2] - beliefRow, vector[-1] - beliefCol)

                features.append([
                    measurements["maxProbability"],
                    distance,
                    mapBlocks.mean()
                ])
                targets.append(measurements["remainingMoves"])
                trialIds.append(trial["trial"])

        if trial["trial"] % 100 == 0:
            print(f"Processed {trial['trial']} trials")

    features = np.asarray(features, dtype=float)
    targets = np.asarray(targets, dtype=float)
    trialIds = np.asarray(trialIds)

    if len(features) == 0:
        raise ValueError("No improved Type B states were found.")

    # Keep entire trials together when splitting training and testing data.
    random = np.random.default_rng(randomSeed)
    trials = random.permutation(np.unique(trialIds))    
    split = int(len(trials) * trainFraction)
    trainMask = np.isin(trialIds, trials[:split])
    testMask = ~trainMask

    if not trainMask.any() or not testMask.any():
        raise ValueError("Need at least two trials for training and testing.")

    # Normalize using training-set statistics so test data cannot influence training.
    mean = features[trainMask].mean(axis=0)
    deviation = features[trainMask].std(axis=0)
    deviation[deviation == 0] = 1
    xTrain = (features[trainMask] - mean) / deviation
    xTest = (features[testMask] - mean) / deviation
    yTrain = targets[trainMask]
    yTest = targets[testMask]

    # Add an intercept and fit linear regression using least squares.
    xTrain = np.column_stack((np.ones(len(xTrain)), xTrain))
    xTest = np.column_stack((np.ones(len(xTest)), xTest))
    weights = np.linalg.lstsq(xTrain, yTrain, rcond=None)[0]
    predictions = np.maximum(0, xTest @ weights)

    # Compare against the constant prediction of the training-set average.
    baselinePredictions = np.full(len(yTest), yTrain.mean())
    modelMae = np.mean(np.abs(predictions - yTest))
    baselineMae = np.mean(np.abs(baselinePredictions - yTest))
    medianBaselineMae = np.mean(np.abs(yTest - np.median(yTrain)))
    modelRmse = np.sqrt(np.mean((predictions - yTest) ** 2))
    baselineRmse = np.sqrt(np.mean((baselinePredictions - yTest) ** 2))

    print(f"Training states: {len(yTrain)}, testing states: {len(yTest)}")
    print(f"Constant baseline MAE: {baselineMae:.2f} movements")
    print(f"Linear regression MAE: {modelMae:.2f} movements")
    print(f"Median baseline MAE: {medianBaselineMae:.2f} movements")
    print(f"Constant baseline RMSE: {baselineRmse:.2f} movements")
    print(f"Linear regression RMSE: {modelRmse:.2f} movements")
    print(f"MAE improvement: {(baselineMae - modelMae) / baselineMae:.1%}")

    # Plot the held-out predictions against the actual remaining movements.
    figuresDirectory.mkdir(exist_ok=True)
    plt.scatter(yTest, predictions, s=8, alpha=0.35)
    limit = max(yTest.max(), predictions.max())
    plt.plot([0, limit], [0, limit], "k--", linewidth=1)
    plt.xlabel("Actual remaining movements")
    plt.ylabel("Predicted remaining movements")
    plt.title("Linear regression on improved Type B states")
    plt.tight_layout()
    plt.savefig(figuresDirectory / "regression.png", dpi=200)
    plt.close()
    print("Saved:", figuresDirectory / "regression.png")


if __name__ == "__main__":
    main()
