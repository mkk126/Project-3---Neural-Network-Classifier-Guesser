import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from bots.typeBBot import TypeBBot


#Analysis settings.
#Read the recorded experiment and save the analysis
experimentFile = Path(__file__).resolve().parent / "runs" / "experiment1.json"
dataDirectory = Path(__file__).resolve().parent / "data"
figuresDirectory = Path(__file__).resolve().parent / "figures"
#The amount of regions the ship is divided into for analysis.
blockCount = 10
#The points of the detector progress that are sampled
sampleFractions = [0.1, 0.3, 0.5, 0.7, 0.9]


# Rebuild one episode's probability distributions using its recorded detector results.
def getStates(trial, run):
    ship = trial["ship"]
    bot = TypeBBot(ship, run["detectorSettings"]["alpha"])
    totalMoves = run["result"]["moveActions"]

    # The final FOUND detection ends the search, so only earlier detections count.
    detectorCount = sum(
        action[0] == "D" and action[3] != "FOUND"
        for action in run["actions"]
    )
    if detectorCount == 0:
        return []

    #Indices for the detector progress samples. If an episode is short enough that it cant be fractioned appropriately, the same index can be selected more than once.
    sampleIndices = [int(fraction * (detectorCount - 1)) for fraction in sampleFractions]
    selectedIndices = set(sampleIndices)
    savedStates = {}
    detectionIndex = 0
    movesSoFar = 0

    for action in run["actions"]:
        if action[0] == "M":
            movesSoFar += 1
            continue
        if action[3] == "FOUND":
            break

        #Replay the detector result
        position = (action[1], action[2])
        bot.updateKnowledge(position, action[3])

        #Save the belief state from after the detector update
        if detectionIndex in selectedIndices:
            features, maxProbability = makeFeatures(ship, bot.probabilities, position)
            savedStates[detectionIndex] = (
                features,
                {
                    "maxProbability": maxProbability,
                    "movesSoFar": movesSoFar,
                    "remainingMoves": totalMoves - movesSoFar
                }
            )
        detectionIndex += 1

    #Return the list
    return [savedStates[index] for index in sampleIndices]


# Convert the ship into its features, and return the highest probability assigned to any cell.
# 202 features: 100 for the ship blocks, 100 for the belief blocks, and 2 for the normalized position.
# The features are used for PCA analysis to reduce the dimensionality of the state space.
def makeFeatures(ship, probabilities, position):
    dimension = len(ship)
    if dimension % blockCount != 0:
        raise ValueError("Ship dimension must be divisible by blockCount.")

    # Convert the ship and belief probabilities into numpy arrays for easier manipulation.
    shipGrid = np.asarray(ship, dtype=float)
    probabilityGrid = np.zeros((dimension, dimension), dtype=float)
    for (row, col), probability in probabilities.items():
        probabilityGrid[row, col] = probability

    #Reshape the ship and belief grids into blocks for feature extraction.
    #The mean of each block represents the fraction of open space within the block
    #The sum is the belief mass, and represents the total probability assigned to the block.
    blockSize = dimension // blockCount
    shape = (blockCount, blockSize, blockCount, blockSize)
    mapBlocks = shipGrid.reshape(shape).mean(axis=(1, 3)).ravel()
    beliefBlocks = probabilityGrid.reshape(shape).sum(axis=(1, 3)).ravel()

    #Normalize the position to be within the range [0, 1]
    location = np.asarray(position, dtype=float) / max(dimension - 1, 1)
    features = np.concatenate((mapBlocks, beliefBlocks, location))
    return features, float(probabilityGrid.max())


#Project the high-dimensional states onto two principal components.
#So that the dimension can be reduced for visualization.
def runPca(features):
    #Center and scale the features to have zero mean and unit variance before performing PCA.
    mean = features.mean(axis=0)
    deviation = features.std(axis=0)
    deviation[deviation == 0] = 1
    normalized = (features - mean) / deviation

    #Covariance matrix of the normalized features, which captures the relationships between different features.
    #Im bad at matrix math but this basically tells us how much each feature varies and how they correlate with each other.
    #The eigenvectors with the largest eigenvalues capture the directions of maximum variance in the feature space.
    covariance = normalized.T @ normalized / (len(features) - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    #Keep the two largest eigenvalues and their corresponding eigenvectors for dimensionality reduction.
    order = np.argsort(eigenvalues)[::-1]
    points = normalized @ eigenvectors[:, order[:2]]
    #Return the projected points and the fraction of variance explained by the two principal components.
    explainedVariance = eigenvalues[order[:2]].sum() / eigenvalues.sum()
    return points, explainedVariance

#Build the dataset of features and labels from the experiment results.
def main():
    with open(experimentFile, "r", encoding="utf-8") as file:
        experiment = json.load(file)

    features = []
    labels = []
    results = []
    episodeFeatures = []
    episodeLabels = []

    for trial in experiment["trials"]:
        for run in trial["runs"]:
            if not run["result"]["success"]:
                continue
            if run["botType"] not in ("TypeBBot", "TypeBBotImproved"):
                continue

            botName = "Improved" if run["botType"] == "TypeBBotImproved" else "Baseline"
            states = getStates(trial, run)
            if not states:
                continue

            #Episode summary of the average state and the change in state from the first to the last sampled state.
            #Each episode gets a single feature vector that summarizes its overall behavior.
            episodeVectors = np.asarray([state[0] for state in states])
            episodeFeatures.append(np.concatenate((
                episodeVectors.mean(axis=0),
                episodeVectors[-1] - episodeVectors[0]
            )))
            episodeLabels.append(botName)

            #Collect individual state vectors and their corresponding measurements for later analysis.
            for index, (vector, measurements) in enumerate(states):
                features.append(vector)
                labels.append(botName)
                results.append({
                    "trial": trial["trial"],
                    "bot": botName,
                    "sampleFraction": sampleFractions[index],
                    **measurements
                })

        if trial["trial"] % 100 == 0:
            print(f"Processed {trial['trial']} trials")

    if len(features) < 2:
        raise ValueError("Not enough recorded states for PCA.")

    features = np.asarray(features, dtype=float)
    labels = np.asarray(labels)
    points, explainedVariance = runPca(features)

    dataDirectory.mkdir(exist_ok=True)
    figuresDirectory.mkdir(exist_ok=True)

    #Save the PCA coordinates and measurements for each state in the results dictionary.
    for result, point in zip(results, points):
        result["pc1"] = float(point[0])
        result["pc2"] = float(point[1])

    with open(dataDirectory / "stateAnalysis.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    # Color the PCA plot by bot after PCA has been calculated without labels.
    for botName in ("Baseline", "Improved"):
        selected = points[labels == botName]
        plt.scatter(selected[:, 0], selected[:, 1], s=4, alpha=0.25, label=botName)
    plt.xlabel("Principal component 1")
    plt.ylabel("Principal component 2")
    plt.title("PCA of Type B bot states")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figuresDirectory / "pca.png", dpi=200)
    plt.close()

    #Represent each episode by its summary feature vector and perform PCA on the episode-level data.
    episodePoints, episodeVariance = runPca(np.asarray(episodeFeatures))
    episodeLabels = np.asarray(episodeLabels)
    for botName in ("Baseline", "Improved"):
        selected = episodePoints[episodeLabels == botName]
        plt.scatter(selected[:, 0], selected[:, 1], s=6, alpha=0.35, label=botName)
    plt.xlabel("Principal component 1")
    plt.ylabel("Principal component 2")
    plt.title("PCA of Type B bot episodes")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figuresDirectory / "episodePca.png", dpi=200)
    plt.close()

    print(f"Analyzed {len(results)} states from {len(experiment['trials'])} trials")
    print(f"State PCA variance explained by first two components: {explainedVariance:.1%}")
    print(f"Episode PCA variance explained by first two components: {episodeVariance:.1%}")
    for botName in ("Baseline", "Improved"):
        values = [row["maxProbability"] for row in results if row["bot"] == botName]
        print(f"{botName} average maximum belief probability: {np.mean(values):.4f}")
    print("Saved:", dataDirectory / "stateAnalysis.csv")
    print("Saved:", figuresDirectory / "pca.png")
    print("Saved:", figuresDirectory / "episodePca.png")


if __name__ == "__main__":
    main()
