from shipGeneration import generateShip
from simulation import placeEntities
from visualizer import visualizeShip
from bots.typeBBot import TypeBBot
from bots.typeBBotImproved import TypeBBotImproved


# Choose a Type B strategy: B for baseline or BI for improved.
dimension = 20
botType = "B"
alpha = 0.5

detectorCost = 0.5


def main():
    # Generate a ship and randomly place the LocatorBot and LostBot.
    ship = generateShip(dimension)
    botPosition, lostBotPosition = placeEntities(ship)

    # Match each bot type to its class and detector setting.
    botClasses = {
        "B": (TypeBBot, alpha),
        "BI": (TypeBBotImproved, alpha),
    }

    if botType not in botClasses:
        raise ValueError("Unknown botType: " + botType)

    # Create the selected bot. Both strategies use standard movement costs.
    botClass, setting = botClasses[botType]
    bot = botClass(ship, setting)
    movementCost = 1.0

    # The visualizer runs and records the simulation one action per click.
    # Closing the window returns control to main without restarting the bot.
    visualizeShip(
        ship, bot, botPosition, lostBotPosition,
        movementCost, detectorCost
    )

    # Read the existing recording instead of running the bot a second time.
    result = bot._runRecording["result"]

    print(
        f"Status: {result['status']} | "
        f"Moves: {result['moveActions']} | "
        f"Detections: {result['detectorActions']} | "
        f"Cost: {result['totalCost']:.2f}"
    )
    print("Saved recording:", bot.lastRecordingPath)


if __name__ == "__main__":
    main()
