import tkinter as tk
from simulation import startRecording, saveRecording, runTimeStep


# Draw the ship and its knowledge.
def drawShip(canvas, ship, bot, botPosition, lostBotPosition, cellSize):

    # Erase the previous frame so moving bots do not leave colored cells
    canvas.delete("all")

    path = set(getattr(bot, "path", None) or [])
    probabilities = getattr(bot, "probabilities", None)
    maxProbability = max(probabilities.values(), default=0) if probabilities is not None else 0

    # Draw the entire grid using the saved map
    for row, cells in enumerate(ship):
        for col, openCell in enumerate(cells):
            position = (row, col)
            color = "gray" if not openCell else "lightblue"

            if openCell:
                # Type B: color cells in a gradient by their estimated probability.
                if probabilities is not None and maxProbability:
                    intensity = (probabilities.get(position, 0) / maxProbability) ** 0.5
                    color = f"#{int(210+25*intensity):02x}{int(231-140*intensity):02x}{int(239-170*intensity):02x}"

                #Draw both bots and the path on topmost layer of the grid.
                if position in path:
                    color = "yellow"
                if position == lostBotPosition:
                    color = "limegreen"
                # Purple means the LocatorBot is on the LostBot cell but has not detected it yet.
                if position == botPosition:
                    color = "mediumpurple" if position == lostBotPosition else "blue"

            # Convert the grid row/column into pixel coordinates for Tkinter
            x, y = col * cellSize, row * cellSize
            canvas.create_rectangle(x, y, x + cellSize, y + cellSize, fill=color, outline="black")


# Run the simulation via button clicks, and show all needed info
def visualizeShip(ship, bot, botPosition, lostBotPosition, movementCost=1.0, detectorCost=0.5):
    # Create a new Tkinter window for this one live simulation.
    window = tk.Tk()
    botName = type(bot).__name__
    window.title("LocatorBot Visualizer: " + botName)

    # Scale cells based on ship size and screen height
    cellSize = max(1, min(750, int(window.winfo_screenheight() * 0.7)) // len(ship))
    canvas = tk.Canvas(window, width=len(ship[0])*cellSize, height=len(ship)*cellSize)
    canvas.pack()

    # Display which strategy is running and its detector setting.
    tk.Label(window, text=f"Bot: {botName} | alpha = {bot.alpha}").pack()
    actionLabel = tk.Label(window)
    actionLabel.pack()
    statusLabel = tk.Label(window)
    statusLabel.pack()

    # Start saving the simulation events to a recording file for later replay.
    startRecording(ship, bot, botPosition, lostBotPosition, movementCost, detectorCost)
    saveRecording(bot)

    state = {"position": botPosition}

    # Refresh the labels and grid using the latest saved simulation event.
    def redraw():
        result = bot._runRecording["result"]
        latest = bot._runRecording["events"][-1]
        actionLabel.config(text=f"Actions: {result['actionCount']} | Moves: {result['moveActions']} | "
                                f"Detections: {result['detectorActions']} | Cost: {result['totalCost']:.2f}")
        statusLabel.config(text=f"{result['status']} | Last action: {latest['action']} "
                                f"{latest.get('detectorResult', '')}")
        drawShip(canvas, ship, bot, state["position"], lostBotPosition, cellSize)

    # Run a single action.
    def nextStep():
        # If the bot has already finished, do not run another step.
        if bot._runRecording["result"]["status"] != "RUNNING":
            return

        state["position"], action, status = runTimeStep(
            ship, bot, state["position"], lostBotPosition, movementCost, detectorCost
        )

        if status != "CONTINUE":
            nextButton.config(state="disabled")
        redraw()

    nextButton = tk.Button(window, text="Next Step", command=nextStep)
    nextButton.pack(pady=5)
    tk.Label(window, text="Blue: LocatorBot | Yellow: path | Red: higher probability | "
                          "Lime: LostBot").pack()

    redraw()
    window.mainloop()
