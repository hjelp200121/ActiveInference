from RoombaEnv import RoombaEnv
from ActiveInference import ActiveAgent
from FullyObservableAI import FullyObservableAgent
from HierarchicalActiveInference import HierActiveAgent

import numpy as np

show = "human"
player = "hai"

randomStart = False
obstacleMode = "random"
episodesPerRandom = 1
filename = "gifs/roombaActiveInference.gif"
noiseLevel = 0
seed = 1

debug = True

env = RoombaEnv(randomStart=randomStart, obstacleMode=obstacleMode, episodesPerRandom=episodesPerRandom, renderMode=show, noiseLevel=noiseLevel, seed=seed)
envVariables = (env.width, env.height, env.observationMode, env.noiseLevel)

if player == "ai":
    agent = ActiveAgent(envVariables)
elif player == "hai":
    agent = HierActiveAgent(envVariables)
elif player == "fullObs":
    agent = FullyObservableAgent(envVariables)

obs, info = env.reset()

if player == "ai" or player == "hai":
    agent.resetEpisode(fullReset=True, randomStart=randomStart)
elif player == "fullObs":
    agent.resetEpisode(fullReset=True, randomStart=randomStart)
    agent.setFullGrid(info[0], info[1])

steps = 0

while debug:
    truePositionBefore = env.roombaPosition ###
    
    if player == "ai" or player == "fullObs" or player == "hai":
        action = agent.chooseAction(print=True)
    elif player == "random":
        action = env.action_space.sample()

    ###
    dx, dy = agent.actions[action]
    target = (truePositionBefore[0] + dx,
            truePositionBefore[1] + dy)
    targetObject = env.grid[target[1], target[0]]

    obs, reward, terminated, truncated, info = env.step(action)

    if player == "ai" or player == "hai":
        agent.update(action, obs)
    elif player == "fullobs":
        agent.setFullGrid(info[0], info[1])

    topPositions = np.argsort(agent.positionBelief)[-5:][::-1]

    topBeliefs = [
        (
            agent.positions[i],
            round(agent.positionBelief[i], 3),
            round(agent.blockBelief[i], 3),
            round(agent.exploredBelief[i], 3)
        )
        for i in topPositions
    ]

    hierarchy = agent.lastHierarchyInfo
    steps += 1
    print(
        f"\nStep: {steps}"
        f"\nBefore: {truePositionBefore}"
        f"\nAction: {action}"
        f"\nTarget: {target}, object: {targetObject}"
        f"\nObservation: {obs}"
        f"\nAfter: {env.roombaPosition}"
        f"\nTop beliefs: {topBeliefs}"
        f"\nGoal region: {hierarchy.get('goalRegion')}"
        f"\nShort goal: {hierarchy.get('shortGoalRegion')}"
        f"\nPath: {hierarchy.get('path')}"
    )

    x, y = env.roombaPosition
    idx = agent.positionIndex[(x, y)]

    info = agent.getHierarchyInfo()
    goalPref = info["goalPreference"]
    reachable = info["reachableMask"]

    print("\nCurrent position:", (x, y))
    print("Short goal:", info["shortGoalRegion"])

    for action, (dx, dy) in enumerate(agent.actions):
        pos = (x + dx, y + dy)
        neighbour = agent.positionIndex.get(pos)

        if neighbour is None:
            print(pos, "Wall")
            continue

        print(
            f"{pos}: "
            f"Block={agent.blockBelief[neighbour]:.3f}, "
            f"Explored={agent.exploredBelief[neighbour]:.3f}, "
            f"Reachable={reachable[neighbour]}, "
            f"Distance={agent.lastFineDistances[neighbour]:.3f}, "
            f"GoalPref={goalPref[neighbour]:.6f}"
        )

    sideA, sideB = agent.regionEdges[(8, 9)]

    for a, b in zip(sideA, sideB):
        print(
            agent.positions[a],
            agent.positions[b],
            agent.blockBelief[a],
            agent.blockBelief[b]
        )

    if terminated or truncated:
        obs, info = env.reset()
        steps = 0
        if player == "ai" or player == "hai":
            agent.resetEpisode(fullReset=False, randomStart=randomStart)
        elif player == "fullObs":
            agent.resetEpisode(fullReset=False, randomStart=randomStart)
            agent.setFullGrid(info[0], info[1])

while not debug:
    if player == "ai" or player == "fullObs" or player == "hai":
        action = agent.chooseAction()
    elif player == "random":
        action = env.action_space.sample()

    obs, reward, terminated, truncated, info = env.step(action)

    if player == "ai" or player == "hai":
        agent.update(action, obs)
    elif player == "fullobs":
        agent.setFullGrid(info[0], info[1])

    if terminated or truncated:
        obs, info = env.reset()
        if player == "ai" or player == "hai":
            agent.resetEpisode(fullReset=False, randomStart=randomStart)
        elif player == "fullObs":
            agent.resetEpisode(fullReset=False, randomStart=randomStart)
            agent.setFullGrid(info[0], info[1])