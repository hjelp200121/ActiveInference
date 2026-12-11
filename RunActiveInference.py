from RoombaEnv import RoombaEnv
from ActiveInference import ActiveAgent
from FullyObservableAI import FullyObservableAgent
from HierarchicalActiveInference import HierActiveAgent

show = "human"
player = "hai"

randomStart = True

env = RoombaEnv((10,10), "binary", randomStart, "preset", 10000, show, 0)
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

while True:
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