import numpy as np
from itertools import product
import heapq
import gymnasium as gym
from collections import deque

class RoombaEnv(gym.Env):
    #Partially observable 2d grid-world environment where the agents acts as a roomba trying to clean a room
    #Roomba moves one grid cell at a time in one of the directions.
    #It does not observe the grid or its own position, the observation is only the result of the last action.

    #actions: up, right, down, left = 0,1,2,3
    #objects: roomba, empty, cleared, wall, table, sofa, couch, chair = -1,0,1,2,3,4,5,6

    def __init__(self, gridSize=(10,10), observationMode="binary", randomStart=True, obstacleMode="preset", episodesPerRandom=1, maxSteps=1000, renderMode="human", noiseLevel=0.1, seed=None):
        self.rng = np.random.default_rng(seed)
        #print(np.random.get_state())

        ###Lav nogle checks om input passer

        self.width = gridSize[0]
        self.height = gridSize[1]
        self.observationMode = observationMode
        self.randomStart = randomStart
        self.obstacleMode = obstacleMode
        self.episodesPerRandom = episodesPerRandom
        self.maxSteps = maxSteps
        self.noiseLevel = noiseLevel

        self.episodeNum = 0

        self.action_space = gym.spaces.Discrete(4)

        if observationMode == "binary":
            self.observation_space = gym.spaces.Discrete(2)
        elif observationMode == "object":
            self.observation_space = gym.spaces.Discrete(6) ###Skift når jeg adder flere ting
        else:
            raise ValueError("Please give valid observationMode, either \"binary\" or \"object\" ")

        #Internal state
        self.grid = None
        self.roombaPosition = None
        self.lastObservation = 0
        self.stepCount = 0

        # For rendering
        self.window = None
        self.clock = None
        self.renderMode = renderMode


    def reset(self, *, seed=None):
        super().reset(seed=seed)
        self.stepCount = 0

        self._createGrid()

        if self.renderMode == "human":
            self.render()

        self.lastObservation = 0
        info = self.grid, self.roombaPosition
        self.episodeNum += 1
        return self.lastObservation, info

    def step(self, action):
        #Execute one movement
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        self.stepCount += 1
        x,y = self.roombaPosition
        if action == 0:
            dx, dy = 0, -1
        elif action == 1:
            dx, dy = 1, 0
        elif action == 2:
            dx, dy = 0, 1
        elif action == 3:
            dx, dy = -1, 0
        else:
            raise ValueError(f"Error converting action to position, action: {action}")

        newPos = (x + dx, y + dy)
        #Check collision
        noiseVal = self.rng.random(1)
        obj = self.grid[newPos[1], newPos[0]]
        if obj == 0 or obj == 1:
            x,y = self.roombaPosition
            self.grid[y,x] = 1
            self.roombaPosition = newPos
            if noiseVal >= self.noiseLevel:
                self.lastObservation = 0
            else:
                self.lastObservation = 1
            x,y = newPos
            self.grid[y,x] = -1
        elif self.observationMode == "binary":
            if noiseVal >= self.noiseLevel:
                self.lastObservation = 1
            else:
                self.lastObservation = 0
        else:
            if noiseVal >= self.noiseLevel:
                self.lastObservation = obj
            else:
                self.lastObservation = 0

        ###Lige nu er det ikke environmentet der giver en reward
        reward = 0.0

        if np.count_nonzero(self.grid) == self.width*self.height:
            terminated = True
        else:
            terminated = False
        truncated = self.stepCount >= self.maxSteps

        info = self.grid, self.roombaPosition

        #Render
        if self.renderMode == "human":
            self.render()

        return self.lastObservation, reward, terminated, truncated, info

    def _createGrid(self):
        if self.episodeNum % self.episodesPerRandom == 0:
            self.grid = np.zeros((self.height, self.width), dtype=np.int8)
            self.grid[0,:] = 2
            self.grid[-1,:] = 2
            self.grid[:,0] = 2
            self.grid[:,-1] = 2

            if self.obstacleMode == "preset":
                if self.width != 10 or self.height != 10:
                    raise ValueError(f"Grid size should be (10,10) for preset grid")
                #Table
                self.grid[6,6] = 3
                self.grid[6,8] = 3
                self.grid[8,6] = 3
                self.grid[8,8] = 3
                #Sofa
                self.grid[1,5:9] = 4
                self.grid[2,5] = 4
                self.grid[2,8] = 4
                #Couch
                self.grid[6:8,2] = 5
                self.grid[7,3] = 5
                #Chairs
                self.grid[3,3] = 6
                self.grid[6,5] = 6
            else:
                self._createObj()
        else:
            self.grid[self.grid == -1] = 0
            self.grid[self.grid == 1] = 0

        if self.randomStart:
            free = np.argwhere(self.grid == 0)
            y, x = free[self.rng.integers(len(free))]
        else:
            y, x = 1, 1

        self.grid[y, x] = -1
        self.roombaPosition = (x, y)
        self._markCleared()
        if np.sum(self.grid == 0) <= 20:
            self._createGrid()
        return

    @staticmethod
    def _rotate(shape, turns):
        rotated = list(shape)
        for _ in range(turns):
            rotated = [(-y, x) for x, y in rotated]

        minX = min(x for x, _ in rotated)
        minY = min(y for _, y in rotated)
        return tuple(sorted((x - minX, y - minY) for x, y in rotated))

    def _possiblePos(self, shape):
        placements = set()
        reservedStart = (1, 1) if not self.randomStart else None

        for turns in range(4):
            rotatedShape = self._rotate(shape, turns)
            maxX = max(x for x, _ in rotatedShape)
            maxY = max(y for _, y in rotatedShape)

            for anchorY in range(1, self.height - 1 - maxY):
                for anchorX in range(1, self.width - 1 - maxX):
                    cells = tuple(sorted((anchorX + dx, anchorY + dy)for dx, dy in rotatedShape))

                    if reservedStart is not None and reservedStart in cells:
                        continue

                    placements.add(cells)

        placements = sorted(placements)
        self.rng.shuffle(placements)
        return placements

    def _createObj(self):
        shapes = {
            3: ((0, 0), (2, 0), (0, 2), (2, 2)), #table
            4: ((0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (3, 1)), #sofa
            5: ((0, 0), (0, 1), (1, 1)), #couch
            6: ((0, 0),), #chair
        }

        objects = [
            (4, shapes[4]),
            (3, shapes[3]),
            (5, shapes[5]),
            (6, shapes[6]),
            (6, shapes[6]),
        ]
        objects.sort(key=lambda item: len(item[1]), reverse=True)

        candidates = [self._possiblePos(shape) for _, shape in objects]
        if any(len(options) == 0 for options in candidates):
            raise ValueError(
                f"Grid size {self.width}x{self.height} is too small for the furniture"
            )

        def search(index, occupied):
            if index == len(objects):
                return []

            objectType, _ = objects[index]
            for cells in candidates[index]:
                cellSet = set(cells)
                if occupied.isdisjoint(cellSet):
                    remainder = search(index + 1, occupied | cellSet)
                    if remainder is not None:
                        return [(objectType, cells)] + remainder
            return None

        placements = search(0, set())
        if placements is None:
            raise ValueError(
                f"Could not fit all furniture in a {self.width}x{self.height} grid. "
                "Use a larger grid size."
            )

        for objectType, cells in placements:
            for x, y in cells:
                self.grid[y, x] = objectType

    def _markCleared(self):
        #Floodfill to find all inaccessable tiles
        startX, startY = self.roombaPosition
        reachable = np.zeros((self.height, self.width), dtype=bool)
        reachable[startY, startX] = True

        queue = deque([(startX, startY)])
        directions = ((0, -1), (1, 0), (0, 1), (-1, 0))

        while queue:
            x, y = queue.popleft()

            for dx, dy in directions:
                nextX = x + dx
                nextY = y + dy

                if not (0 <= nextX < self.width and 0 <= nextY < self.height):
                    continue

                if reachable[nextY, nextX]:
                    continue

                if self.grid[nextY, nextX] in (0, 1, -1):
                    reachable[nextY, nextX] = True
                    queue.append((nextX, nextY))

        inaccessible = (self.grid == 0) & ~reachable
        self.grid[inaccessible] = 1

        return

    #Chatgpt helped with coding the render part
    def render(self):
        import pygame

        #Create window or array
        cell_size = 50
        window_width = self.width * cell_size
        window_height = self.height * cell_size
        if self.window is None:
            pygame.init()

            if self.renderMode == "human":
                self.window = pygame.display.set_mode(
                    (window_width, window_height)
                )
                pygame.display.set_caption("Roomba Environment")

            else:
                self.window = pygame.Surface(
                    (window_width, window_height)
                )

            self.clock = pygame.time.Clock()

        self.drawPanel(self.window, "combined")
        if self.renderMode == "human":
            pygame.event.pump()
            pygame.display.flip()
            self.clock.tick(5)
            return None

        elif self.renderMode == "rgb_array":
            array = pygame.surfarray.array3d(self.window)
            # pygame uses (width, height, channels)
            # Gymnasium convention is (height, width, channels)
            return np.transpose(array, (1, 0, 2))

    def drawPanel(self, surface, mode, cellSize=50):
        import pygame
        for y in range(self.height):
            for x in range(self.width):
                rect = pygame.Rect(x*cellSize, y*cellSize, cellSize, cellSize)
                objectType = self.grid[y, x]

                # Cleared cell
                if objectType == 1:
                    color = (0, 128, 0) #green

                elif objectType == -1:
                    if mode in ("position", "combined"):
                        #Roomba
                        color = (128, 128, 128) #grey
                    else:
                        # Cleared cell (because the roomba is on top)
                        color = (0, 128, 0) #green

                # Wall
                elif objectType == 2:
                    color = (0, 0, 0) #black

                elif mode in ("blocks", "combined"):
                    # Table
                    if objectType == 3:
                        color = (101, 67, 33) #dark brown
                    
                    # Sofa
                    elif objectType == 4:
                        color = (0, 0, 128) #blue
                    
                    # Couch
                    elif objectType == 5:
                        color = (173, 216, 230) #light blue
                    
                    # Chair
                    elif objectType == 6:
                        color = (150, 75, 0) #brown

                    # Empty cell
                    else:
                        color = (128,0,0) #red

                elif mode in ("explored"):
                    if objectType in (3, 4, 5, 6):
                        color = (0, 128, 0) #green

                    # Empty cell
                    else:
                        color = (128,0,0) #red         

                # Empty cell
                else:
                    color = (128,0,0) #red
        
                pygame.draw.rect(surface, color, rect)
                pygame.draw.rect(surface, (180, 180, 180), rect, width=1)

        #draw roomba again as circle
        if mode in ("position", "combined"):
            x, y = self.roombaPosition
            center = (x*cellSize + cellSize//2, y * cellSize + cellSize//2)
            radius = cellSize//3
            pygame.draw.circle(surface, (50, 100, 220), center, radius)

    def close(self):
        #Close rendering window
        if self.window is not None:
            import pygame

            pygame.display.quit()
            pygame.quit()

            self.window = None
            self.clock = None

#A-B-C-D Active inference algorithm
#Based on the book Fundamentals of active inference
#Uses a factorised binary map for its beliefs
class ActiveAgent:
    def __init__(self, envVariables, initialObstacleProbability=0.2, horizon=3, temperature=4.0, preference=0.9, policyDiscount=1.0, goalWeight = 1, mapChangePrior = 0.1, seed=None):

        self.rng = np.random.default_rng(seed) #Used for picking random actions
        #print(np.random.get_state())

        #Hyper parameters for the agent
        self.initialObstacleProbability = initialObstacleProbability #What is the initial chance of blocks, slightly useless
        self.horizon = horizon #How many moves ahead should the agent look
        self.temperature = temperature #How much should lower EFE actions be prioritized if not deterministic
        self.preference = preference #What is the preference for not colliding ###Denne her er dårlig obv og skal måske ændres?
        self.policyDiscount = policyDiscount #Discount to future policies
        self.goalWeight = goalWeight #For hierarchical model
        self.mapChangePrior = mapChangePrior #Prior for chance that map changed
    
        ###Lav nogle input checks her

        #Get variables from the environment
        self.width, self.height, self.observationMode, self.noiseLevel = envVariables
        #Currently the agent only works for observationMode "binary"
        if self.observationMode != "binary":
            raise ValueError("Need ObservationMode to be \"binary \"")

        #Create possible positions
        self.positions = [(x,y) for y in range(1, self.height - 1) for x in range(1, self.width - 1)]
        self.positionIndex = {p: i for i, p in enumerate(self.positions)} #Faster lookup for positions
        self.numCells = len(self.positions)

        #Create possible actions
        self.actions = [(0,-1), (1,0), (0,1), (-1,0)] #up, right, down, left
        self.numActions = len(self.actions)

        #Create array where, given current position and planned action, outputs endpoint
        self.actionOutcome = np.full((self.numCells, self.numActions), -1, dtype=np.int32)
        for i, (x, y) in enumerate(self.positions):
            for j, (dx, dy) in enumerate(self.actions):
                target = (x + dx, y + dy)
                if target in self.positionIndex:
                    self.actionOutcome[i, j] = self.positionIndex[target]

        #C model, prefers to visit all cells with self.preference weight
        self.C = np.full(self.numCells, self.preference, dtype=np.float64)

    def resetEpisode(self, fullReset=False, randomStart=True):
        #Call after environment reset
        #Gives starting B model from D model (not saved explicit)

        if not fullReset and self._hasMapMemory and hasattr(self, "blockBelief"):
            previousMap = self.blockBelief.copy()

            changedMap = np.full(self.numCells, self.initialObstacleProbability, dtype=np.float64)

            self._mapHypothesisWeights = np.array([1.0 - self.mapChangePrior, self.mapChangePrior])
            self._hypothesisBlockBeliefs = np.stack([previousMap, changedMap])
            self.blockBelief = (self._mapHypothesisWeights @ self._hypothesisBlockBeliefs)
        else:
            self.blockBelief = np.full(self.numCells, self.initialObstacleProbability, dtype=np.float64)
            self._mapHypothesisWeights = np.array([1.0, 0.0])
            self._hypothesisBlockBeliefs = np.stack([self.blockBelief.copy(), self.blockBelief.copy()])

        if randomStart == True:
            #Changes position prior to be weighted towards cells the agent think is free based on earlier environments
            startWeights = np.clip(1.0 - self.blockBelief, 1e-9, 1.0)
            self.positionBelief = startWeights / startWeights.sum()
        else:
            self.positionBelief = np.zeros_like(self.blockBelief, dtype=np.float64)
            self.positionBelief[0] = 1.0
            self._hypothesisBlockBeliefs[:, self.positionIndex[(1,1)]] = 0.0
            self.blockBelief = (self._mapHypothesisWeights @ self._hypothesisBlockBeliefs)

        if self.positionBelief.max() > 1.0:
            raise ValueError("Position belief > 1 after reseting episode")

        self.exploredBelief = self.positionBelief.copy()

        self._hypothesisPositionBeliefs = np.stack([self.positionBelief.copy(), self.positionBelief.copy()])
        self._hypothesisExploredBeliefs = np.stack([self.exploredBelief.copy(), self.exploredBelief.copy()])
        self._hasMapMemory = True

    def _collisionProbabilities(self, blockBelief, action):
        #Calculates P(collision| position, action, map belief)
        targets = self.actionOutcome[:, action]
        collisionProb = np.ones(self.numCells, dtype=np.float64)
        valid = targets >= 0
        collisionProb[valid] = blockBelief[targets[valid]]
        if collisionProb.max() > 1.0:
            raise ValueError("Collision prob > 1 in collisionprobabilities")
        if collisionProb.min() < 0.0:
            raise ValueError("collision prob < 0 in collisionprobabilities")
        return collisionProb

    def _observationProbabilities(self, probCol):
        #A model: P(observation| map belief, position belief, action)
        probColObs = probCol * (1.0 - self.noiseLevel) + (1.0 - probCol) * self.noiseLevel
        prob = np.array([1.0 - probColObs, probColObs], dtype=np.float64)
        tol = 1e-14
        prob[prob < tol] = 0.0
        prob[prob > 1 - tol] = 1.0
        prob = prob/prob.sum()
        return prob

    def _predictPosFromObs(self, positionBelief, collisionProb, action, observation):
        #Calculates the updated beliefs after action and observation
        if observation == 1:
            likelihoodCol = 1.0 - self.noiseLevel
            likelihoodMove = self.noiseLevel
        elif observation == 0:
            likelihoodCol = self.noiseLevel
            likelihoodMove = 1.0 - self.noiseLevel

        #Update position belief
        nextPos = np.zeros(self.numCells, dtype=np.float64)
        for source in range(self.numCells):
            weight = positionBelief[source]
            if weight == 0.0:
                continue
            probBlock = collisionProb[source]
            target = self.actionOutcome[source, action]

            nextPos[source] += weight * probBlock * likelihoodCol
            if target >= 0:
                nextPos[target] += weight * (1 - probBlock) * likelihoodMove

        total = nextPos.sum()
        if not np.isfinite(total) or total <= 1e-15:
            raise RuntimeError(
                "Impossible observation under the current model. "
                f"Action={action}, observation={observation}, "
                f"position={np.argmax(positionBelief)}, "
                f"collisionProb={collisionProb}"
            )

        # if nextPos.sum() == 0:
        #     self.blockBelief *= 0.7
        #     weight = np.clip(1.0 - self.blockBelief, 1e-9, 1.0)
        #     nextPos = weight / weight.sum()
        # else:
        #     nextPos = nextPos / nextPos.sum()
        return nextPos / total

    def _inferObservation(self, positionBelief, blockBelief, exploredBelief, action, observation):
        #Calculates the updated beliefs after action and observation

        collisionProb = self._collisionProbabilities(blockBelief, action)
        if observation == 1:
            likelihoodCol = 1.0 - self.noiseLevel
            likelihoodMove = self.noiseLevel
        else:
            likelihoodCol = self.noiseLevel
            likelihoodMove = 1.0 - self.noiseLevel

        #Calculate the probability, given current beliefs, that the observation is true
        likelihoodTruth = collisionProb * likelihoodCol + (1 - collisionProb) * likelihoodMove #Given position, how much do we believe the observation

        #Update explored belief
        ### check igen
        sourcePosterior = positionBelief * likelihoodTruth
        if not sourcePosterior.sum() == 0:
            sourcePosterior = sourcePosterior / sourcePosterior.sum()
            targetProb = np.zeros(self.numCells, dtype=np.float64)
            targets = self.actionOutcome[:,action]
            valid = targets >= 0
            np.add.at(targetProb, targets[valid], sourcePosterior[valid])
            nextExplore = 1 - (1 - exploredBelief) * (1 - targetProb)
        else: 
            nextExplore = exploredBelief

        nextPos = self._predictPosFromObs(positionBelief, collisionProb, action, observation)

        #Update map belief
        probTruth = positionBelief @ likelihoodTruth
        probTruth = np.clip(probTruth, 1e-15, 1) #The prob sometimes becomes 1.0000000000000002 due error in the normalisation of the position belief

        ###Skal lige checke denne her igen
        nextMap = blockBelief.copy()
        for cell in range(self.numCells):
            source = self.actionOutcome[cell, action-2] #Equivalent to actionIncome[cell, action] deprecated
            if source < 0: #it is a wall
                continue

            likelihoodSource = likelihoodTruth[source]
            posEvidence = probTruth - positionBelief[source] * likelihoodSource
            mapBelief = blockBelief[cell] * (posEvidence + positionBelief[source] * likelihoodCol)
            nextMap[cell] = np.clip(mapBelief / probTruth, 0.0, 1.0)

        # if nextPos.max() > 1.0:
        #     raise ValueError("nextPos in inferobs is > 1")
        # if nextMap.max() > 1.0:
        #     raise ValueError("nextMap in inferobs is > 1")
        # if nextPos.min() < 0.0:
        #     raise ValueError("nextPos in inferobs is < 0")
        # if nextPos.min() < 0.0:
        #     raise ValueError("nextMap in inferobs is > 1")

        # if test:
        #     print("hej")

        if np.isnan(nextPos).any():
            breakpoint()
        if np.isnan(nextMap).any():
            breakpoint()
        if np.isnan(nextExplore).any():
            breakpoint()

        return nextPos, nextMap, nextExplore

    def update(self, action, observation):
        #Updates the agent
        priorWeights = self._mapHypothesisWeights.copy()
        likelihoods = np.zeros(2, dtype=np.float64)
        branchUpdates = [None, None]

        for h in range(2):
            if priorWeights[h] <= 0.0:
                continue

            positionBelief = self._hypothesisPositionBeliefs[h]
            blockBelief = self._hypothesisBlockBeliefs[h]
            exploredBelief = self._hypothesisExploredBeliefs[h]

            collisionProb = self._collisionProbabilities(blockBelief, action)
            probCol = positionBelief @ collisionProb
            probCol = np.clip(probCol, 0.0, 1.0)

            probObs = self._observationProbabilities(probCol)
            likelihoods[h] = probObs[observation]

            if likelihoods[h] <= 0.0:
                continue

            # Update beliefs conditional on this hypothesis.
            branchUpdates[h] = self._inferObservation(positionBelief, blockBelief, exploredBelief, action, observation)

        unnormalizedWeights = priorWeights * likelihoods
        evidence = unnormalizedWeights.sum()

        if not np.isfinite(evidence) or evidence <= 0.0:
            raise RuntimeError(
                "Observation impossible under all map hypotheses."
            )

        posteriorWeights = unnormalizedWeights / evidence

        # Store the updated conditional beliefs.
        for h in range(2):
            if branchUpdates[h] is None:
                continue
            nextPos, nextMap, nextExplore = branchUpdates[h]

            self._hypothesisPositionBeliefs[h] = nextPos
            self._hypothesisBlockBeliefs[h] = nextMap
            self._hypothesisExploredBeliefs[h] = nextExplore

        self._mapHypothesisWeights = posteriorWeights

        self.positionBelief = (posteriorWeights @ self._hypothesisPositionBeliefs)
        self.blockBelief = (posteriorWeights @ self._hypothesisBlockBeliefs)
        self.exploredBelief = (posteriorWeights @ self._hypothesisExploredBeliefs)
        #self.positionBelief, self.blockBelief, self.exploredBelief = self._inferObservation(self.positionBelief, self.blockBelief, self.exploredBelief, action, observation) #Old 1 liner update

    @staticmethod
    def _binaryEntropy(probability):
        if probability <= 0.0 or probability >= 1.0:
            return 0.0
        return -probability * np.log(probability) - (1.0 - probability) * np.log(1.0 - probability)

    @staticmethod
    def _klDivergence(p, q):
        mask = p > 0
        return np.sum(p[mask] * (np.log(p[mask]) - np.log(q[mask])))
    
    def _node(self, positionBelief, blockBelief, exploredBelief):
        return {"pb": positionBelief, "bb": blockBelief, "eb": exploredBelief, "cache": {}}

    def _getPolicyStep(self, node, action, depth, horizon, goalPref):
        if action in node["cache"]:
            return node["cache"][action]

        positionBelief = node["pb"]
        blockBelief = node["bb"]
        exploredBelief = node["eb"]

        immediateEFE, probObs = self._oneStepEFE(positionBelief, blockBelief, exploredBelief, action, goalPref)
        nextNodes = {}

        if depth < horizon - 1:
            for obs in (0,1):
                if probObs[obs] <= 0.0:
                    continue
                nextPos, nextMap, nextExp = self._inferObservation(positionBelief, blockBelief, exploredBelief, action, obs)
                if not np.all(np.isfinite(nextPos)):
                    raise ValueError(f"Invalid position belief for observation {obs}")
                if nextPos.sum() <= 0.0:
                    raise ValueError(
                    f"Observation {obs} has probability "
                    f"{probObs[obs]}, but nextPos is zero. "
                    "Check observation and transition probabilities."
                    )
                nextNodes[obs] = self._node(nextPos, nextMap, nextExp)

        result = (immediateEFE, probObs, nextNodes)
        node["cache"][action] = result
        return result
    
    def _oneStepEFE(self, positionBelief, blockBelief, exploredBelief, action, goalPref):
        collisionProb = self._collisionProbabilities(blockBelief, action)
        probCol = positionBelief @ collisionProb
        probCol = np.clip(probCol, 0, 1) #The prob sometimes becomes 1.0000000000000002 due error in the normalisation of the position belief
        probObs = self._observationProbabilities(probCol)

        ###Kig lige på risk igen
        ##Kl divergence risk
        ##risk = np.sum(exploredBelief * np.log(exploredBelief / self.C) + (1 - exploredBelief) * np.log((1 - exploredBelief)/(1 - self.C)))

        ##expected negative log preference risk
        risk = -np.sum(exploredBelief * np.log(self.C) + (1 - exploredBelief) * np.log1p(-self.C))
        information = self._binaryEntropy(probObs[1]) #- self._binaryEntropy(self.noiseLevel) This is a constant and since all policies are equally long we can cut it out

        if goalPref is not None:
            goalRisk = 0.0
            for observation in (0, 1):
                observationProb = probObs[observation]
                if observationProb <= 0.0:
                    continue
                nextPos = self._predictPosFromObs(positionBelief, collisionProb, action, observation)
                goalRisk += observationProb * self._klDivergence(nextPos, goalPref)
            risk += self.goalWeight * goalRisk

        if information < 0.0:
            print(f"Negative information {information}")
            information = 0.0

        EFE = risk - information ###Måske tilføj mere vægt til information
        return EFE, probObs

    def _evaluatePolicy(self, policy, node, goalPref, depth=0):
        #Recursive function for evaluating policy

        action = policy[depth]
        immediateEFE, probObs, nextNodes = self._getPolicyStep(node, action, depth, len(policy), goalPref)
        if depth >= len(policy) - 1:
            return immediateEFE
        
        expectedEFE = 0.0
        for obs in (0,1): #act like we have seen observation (no collision) and then after act like we have seen observation collision
            prob = probObs[obs]
            if prob <= 0.0:
                continue
            next = nextNodes[obs]
            futureEFE = self._evaluatePolicy(policy, next, goalPref, depth + 1)
            expectedEFE += prob * futureEFE

        EFE = immediateEFE + self.policyDiscount * expectedEFE
        if EFE == float("inf"):
            return 1000
        else:
            return EFE

    def chooseAction(self, deterministic = False, goalPref = None):
        #Chose action based on horizon 
        rootNode = self._node(self.positionBelief, self.blockBelief, self.exploredBelief)

        ###Vil gerne lave en mere sofistikeret valg af action, så horizon kan være større
        policies = list(product(range(self.numActions), repeat=self.horizon))
        EFE = np.array([self._evaluatePolicy(policy, rootNode, goalPref) for policy in policies], dtype=np.float64)


        if deterministic:
            policyIndex = np.argmin(EFE)
            policyProbs = np.zeros(len(policies), dtype=np.float64)
            policyProbs[policyIndex] = 1.0
        else:
            shiftedWeights = -self.temperature * (EFE - EFE.min())
            weights = np.exp(shiftedWeights)
            policyProbs = weights / weights.sum()
            policyIndex = self.rng.choice(len(policies), p=policyProbs)

        action = policies[policyIndex][0]

        #For debugging
        firstActions = np.array([policy[0] for policy in policies])
        actionProbabilities = np.bincount(firstActions, weights=policyProbs, minlength=self.numActions)
        print("Action probabilities:", actionProbabilities)
        print(f"EFE range: {EFE.min():.8f} - {EFE.max():.8f}")
        return action

    #Chatgpt helped with coding the render part
    def drawBeliefPanel(self, surface, cellSize=50, mode="position", blockThreshold=0.8, posThreshold=0.5):
        import pygame

        if mode not in {"position", "blocks", "explored", "combined"}:
            raise ValueError("mode in drawBeliefPanel must be 'position', 'blocks' or 'combined'")

        def blend(a, b, amount):
            return tuple(int(a * (1.0 - amount) + b * amount) for a, b in zip(a, b))

        red = (128,0,0)
        black = (0,0,0)
        blue = (50, 100, 220)
        green = (0, 128, 0)
        for y in range(self.height):
            for x in range(self.width):
                rect = pygame.Rect(x*cellSize, y*cellSize, cellSize, cellSize)
                idx = self.positionIndex.get((x,y))

                #Wall
                if idx is None:
                    color = black

                elif mode == "blocks":
                    #The more black the higher prob
                    probBlock = self.blockBelief[idx]
                    color = blend(red, black, probBlock)

                elif mode == "combined":
                    probBlock = self.blockBelief[idx]
                    #shows blocks if they are above 80% prob
                    if probBlock >= blockThreshold:
                        color = black
                    else:
                        color = red

                elif mode == "explored":
                    probExplore = self.exploredBelief[idx]
                    color = blend(red, green, probExplore)

                else: #position
                    probPos = self.positionBelief[idx]
                    color = blend(red, blue, probPos)

                pygame.draw.rect(surface, color, rect)
                pygame.draw.rect(surface, (180, 180, 180), rect, width=1)

                #Shows where it thinks there is a high likelihood the agent is
                if idx is not None and mode == "combined":
                    probPos = self.positionBelief[idx]
                    if probPos >= posThreshold:
                        center = (x*cellSize + cellSize//2, y * cellSize + cellSize//2)
                        radius = cellSize//3
                        pygame.draw.circle(surface, (50, 100, 220), center, radius)

#Uses a hierarchical active implementation from Çatal et al. 2021
class HierActiveAgent(ActiveAgent):
    def __init__(self, envVariables, initialObstacleProbability=0.2, horizon=3, temperature=4.0, preference=0.9, policyDiscount=1.0, goalWeight = 1, seed=None, 
                 cellsPerRegion = 2, revisitFloor = 0.05, targetDoneThreshold=0.15):
        super().__init__(
            envVariables=envVariables, 
            initialObstacleProbability=initialObstacleProbability,
            horizon=horizon, 
            temperature=temperature,
            preference=preference,
            policyDiscount=policyDiscount,
            seed=seed,
            goalWeight=goalWeight,
        )

        self.cellsPerRegion = cellsPerRegion #Number of grid cells per region (in 1 dimension)
        self.revisitFloor = revisitFloor #How much the algorithm likes to revisit the floors
        self.targetDoneThreshold = targetDoneThreshold #When the algorithm thinks an area is done

        self.cellPositions = np.asarray(self.positions, dtype=np.int32)
        self.highLevelTarget = None
        self.lastHierarchyInfo = {} ### Dræb dette efter debugging
        self.lastFineDistances = None ###Debugging

        self._buildGraph()


    def _buildGraph(self):
        self.numRegionCols = (self.width + self.cellsPerRegion - 3) // self.cellsPerRegion
        self.numRegionRows = (self.height + self.cellsPerRegion - 3) // self.cellsPerRegion
        self.numRegions = self.numRegionCols * self.numRegionRows
        self.regionCoords = [(rx, ry) for ry in range(self.numRegionRows) for rx in range(self.numRegionCols)]

        #These 2 kinda do the same
        self.cellRegion = np.zeros(self.numCells, dtype=np.int32)
        self.cellsInRegion = [[] for _ in range(self.numRegions)]

        for cell, (x, y) in enumerate(self.positions):
            rx = (x - 1) // self.cellsPerRegion
            ry = (y - 1) // self.cellsPerRegion
            region = ry * self.numRegionCols + rx
            self.cellRegion[cell] = region
            self.cellsInRegion[region].append(cell)

        # Find all fine-grid cell pairs that cross from one region into another.
        crossingPairs = {}
        for cell in range(self.numCells):
            sourceRegion = self.cellRegion[cell]
            for action in range(self.numActions):
                target = self.actionOutcome[cell, action]
                if target < 0:
                    continue
                targetRegion = self.cellRegion[target]
                if sourceRegion == targetRegion:
                    continue

                edge = tuple(sorted((sourceRegion, targetRegion)))
                if sourceRegion < targetRegion:
                    pair = (cell, target)
                else:
                    pair = (target, cell)
                crossingPairs.setdefault(edge, set()).add(pair)

        self.regionEdges = {}
        self.regionNeighbors = [[] for _ in range(self.numRegions)]
        for (regionA, regionB), pairs in crossingPairs.items():
            orderedPairs = sorted(pairs)
            sideA = np.asarray([p[0] for p in orderedPairs], dtype=np.int32)
            sideB = np.asarray([p[1] for p in orderedPairs], dtype=np.int32)
            self.regionEdges[(regionA, regionB)] = (sideA, sideB)
            self.regionNeighbors[regionA].append(regionB)
            self.regionNeighbors[regionB].append(regionA)

        for neighbors in self.regionNeighbors:
            neighbors.sort()

    def resetEpisode(self, fullReset = False, randomStart = True):
        super().resetEpisode(fullReset=fullReset, randomStart=randomStart)
        self.highLevelTarget = None
        self.lastHierarchyInfo = {}

    def _findReachableCells(self, blockBelief, positionBelief):
        startCell = np.argmax(positionBelief)
        traversable = blockBelief < 0.9 #obstacleThreshold
        reachable = np.zeros(self.numCells, dtype=bool)
        reachable[startCell] = True
        queue = [startCell]

        head = 0
        while head < len(queue):
            source = queue[head]
            head += 1
            for target in self.actionOutcome[source]:
                if target < 0 or reachable[target] or not traversable[target]:
                    continue
                reachable[target] = True
                queue.append(target)

        return reachable

    def _weightedRegionGraph(self, blockBelief, reachable):
        adjacency = [[] for _ in range(self.numRegions)]
        edgeStats = {}
        traversable = blockBelief < 0.9 #obstacleThreshold

        for edge, (sideA, sideB) in self.regionEdges.items():
            viablePairs = traversable[sideA] & traversable[sideB]
            if reachable is not None:
                viablePairs &= reachable[sideA] & reachable[sideB]

            if not np.any(viablePairs):
                continue

            viableA = sideA[viablePairs]
            viableB = sideB[viablePairs]
            freePairProbability = ((1.0 - blockBelief[viableA]) * (1.0 - blockBelief[viableB]))

            # Boundary cell pairs are disjoint for axis-aligned rectangular regions, so the factorised map gives this crossing approximation.
            crossingProbability = 1.0 - (np.prod(1.0 - freePairProbability))
            crossingProbability = np.clip(crossingProbability, 0.0, 1.0)

            if crossingProbability <= 0.0:
                continue

            edgeCost = 1.0 - np.log(max(crossingProbability, 1e-12))
            ambiguity = self._binaryEntropy(crossingProbability)

            a, b = edge
            adjacency[a].append((b, edgeCost))
            adjacency[b].append((a, edgeCost))
            edgeStats[edge] = {
                "crossingProbability": crossingProbability,
                "cost": edgeCost,
                "ambiguity": ambiguity,
                "viableBoundaryPairs": np.count_nonzero(viablePairs),
            }

        return adjacency, edgeStats

    @staticmethod
    def _dijkstra(starts, adjacency):
        distances = np.full( len(adjacency), np.inf, dtype=np.float64)
        previous = np.full(len(adjacency), -1, dtype=np.int32)

        if np.isscalar(starts):
            starts = [int(starts)]

        queue = []
        for start in starts:
            if distances[start] > 0.0:
                distances[start] = 0.0
                heapq.heappush(queue, (0.0, start))

        while queue:
            distance, node = heapq.heappop(queue)
            if distance > distances[node]:
                continue
            for neighbor, edgeCost in adjacency[node]:
                candidate = distance + edgeCost
                if candidate < distances[neighbor]:
                    distances[neighbor] = candidate
                    previous[neighbor] = node
                    heapq.heappush(queue, (candidate, neighbor))

        return distances, previous

    @staticmethod
    def _reconstructPath(previous, start, goal):
        if start == goal:
            return [start]
        if previous[goal] < 0:
            return []

        path = [goal]
        current = goal
        while current != start:
            current = previous[current]
            if current < 0:
                return []
            path.append(current)
        path.reverse()
        return path

    def fineGridDistancesToRegion(self, goalCells, blockBelief, exploredBelief, reachable, riskWeight=1.0):
        traversable = blockBelief < 0.9

        if reachable is not None:
            traversable &= reachable

        startCell = np.argmax(self.positionBelief)
        traversable[startCell] = True

        goalCells = np.asarray(goalCells, dtype=np.int32)
        unexploredMass = ((1.0 - blockBelief[goalCells]) * (1.0 - exploredBelief[goalCells]))
        goalSeeds = goalCells[traversable[goalCells] & (unexploredMass > 1e-6)]

        distances = np.full(self.numCells, np.inf, dtype=np.float64)

        if goalSeeds.size == 0:
            return distances

        freeProbability = np.clip(1.0 - blockBelief, 1e-12, 1.0)
        enterCost = (1.0 + riskWeight * (-np.log(freeProbability)))

        reverseAdjacency = [[] for _ in range(self.numCells)]
        for source in range(self.numCells):
            if not traversable[source]:
                continue
            for action in range(self.numActions):
                target = self.actionOutcome[source, action]
                if target < 0 or not traversable[target]:
                    continue
                reverseAdjacency[target].append((source, enterCost[target]))

        distances, _ = self._dijkstra(goalSeeds, reverseAdjacency)
        return distances

    def _makeGoalPreference(self, goalRegion, blockBelief, exploredBelief, reachable):
        goalCells = np.asarray(self.cellsInRegion[goalRegion], dtype=np.int32)

        # Manhattan distance
        #distances = np.abs(self.cellPositions[:, None, :] - goalCoords[None, :, :]).sum(axis=2).min(axis=1)

        # real dist
        distances = self.fineGridDistancesToRegion(goalCells, blockBelief, exploredBelief, reachable)

        freeProbability = np.clip(1.0 - blockBelief, 1e-6, 1.0)
        unexplored = 1.0 - exploredBelief
        revisitPreference = (self.revisitFloor + (1.0 - self.revisitFloor) * unexplored)

        logWeights = -distances + np.log(freeProbability) + np.log(revisitPreference)

        valid = np.isfinite(logWeights)

        if reachable is not None:
            valid &= reachable

        if not np.any(valid):
            raise RuntimeError(
                "Cannot construct hierarchical goal preference!\n"
                f"Short goal region: {goalRegion}\n"
                f"Goal cells: {goalCells}\n"
                f"Reachable goal cells: "
                f"{goalCells[reachable[goalCells]]}\n"
                f"Finite distances: {np.isfinite(distances).sum()}\n"
                f"NaN distances: {np.isnan(distances).sum()}\n"
                f"Revisit floor: {self.revisitFloor}"
            )
        maxLogWeight = np.max(logWeights[valid])

        weights = np.zeros(self.numCells, dtype=np.float64)

        weights[valid] = np.exp(
            logWeights[valid] - maxLogWeight
        )

        total = weights.sum()

        if not np.isfinite(total) or total <= 0.0:
            raise FloatingPointError("Invalid weights when constructing goal preference.")

        goalPreference = weights / total

        # Small probability floor to prevent infinite KL divergences.
        epsilon = 1e-12

        goalPreference = (goalPreference + epsilon) / (1.0 + epsilon * self.numCells)

        self.lastFineDistances = distances.copy() ###Debug

        return goalPreference

    def _planHighLevelGoal(self):
        regionBelief = np.bincount(self.cellRegion, weights=self.positionBelief, minlength=self.numRegions).astype(np.float64)
        regionBelief /= max(regionBelief.sum(), 1e-15)
        startRegion = self.cellRegion[np.argmax(self.positionBelief)]

        freeUnexplored = (1.0 - self.blockBelief) * (1.0 - self.exploredBelief)
        reachableMask = self._findReachableCells(self.blockBelief, self.positionBelief)
        reachableUnexplored = freeUnexplored * reachableMask
        unreachableUnexplored = freeUnexplored * (~reachableMask) ###dræb
        
        remainingMass = np.bincount(self.cellRegion, weights=reachableUnexplored, minlength=self.numRegions).astype(np.float64)
        unreachableMass = np.bincount(self.cellRegion, weights=unreachableUnexplored, minlength=self.numRegions).astype(np.float64) ###dræb
        totalRemaining = remainingMass.sum()

        if totalRemaining <= self.targetDoneThreshold:
            self.highLevelTarget = None
            self.lastHierarchyInfo = {
                "startRegion": startRegion,
                "goalRegion": None,
                "shortGoalRegion": None,
                "path": [],
                "regionBelief": regionBelief.copy(),
                "remainingUnexplored": remainingMass.copy(),
                "unreachableUnexplored": unreachableMass.copy(),
                "reachableMask": reachableMask.copy(),
                "goalScores": np.full(self.numRegions, np.inf),
                "edgeStats": {},
            }
            return None

        adjacency, edgeStats = self._weightedRegionGraph(self.blockBelief, reachable=reachableMask)

        # Build all-pairs shortest routes on the small coarse graph. The route ambiguity is the accumulated entropy of the uncertain boundary links.
        distanceMatrix = np.full((self.numRegions, self.numRegions), np.inf, dtype=np.float64)
        ambiguityMatrix = np.full_like(distanceMatrix, np.inf) 
        paths = [[[] for _ in range(self.numRegions)] for _ in range(self.numRegions)]

        for start in range(self.numRegions):
            distances, previous = self._dijkstra(start, adjacency)
            distanceMatrix[start] = distances
            for goal in range(self.numRegions):
                path = self._reconstructPath(previous, start, goal)
                paths[start][goal] = path
                if not path:
                    continue
                ambiguity = 0.0
                for a, b in zip(path[:-1], path[1:]):
                    edge = tuple(sorted((a, b)))
                    ambiguity += edgeStats[edge]["ambiguity"]
                ambiguityMatrix[start, goal] = ambiguity

        goalScores = np.full(self.numRegions, np.inf, dtype=np.float64)
        for goal in range(self.numRegions):
            if remainingMass[goal] <= self.targetDoneThreshold:
                continue

            # The high-level location preference is proportional to the expected number of free, unexplored fine cells in each region.
            preferredLocationProbability = (remainingMass[goal] + 1e-9) / (totalRemaining + self.numRegions * 1e-9)
            goalRisk = -np.log(preferredLocationProbability)

            routeCost = distanceMatrix[startRegion, goal]
            routeAmbiguity = ambiguityMatrix[startRegion, goal]
            if not np.isfinite(routeCost) or not np.isfinite(routeAmbiguity):
                continue

            goalScores[goal] = goalRisk + 0.5 * routeCost + 0.25 * routeAmbiguity

        finiteGoals = np.flatnonzero(np.isfinite(goalScores))
        if finiteGoals.size == 0:
            self.highLevelTarget = None
            self.lastHierarchyInfo = {
                "startRegion": startRegion,
                "goalRegion": None,
                "shortGoalRegion": None,
                "path": [],
                "regionBelief": regionBelief.copy(),
                "remainingUnexplored": remainingMass.copy(),
                "unreachableUnexplored": unreachableMass.copy(),
                "reachableMask": reachableMask.copy(),
                "goalScores": goalScores.copy(),
                "edgeStats": edgeStats,
            }
            return None

        bestGoal = finiteGoals[np.argmin(goalScores[finiteGoals])]
        selectedGoal = bestGoal

        # Small hysteresis prevents the long-term destination from changing every primitive step because of tiny posterior fluctuations.
        if self.highLevelTarget is not None:
            oldGoal = self.highLevelTarget
            if (oldGoal < self.numRegions and np.isfinite(goalScores[oldGoal]) and goalScores[oldGoal] <= goalScores[bestGoal] + 0.25): #goalswitch
                selectedGoal = oldGoal

        path = paths[startRegion][selectedGoal]
        if not path:
            # The graph is normally connected by construction, but retain a safe fallback if a future change introduces disconnected nodes.
            shortGoalRegion = selectedGoal
            path = [startRegion, selectedGoal]
            self.highLevelTarget = None
            self.lastHierarchyInfo = {
                "startRegion": startRegion,
                "goalRegion": None,
                "shortGoalRegion": None,
                "path": [],
                "regionBelief": regionBelief.copy(),
                "remainingUnexplored": remainingMass.copy(),
                "unreachableUnexplored": unreachableMass.copy(),
                "reachableMask": reachableMask.copy(),
                "goalScores": goalScores.copy(),
                "edgeStats": edgeStats,
            }
        elif len(path) > 1:
            shortGoalRegion = path[1]
        else:
            shortGoalRegion = selectedGoal

        self.highLevelTarget = selectedGoal
        goalPreference = self._makeGoalPreference(selectedGoal, self.blockBelief, self.exploredBelief, reachable=reachableMask)

        ###Debug shit
        self.lastHierarchyInfo["goalPreference"] = goalPreference.copy()
        print(
            f"Goal preference: "
            f"min={goalPreference.min():.8f}, "
            f"max={goalPreference.max():.8f}, "
            f"entropy={self._binaryEntropy(0) if False else -np.sum(goalPreference * np.log(goalPreference)):.4f}"
        )

        ###Debug shit
        self.lastHierarchyInfo = {
            "startRegion": startRegion,
            "goalRegion": selectedGoal,
            "shortGoalRegion": shortGoalRegion,
            "path": list(path),
            "regionBelief": regionBelief.copy(),
            "remainingUnexplored": remainingMass.copy(),
            "unreachableUnexplored": unreachableMass.copy(),
            "reachableMask": reachableMask.copy(),
            "goalScores": goalScores.copy(),
            "edgeStats": edgeStats,
            "goalPreference": goalPreference.copy(),
        }
        return goalPreference

    def chooseAction(self, deterministic = False):
        goalPref = self._planHighLevelGoal()
        return super().chooseAction(deterministic, goalPref)

    ###Dræb senere
    def getHierarchyInfo(self):
        """Return diagnostics useful for the Roomba visualizer/debugging."""
        info = dict(self.lastHierarchyInfo)
        for key in (
            "regionBelief",
            "remainingUnexplored",
            "unreachableUnexplored",
            "reachableMask",
            "goalScores",
            "goalPreference",
        ):
            if key in info and isinstance(info[key], np.ndarray):
                info[key] = info[key].copy()
        if "path" in info:
            info["path"] = list(info["path"])
        if "edgeStats" in info:
            info["edgeStats"] = {
                edge: values.copy() for edge, values in info["edgeStats"].items()
            }
        return info

show = "human"

randomStart = False
obstacleMode = "random"
episodesPerRandom = 1
filename = "gifs/roombaActiveInference.gif"
noiseLevel = 0
seed = 1

debug = True

env = RoombaEnv(randomStart=randomStart, obstacleMode=obstacleMode, episodesPerRandom=episodesPerRandom, renderMode=show, noiseLevel=noiseLevel, seed=seed)
envVariables = (env.width, env.height, env.observationMode, env.noiseLevel)

agent = HierActiveAgent(envVariables)

obs, info = env.reset()
agent.resetEpisode(fullReset=True, randomStart=randomStart)

steps = 0

while debug:

    # ---------------------------------------------------------
    # 1. Record the true starting position and choose an action
    # ---------------------------------------------------------

    truePositionBefore = tuple(env.roombaPosition)

    action = agent.chooseAction()

    actionName = ("up", "right", "down", "left")[action]

    # ---------------------------------------------------------
    # 2. Snapshot everything used to make this decision
    # ---------------------------------------------------------
    # These are all the beliefs and hierarchy values BEFORE
    # the environment executes the action.

    positionBefore = agent.positionBelief.copy()
    blockBefore = agent.blockBelief.copy()
    exploredBefore = agent.exploredBelief.copy()

    hierarchyBefore = agent.getHierarchyInfo()

    goalPreferenceBefore = hierarchyBefore.get("goalPreference")
    reachableBefore = hierarchyBefore.get("reachableMask")

    # lastFineDistances can retain old values if there is no
    # active hierarchical goal, so only use it when a goal
    # preference was actually generated.

    if (
        goalPreferenceBefore is not None
        and agent.lastFineDistances is not None
    ):
        distancesBefore = agent.lastFineDistances.copy()
    else:
        distancesBefore = None

    # ---------------------------------------------------------
    # 3. Determine the intended target and execute the action
    # ---------------------------------------------------------

    dx, dy = agent.actions[action]

    target = (
        truePositionBefore[0] + dx,
        truePositionBefore[1] + dy
    )

    targetObject = env.grid[target[1], target[0]]

    obs, reward, terminated, truncated, info = env.step(action)

    truePositionAfter = tuple(env.roombaPosition)

    # Update the agent using the observation.
    agent.update(action, obs)

    # ---------------------------------------------------------
    # 4. Snapshot the updated beliefs
    # ---------------------------------------------------------

    positionAfter = agent.positionBelief.copy()
    blockAfter = agent.blockBelief.copy()
    exploredAfter = agent.exploredBelief.copy()

    # ---------------------------------------------------------
    # 5. Find the most likely positions before and after
    # ---------------------------------------------------------

    topBeforeIndices = np.argsort(positionBefore)[-5:][::-1]
    topAfterIndices = np.argsort(positionAfter)[-5:][::-1]

    topBeliefsBefore = [
        (
            agent.positions[int(i)],
            round(float(positionBefore[i]), 3),
            round(float(blockBefore[i]), 3),
            round(float(exploredBefore[i]), 3)
        )
        for i in topBeforeIndices
    ]

    topBeliefsAfter = [
        (
            agent.positions[int(i)],
            round(float(positionAfter[i]), 3),
            round(float(blockAfter[i]), 3),
            round(float(exploredAfter[i]), 3)
        )
        for i in topAfterIndices
    ]

    # ---------------------------------------------------------
    # 6. Print the general action information
    # ---------------------------------------------------------

    steps += 1

    print("\n" + "=" * 70)
    print(f"STEP: {steps}")
    print("=" * 70)

    print(f"True position before: {truePositionBefore}")
    print(f"Action: {action} ({actionName})")
    print(f"Target: {target}, object: {targetObject}")
    print(f"Observation: {obs}")
    print(f"True position after: {truePositionAfter}")

    print("\n--- Position and belief information ---")

    print("Top beliefs BEFORE action:")
    for belief in topBeliefsBefore:
        print(belief)

    print("\nTop beliefs AFTER action:")
    for belief in topBeliefsAfter:
        print(belief)

    # ---------------------------------------------------------
    # 7. Print the hierarchical planner's decision
    # ---------------------------------------------------------

    path = hierarchyBefore.get("path", [])
    goalRegion = hierarchyBefore.get("goalRegion")
    shortGoalRegion = hierarchyBefore.get("shortGoalRegion")
    remainingMass = hierarchyBefore.get("remainingUnexplored")

    print("\n--- Hierarchical planner ---")

    print(f"Goal region: {goalRegion}")
    print(f"Short goal region: {shortGoalRegion}")
    print(f"Path: {path}")

    if remainingMass is not None:
        print("\nRemaining unexplored mass along path:")

        for region in path:
            print(
                f"Region {region}: "
                f"{remainingMass[region]:.4f}"
            )

    # ---------------------------------------------------------
    # 8. Print the local neighbourhood BEFORE the action
    # ---------------------------------------------------------
    # IMPORTANT:
    # All values in this section come from the same planning
    # decision. They are NOT taken from the updated beliefs.

    print("\n--- Neighbour information BEFORE action ---")

    x, y = truePositionBefore

    print(f"Position: {(x, y)}")
    print(f"Short goal: {shortGoalRegion}")

    for neighbourAction, (ndx, ndy) in enumerate(agent.actions):

        neighbourPosition = (x + ndx, y + ndy)

        neighbourIndex = agent.positionIndex.get(neighbourPosition)

        if neighbourIndex is None:
            print(f"{neighbourPosition}: Wall")
            continue

        blockValue = blockBefore[neighbourIndex]
        exploredValue = exploredBefore[neighbourIndex]

        if reachableBefore is not None:
            reachableValue = reachableBefore[neighbourIndex]
        else:
            reachableValue = "N/A"

        if distancesBefore is not None:
            distanceValue = distancesBefore[neighbourIndex]
        else:
            distanceValue = "N/A"

        if goalPreferenceBefore is not None:
            goalValue = goalPreferenceBefore[neighbourIndex]
        else:
            goalValue = "N/A"

        if isinstance(distanceValue, (int, float, np.number)):
            distanceValue = f"{distanceValue:.3f}"

        if isinstance(goalValue, (int, float, np.number)):
            goalValue = f"{goalValue:.6f}"

        print(
            f"{neighbourPosition}: "
            f"Block={blockValue:.3f}, "
            f"Explored={exploredValue:.3f}, "
            f"Reachable={reachableValue}, "
            f"Distance={distanceValue}, "
            f"GoalPref={goalValue}"
        )

    # ---------------------------------------------------------
    # 9. Print the boundary information along the selected path
    # ---------------------------------------------------------
    # Instead of always inspecting the fixed edge (8, 9),
    # inspect the edges that the planner actually intends
    # to cross.

    print("\n--- Region boundary information along path ---")

    if len(path) > 1:

        for regionA, regionB in zip(path[:-1], path[1:]):

            edge = tuple(sorted((int(regionA), int(regionB))))

            boundary = agent.regionEdges.get(edge)

            if boundary is None:
                print(f"No boundary information for edge {edge}")
                continue

            sideA, sideB = boundary

            print(f"\nRegion boundary: {edge}")

            for cellA, cellB in zip(sideA, sideB):

                cellA = int(cellA)
                cellB = int(cellB)

                print(
                    f"{agent.positions[cellA]} <-> "
                    f"{agent.positions[cellB]} | "
                    f"Block A={blockBefore[cellA]:.3f}, "
                    f"Block B={blockBefore[cellB]:.3f}, "
                    f"Reachable A={reachableBefore[cellA] if reachableBefore is not None else 'N/A'}, "
                    f"Reachable B={reachableBefore[cellB] if reachableBefore is not None else 'N/A'}"
                )

    else:
        print("No intermediate region boundaries.")

    # ---------------------------------------------------------
    # 10. Reset the environment and agent when the episode ends
    # ---------------------------------------------------------

    if terminated or truncated:

        print("\nEpisode finished. Resetting environment.")

        obs, info = env.reset()

        agent.resetEpisode(
            fullReset=False,
            randomStart=randomStart
        )

        steps = 0