import numpy as np
from itertools import product
import heapq

#A-B-C-D Active inference algorithm
#Based on the book Fundamentals of active inference
#Uses a factorised binary map for its beliefs
class ActiveAgent:
    def __init__(self, envVariables, initialObstacleProbability=0.2, horizon=3, temperature=4.0, preference=0.9, policyDiscount=1.0, goalWeight = 1, seed=None):

        self.rng = np.random.default_rng(seed) #Used for picking random actions
        #print(np.random.get_state())

        #Hyper parameters for the agent
        self.initialObstacleProbability = initialObstacleProbability #What is the initial chance of blocks, slightly useless
        self.horizon = horizon #How many moves ahead should the agent look
        self.temperature = temperature #How much should lower EFE actions be prioritized if not deterministic
        self.preference = preference #What is the preference for not colliding ###Denne her er dårlig obv og skal måske ændres?
        self.policyDiscount = policyDiscount #Discount to future policies
        self.goalWeight = goalWeight #For hierarchical model
    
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

        if fullReset:
            self.blockBelief = np.full(self.numCells, self.initialObstacleProbability, dtype=np.float64) #Initial block belief at creation of agent, uses obstacleProb hyperparameter

        ###Skal måske også resette noget af dens belief om blocke? 

        if randomStart == True:
            #Changes position prior to be weighted towards cells the agent think is free based on earlier environments
            startWeights = np.clip(1.0 - self.blockBelief, 1e-9, 1.0)
            self.positionBelief = startWeights / startWeights.sum()
        else:
            self.positionBelief = np.zeros_like(self.blockBelief, dtype=np.float64)
            self.positionBelief[0] = 1.0

        if self.positionBelief.max() > 1.0:
            raise ValueError("Position belief > 1 after reseting episode")

        self.exploredBelief = self.positionBelief.copy()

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
            probBlock = collisionProb[source]
            target = self.actionOutcome[source, action]

            nextPos[source] += weight * probBlock * likelihoodCol
            if target >= 0:
                nextPos[target] += weight * (1 - probBlock) * likelihoodMove

        if nextPos.sum() == 0:
            self.blockBelief *= 0.7
            weight = np.clip(1.0 - self.blockBelief, 1e-9, 1.0)
            nextPos = weight / weight.sum()
        else:
            nextPos = nextPos / nextPos.sum()
        return nextPos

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
        self.positionBelief, self.blockBelief, self.exploredBelief = self._inferObservation(self.positionBelief, self.blockBelief, self.exploredBelief, action, observation)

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
        else:
            shiftedWeights = -self.temperature * (EFE - EFE.min())
            weights = np.exp(shiftedWeights)
            policyProbs = weights / weights.sum()
            policyIndex = self.rng.choice(len(policies), p=policyProbs)

        action = policies[policyIndex][0]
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

    def fineGridDistancesToRegion(self, goalCells, blockBelief, reachable, riskWeight=1.0):
        traversable = blockBelief < 0.9

        if reachable is not None:
            traversable &= reachable

        startCell = np.argmax(self.positionBelief)
        traversable[startCell] = True

        goalCells = np.asarray(goalCells, dtype=np.int32)
        goalSeeds = goalCells[traversable[goalCells]]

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

    def _makeGoalPreference(self, shortGoalRegion, blockBelief, exploredBelief, reachable):
        goalCells = np.asarray(self.cellsInRegion[shortGoalRegion], dtype=np.int32)
        goalCoords = self.cellPositions[goalCells]

        # Manhattan distance
        #distances = np.abs(self.cellPositions[:, None, :] - goalCoords[None, :, :]).sum(axis=2).min(axis=1)

        # real dist
        distances = self.fineGridDistancesToRegion(goalCells, blockBelief, reachable)

        freeProbability = np.clip(1.0 - blockBelief, 1e-6, 1.0)
        unexplored = 1.0 - exploredBelief
        revisitPreference = (self.revisitFloor + (1.0 - self.revisitFloor) * unexplored)

        logWeights = -distances + np.log(freeProbability) + np.log(revisitPreference)
        logWeights -= np.max(logWeights)
        weights = np.exp(logWeights)

        if reachable is not None:
            weights *= np.asarray(reachable, dtype=np.float64)
        total = weights.sum()

        if not np.isfinite(total) or total <= 0.0:
            return np.ones(self.numCells, dtype=np.float64) / self.numCells

        return weights / total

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
            self._highLevelTarget = None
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
        goalPreference = self._makeGoalPreference(shortGoalRegion, self.blockBelief, self.exploredBelief, reachable=reachableMask)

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
