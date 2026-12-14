import numpy as np
from itertools import product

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

    def chooseAction(self, deterministic = False, goalPref = None, print = False):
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

        if print:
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

if __name__ == "__main__":
    agent = ActiveAgent((10,10,"binary",0))