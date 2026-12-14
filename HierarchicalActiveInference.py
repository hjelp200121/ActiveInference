import numpy as np
import heapq

from ActiveInference import ActiveAgent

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
        # print(
        #     f"Goal preference: "
        #     f"min={goalPreference.min():.8f}, "
        #     f"max={goalPreference.max():.8f}, "
        #     f"entropy={self._binaryEntropy(0) if False else -np.sum(goalPreference * np.log(goalPreference)):.4f}"
        # )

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

if __name__ == "__main__":
    agent = HierActiveAgent((10,10,"binary",0))