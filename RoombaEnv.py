import numpy as np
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

if __name__ == "__main__":
    env = RoombaEnv()
    env.reset()
