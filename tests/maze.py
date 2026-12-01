from collections import deque

from popjym.core.maze import OBSTACLE


def maze_paths(grid, start):
    """Find the shortest action sequence to each reachable cell."""
    paths = {start: ()}
    queue = deque([start])
    while queue:
        position = queue.popleft()
        y, x = position
        neighbors = ((y, x - 1), (y, x + 1), (y - 1, x), (y + 1, x))
        for action, neighbor in enumerate(neighbors):
            ny, nx = neighbor
            if (
                0 <= ny < grid.shape[0]
                and 0 <= nx < grid.shape[1]
                and grid[neighbor] != OBSTACLE
                and neighbor not in paths
            ):
                paths[neighbor] = paths[position] + (action,)
                queue.append(neighbor)
    return paths
