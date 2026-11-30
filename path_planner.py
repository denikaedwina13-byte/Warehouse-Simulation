import heapq

def astar(grid, start, goal):
    h = lambda a, b: abs(a[0]-b[0]) + abs(a[1]-b[1])

    open_set = []
    heapq.heappush(open_set, (0 + h(start, goal), 0, start, None))

    came_from = {}
    g_score = {start: 0}
    visited = set()

    while open_set:
        _, cost, current, parent = heapq.heappop(open_set)

        if current in visited:
            continue
        visited.add(current)
        came_from[current] = parent

        if current == goal:
            # reconstruct path
            path = []
            node = current
            while came_from[node] is not None:
                path.append(node)
                node = came_from[node]
            path.reverse()
            return path

        for dr, dc in [(1,0),(-1,0),(0,1),(0,-1)]:
            nr, nc = current[0]+dr, current[1]+dc
            if grid[nr, nc] in (1, 2):  # wall or shelf
                continue

            neighbor = (nr, nc)
            new_cost = cost + 1

            if neighbor not in g_score or new_cost < g_score[neighbor]:
                g_score[neighbor] = new_cost
                priority = new_cost + h(neighbor, goal)
                heapq.heappush(open_set, (priority, new_cost, neighbor, current))

    return []