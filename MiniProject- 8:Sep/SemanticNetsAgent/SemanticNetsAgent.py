from collections import deque

class SemanticNetsAgent:
    def __init__(self):
        pass

    def solve(self, initial_sheep, initial_wolves):
        # Define start state and goal state
        start_state = (initial_sheep, initial_wolves, 'left')
        goal_state = (0, 0, 'right')
        total_sheep = initial_sheep
        total_wolves = initial_wolves

        # Valid boat moves
        possible_moves = [(1, 0), (2, 0), (0, 1), (0, 2), (1, 1)]

        # Queue for BFS: (current_state, path_taken)
        queue = deque()
        queue.append((start_state, []))

        visited = set()
        visited.add(start_state)

        def is_valid(s, w):
            remaining_sheep = total_sheep - s
            remaining_wolves = total_wolves - w
            if s < 0 or w < 0 or s > total_sheep or w > total_wolves:
                return False
            if s > 0 and w > s:
                return False
            if remaining_sheep > 0 and remaining_wolves > remaining_sheep:
                return False
            return True

        while queue:
            (s, w, boat), path = queue.popleft()

            if (s, w, boat) == goal_state:
                return path  # Found the solution

            for move_sheep, move_wolves in possible_moves:
            	if boat == 'left':
                    new_sheep = s - move_sheep
                    new_wolves = w - move_wolves
                    new_boat = 'right'
            	else:
                    new_sheep = s + move_sheep
                    new_wolves = w + move_wolves
                    new_boat = 'left'


            	new_sheeptate = (new_sheep, new_wolves, new_boat)

            	if not is_valid(new_sheep, new_wolves):
                    continue

            	if new_sheeptate in visited:
                    continue

            	visited.add(new_sheeptate)

                # Always track moves regardless of direction
            	new_path = path + [(move_sheep, move_wolves)]

            	queue.append((new_sheeptate, new_path))

        # No solution found
        return []
