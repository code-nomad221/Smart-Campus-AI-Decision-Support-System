
"""
Search module for the Smart Campus AI Decision Support System.

Implements:
1. Breadth-First Search (BFS)
2. Uniform Cost Search (UCS)
3. A* Search
4. Automatic algorithm selection
"""

from collections import deque
import heapq
import math

from campus_graph import campus_graph, locations, coordinates


def bfs_search(source, destination):
    """
    Find a path using Breadth-First Search.

    BFS finds the path with the minimum number of edges.
    """
    if source not in locations or destination not in locations:
        raise ValueError("Invalid campus location!")

    if source == destination:
        return {
            "path": [source],
            "cost": 0,
            "algorithm": "BFS",
            "nodes_expanded": 0
        }

    queue = deque([[source]])
    visited = {source}
    nodes_expanded = 0

    while queue:
        current_path = queue.popleft()
        current_location = current_path[-1]
        nodes_expanded += 1

        if current_location == destination:
            total_cost = 0

            for i in range(len(current_path) - 1):
                total_cost += campus_graph[current_path[i]][current_path[i + 1]]

            return {
                "path": current_path,
                "cost": total_cost,
                "algorithm": "BFS",
                "nodes_expanded": nodes_expanded
            }

        for neighbor in campus_graph[current_location]:
            if neighbor not in visited:
                visited.add(neighbor)
                new_path = current_path + [neighbor]
                queue.append(new_path)

    return {
        "path": [],
        "cost": float("inf"),
        "algorithm": "BFS",
        "nodes_expanded": nodes_expanded
    }


def ucs_search(source, destination):
    """
    Find the lowest-cost path using Uniform Cost Search.

    UCS expands the location with the lowest accumulated cost.
    """
    if source not in locations or destination not in locations:
        raise ValueError("Invalid campus location!")

    if source == destination:
        return {
            "path": [source],
            "cost": 0,
            "algorithm": "UCS",
            "nodes_expanded": 0
        }

    priority_queue = [(0, source, [source])]
    visited = set()
    nodes_expanded = 0

    while priority_queue:
        current_cost, current_location, current_path = heapq.heappop(
            priority_queue
        )

        if current_location in visited:
            continue

        visited.add(current_location)
        nodes_expanded += 1

        if current_location == destination:
            return {
                "path": current_path,
                "cost": current_cost,
                "algorithm": "UCS",
                "nodes_expanded": nodes_expanded
            }

        for neighbor, distance in campus_graph[current_location].items():
            if neighbor not in visited:
                new_cost = current_cost + distance
                new_path = current_path + [neighbor]

                heapq.heappush(
                    priority_queue,
                    (new_cost, neighbor, new_path)
                )

    return {
        "path": [],
        "cost": float("inf"),
        "algorithm": "UCS",
        "nodes_expanded": nodes_expanded
    }


def heuristic(current, destination):
    """
    Estimate the remaining distance using scaled Euclidean distance.

    Scaling ensures that the heuristic does not overestimate
    the actual shortest path cost in the current campus graph.
    """
    x1, y1 = coordinates[current]
    x2, y2 = coordinates[destination]

    straight_distance = math.hypot(x1 - x2, y1 - y2)

    scale = min(
        weight / math.dist(coordinates[node], coordinates[neighbor])
        for node, neighbors in campus_graph.items()
        for neighbor, weight in neighbors.items()
        if math.dist(coordinates[node], coordinates[neighbor]) > 0
    )

    return scale * straight_distance


def astar_search(source, destination):
    """
    Find the lowest-cost path using A* Search.

    A* considers actual cost and estimated remaining cost.
    """
    if source not in locations or destination not in locations:
        raise ValueError("Invalid campus location!")

    if source == destination:
        return {
            "path": [source],
            "cost": 0,
            "algorithm": "A*",
            "nodes_expanded": 0
        }

    priority_queue = [
        (heuristic(source, destination), 0, source, [source])
    ]

    visited = set()
    nodes_expanded = 0

    while priority_queue:
        estimated_total, current_cost, current_location, current_path = (
            heapq.heappop(priority_queue)
        )

        if current_location in visited:
            continue

        visited.add(current_location)
        nodes_expanded += 1

        if current_location == destination:
            return {
                "path": current_path,
                "cost": current_cost,
                "algorithm": "A*",
                "nodes_expanded": nodes_expanded
            }

        for neighbor, distance in campus_graph[current_location].items():
            if neighbor not in visited:
                new_cost = current_cost + distance
                estimated_cost = (
                    new_cost + heuristic(neighbor, destination)
                )
                new_path = current_path + [neighbor]

                heapq.heappush(
                    priority_queue,
                    (estimated_cost, new_cost, neighbor, new_path)
                )

    return {
        "path": [],
        "cost": float("inf"),
        "algorithm": "A*",
        "nodes_expanded": nodes_expanded
    }


def select_search_algorithm(weighted=True, heuristic_available=True):
    """
    Select the appropriate search algorithm.

    BFS: Unweighted graph.
    A*: Weighted graph with a suitable heuristic.
    UCS: Weighted graph without a suitable heuristic.
    """
    if not weighted:
        return bfs_search

    if heuristic_available:
        return astar_search

    return ucs_search


def compare_search_algorithms(source, destination):
    """
    Run BFS, UCS and A* on the same route and return the three results
    (in that order) so they can be compared side by side.

    BFS minimises the number of roads, UCS and A* minimise the total travel
    cost; A* usually expands fewer locations than UCS because of its heuristic.
    """
    return [
        bfs_search(source, destination),
        ucs_search(source, destination),
        astar_search(source, destination)
    ]


if __name__ == "__main__":

    # Test BFS
    bfs_result = bfs_search("Main_Gate", "AI_Lab")

    print("\n--- BFS Search Result ---")
    print("Path:", bfs_result["path"])
    print("Cost:", bfs_result["cost"])
    print("Algorithm:", bfs_result["algorithm"])
    print("Nodes Expanded:", bfs_result["nodes_expanded"])

    # Test UCS
    ucs_result = ucs_search("Main_Gate", "AI_Lab")

    print("\n--- UCS Search Result ---")
    print("Path:", ucs_result["path"])
    print("Cost:", ucs_result["cost"])
    print("Algorithm:", ucs_result["algorithm"])
    print("Nodes Expanded:", ucs_result["nodes_expanded"])

    # Test A*
    astar_result = astar_search("Main_Gate", "AI_Lab")

    print("\n--- A* Search Result ---")
    print("Path:", astar_result["path"])
    print("Cost:", astar_result["cost"])
    print("Algorithm:", astar_result["algorithm"])
    print("Nodes Expanded:", astar_result["nodes_expanded"])

    # Test invalid location in A*
    try:
        astar_search("Unknown_Location", "AI_Lab")
    except ValueError as error:
        print("\nInvalid Location Test:", error)

    # Test same location in all algorithms
    print(
        "\nBFS Same Location:",
        bfs_search("Library", "Library")
    )

    print(
        "UCS Same Location:",
        ucs_search("Library", "Library")
    )

    print(
        "A* Same Location:",
        astar_search("Library", "Library")
    )

    # Test invalid locations in BFS and UCS
    for algorithm in [bfs_search, ucs_search]:
        try:
            algorithm("Unknown_Location", "AI_Lab")
        except ValueError as error:
            print(
                algorithm.__name__,
                "Invalid Location:",
                error
            )

    # Test automatic algorithm selection
    print("\n--- Algorithm Selection Tests ---")

    print(
        "Unweighted Graph:",
        select_search_algorithm(weighted=False).__name__
    )

    print(
        "Weighted Graph with Heuristic:",
        select_search_algorithm(
            weighted=True,
            heuristic_available=True
        ).__name__
    )

    print(
        "Weighted Graph without Heuristic:",
        select_search_algorithm(
            weighted=True,
            heuristic_available=False
        ).__name__
    )

    # Compare the three algorithms on one route
    print("\n--- Algorithm Comparison: Admin_Block -> Cafeteria ---")

    for comparison in compare_search_algorithms("Admin_Block", "Cafeteria"):
        print(
            f"{comparison['algorithm']:<4} cost={comparison['cost']:<3} "
            f"nodes expanded={comparison['nodes_expanded']:<3} "
            f"path={comparison['path']}"
        )
