
"""
Campus Graph module for the Smart Campus AI Decision Support System.

Represents campus locations and the roads connecting them.
Supports weighted and unweighted graph operations.

The coordinates and the roads (edges) with their travel costs are taken
from the campus graph diagram in the project brief (section 3.6).
"""


# ==========================================
# 1. CAMPUS LOCATIONS
# ==========================================

locations = [
    "Main_Gate",
    "Admin_Block",
    "Student_Services",
    "Exam_Hall",
    "Seminar_Room",
    "Parking",
    "Bus_Stop",
    "Medical_Center",
    "Hostel",
    "Cafeteria",
    "Library",
    "AI_Lab",
    "Science_Block"
]


# ==========================================
# 2. CAMPUS COORDINATES  (x, y) from the diagram
# ==========================================

coordinates = {
    "Main_Gate": (0, 4),
    "Admin_Block": (3, 5),
    "Student_Services": (6, 5),
    "Exam_Hall": (8, 5),
    "Seminar_Room": (10, 4),
    "Parking": (2, 4),
    "Bus_Stop": (0, 1),
    "Medical_Center": (1, 1),
    "Hostel": (2, 0),
    "Cafeteria": (4, 1),
    "Library": (6, 2),
    "AI_Lab": (9, 2),
    "Science_Block": (7, 1)
}


# ==========================================
# 3. CAMPUS ROADS  (location, location, travel cost) from the diagram
# ==========================================

campus_roads = [
    ("Main_Gate", "Admin_Block", 4),
    ("Main_Gate", "Parking", 2),
    ("Main_Gate", "Bus_Stop", 1),
    ("Main_Gate", "Hostel", 5),
    ("Parking", "Bus_Stop", 2),
    ("Parking", "Science_Block", 3),
    ("Admin_Block", "Student_Services", 1),
    ("Admin_Block", "Exam_Hall", 2),
    ("Student_Services", "Library", 2),
    ("Exam_Hall", "Seminar_Room", 1),
    ("Exam_Hall", "Science_Block", 3),
    ("Seminar_Room", "Science_Block", 2),
    ("Library", "AI_Lab", 3),
    ("Library", "Cafeteria", 2),
    ("AI_Lab", "Science_Block", 1),
    ("Cafeteria", "Science_Block", 3),
    ("Cafeteria", "Hostel", 2),
    ("Bus_Stop", "Medical_Center", 2),
    ("Medical_Center", "Hostel", 3)
]


def build_campus_graph():
    """
    Build the weighted adjacency dictionary from the list of roads.
    Every road works in both directions, so it is stored for both locations.
    """

    graph = {location: {} for location in locations}

    for first, second, cost in campus_roads:
        graph[first][second] = cost
        graph[second][first] = cost

    return graph


campus_graph = build_campus_graph()


# ==========================================
# 4. DISPLAY CAMPUS GRAPH
# ==========================================

def display_graph():
    """
    Display all campus locations and their connected neighbors.
    """

    print("\n--- Campus Graph ---")

    for location, neighbors in campus_graph.items():

        print(location, ":", neighbors)


# ==========================================
# 5. GET CAMPUS LOCATIONS
# ==========================================

def get_locations():
    """
    Return the list of all valid campus locations.
    """

    return locations


# ==========================================
# 6. TEST CAMPUS GRAPH
# ==========================================

if __name__ == "__main__":

    display_graph()

    print("\nTotal Campus Locations:", len(locations))
    print("Total Roads:", len(campus_roads))

    print("\nAvailable Locations:")

    for location in get_locations():
        print("-", location)
