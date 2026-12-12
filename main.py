"""
main.py  (Member B)
-------------------
Entry point of the Smart Campus AI Decision Support and Automation System.

Request lifecycle (from the project brief):
  1. User submits a structured request
  2. Preprocessing validates and standardizes it        (preprocessing.py)
  3. The Router selects the pipeline                     (router.py)
  4. The relevant AI modules run, in the order of the master diagram:
     ANN (mlp.py) -> Logic/KB (inference.py) -> CSP (csp_scheduler.py)
     -> Search (search.py)
  5. The Final Response layer shows ONE combined answer  (final_response.py)

How to run:
  python main.py            -> interactive menu
  python main.py --demo     -> runs all sample requests and exits

(Files are found relative to this program, so it can be started from any folder.)

The program never crashes on bad input: invalid requests are reported with a
clear message and the menu continues.
"""

import sys

from knowledge_base import build_knowledge_base, add_fact, format_atom
from final_response import format_final_response
from router import process_request, ANNUnavailableError
from mlp import train_mlp_model
from preprocessing import normalize_location
from search import compare_search_algorithms

NUMBER_OF_SLOTS = 4

ROLES = ["Student", "Instructor", "Staff"]
REQUEST_TYPES = ["Navigation_Only", "Eligibility_Check", "Booking_or_Scheduling",
                 "Urgent_Service_Request", "Full_Service_Request"]

# Fields asked for each request type: (field name, prompt text, required?)
# Optional fields are left out of the request when the user presses Enter.
SEARCH_ALGORITHM_FIELD = ("search_algorithm",
                          "Search algorithm - Auto, BFS, UCS or A* (Enter for Auto)", False)
ROUTE_FIELDS_OPTIONAL = [
    ("source", "Route guidance - source location (Enter to skip)", False),
    ("destination", "Route guidance - destination location (Enter to skip)", False),
    SEARCH_ALGORITHM_FIELD,
]
URGENCY_FIELDS = [
    ("severity", "Severity (Low/Medium/High/Critical)", True),
    ("time_sensitivity", "Time sensitivity (Low/Medium/High/Immediate)", True),
    ("crowd_level", "Crowd level (Low/Medium/High, Enter to skip)", False),
    ("distance", "Distance (number, Enter to skip)", False),
]
FIELDS_BY_REQUEST_TYPE = {
    "Navigation_Only": [
        ("source", "Source location (e.g. Main_Gate)", True),
        ("destination", "Destination location (e.g. AI_Lab)", True),
        SEARCH_ALGORITHM_FIELD],
    "Eligibility_Check": [
        ("course", "Course (e.g. AI)", True)],
    "Booking_or_Scheduling": [
        ("resource", "Resource (e.g. Lab1)", True),
        ("date", "Date (e.g. 2026-12-01)", True),
        ("time", "Time (e.g. 10:00)", True)] + ROUTE_FIELDS_OPTIONAL,
    "Urgent_Service_Request": URGENCY_FIELDS + ROUTE_FIELDS_OPTIONAL,
    "Full_Service_Request": [
        ("course", "Course (e.g. AI)", True),
        ("resource", "Resource (e.g. Lab1)", True),
        ("source", "Source location (e.g. Library)", True),
        ("destination", "Destination location (e.g. AI_Lab)", True),
        SEARCH_ALGORITHM_FIELD] + URGENCY_FIELDS,
}


# ---------------------------------------------------------------------------
# ANN model preparation
# ---------------------------------------------------------------------------
def prepare_ann_model():
    """
    Train the MLP priority model once at start-up from dataset.csv.
    Returns the trained model, or None (with a warning) if training failed;
    requests that need the ANN then report a clear error instead of crashing.
    """
    try:
        return train_mlp_model()
    except (OSError, ValueError, KeyError) as error:
        print(f"WARNING: the ANN model could not be trained ({error}).")
        print("         Requests that need the ANN (Urgent / Full Service) will not work.")
        return None


# ---------------------------------------------------------------------------
# Running one request
# ---------------------------------------------------------------------------
def process_and_print(title, raw_request, model, facts, rules):
    """
    Run one request through the whole system (router.process_request) and
    print the result. Any error is reported in a friendly way so the
    program keeps running.
    """
    print(f"\n##### {title} #####")

    try:
        final = process_request(raw_request, model, facts, rules,
                                number_of_slots=NUMBER_OF_SLOTS)
        print("Pipeline planned :", " -> ".join(final["pipeline_planned"]))
        print("Pipeline executed:", " -> ".join(final["pipeline_run"]))
        print(format_final_response(final))

    except ANNUnavailableError as error:
        print(f"REQUEST NOT PROCESSED (ANN model unavailable, not an input error): {error}")

    except ValueError as error:
        print(f"REQUEST NOT PROCESSED (invalid input): {error}")

    except Exception as error:             # last safety net: never crash
        print(f"UNEXPECTED INTERNAL ERROR ({type(error).__name__}): {error}")


# ---------------------------------------------------------------------------
# Sample requests used by the demo
# ---------------------------------------------------------------------------
def get_sample_requests():
    """
    Return a list of (title, raw_request) pairs covering all five request
    types, optional route guidance, a rejected request, an attempted
    self-granted eligibility, an invalid request, the three search
    algorithms, a wrong role claim and an invalid booking date.
    """
    return [
        ("1. Navigation_Only",
         {"user_id": "Ali", "role": "Student", "request_type": "Navigation_Only",
          "source": "Main_Gate", "destination": "AI_Lab"}),
        ("2. Eligibility_Check (Ali)",
         {"user_id": "Ali", "role": "Student", "request_type": "Eligibility_Check",
          "course": "AI"}),
        ("3. Booking_or_Scheduling (DrKhan, no route needed)",
         {"user_id": "DrKhan", "role": "Instructor", "request_type": "Booking_or_Scheduling",
          "resource": "Lab1", "date": "2026-12-01", "time": "10:00"}),
        ("4. Booking_or_Scheduling (DrKhan, with route guidance)",
         {"user_id": "DrKhan", "role": "Instructor", "request_type": "Booking_or_Scheduling",
          "resource": "Lab1", "date": "2026-12-01", "time": "10:00",
          "source": "Main Gate", "destination": "AI Lab"}),
        ("5. Urgent_Service_Request (Ali)",
         {"user_id": "Ali", "role": "Student", "request_type": "Urgent_Service_Request",
          "severity": "Critical", "time_sensitivity": "Immediate", "crowd_level": "High",
          "distance": 3.7, "source": "Main_Gate", "destination": "Medical_Center"}),
        ("6. Full_Service_Request (Ali)",
         {"user_id": "Ali", "role": "Student", "request_type": "Full_Service_Request",
          "course": "AI", "resource": "Lab1", "source": "Library", "destination": "AI_Lab",
          "severity": "High", "time_sensitivity": "High", "crowd_level": "Medium",
          "distance": 2.0}),
        ("7. REJECTED Full_Service_Request (Sara)",
         {"user_id": "Sara", "role": "Student", "request_type": "Full_Service_Request",
          "course": "AI", "resource": "Lab1", "source": "Library", "destination": "AI_Lab",
          "severity": "High", "time_sensitivity": "High"}),
        ("8. Sara tries to grant herself eligibility (ignored)",
         {"user_id": "Sara", "role": "Student", "request_type": "Full_Service_Request",
          "course": "AI", "resource": "Lab1", "source": "Library", "destination": "AI_Lab",
          "severity": "High", "time_sensitivity": "High", "eligibility": 1}),
        ("9. Invalid request type",
         {"user_id": "Ali", "role": "Student", "request_type": "Make_Coffee"}),
        ("10. Navigation_Only with BFS (unweighted: fewest roads)",
         {"user_id": "Ali", "role": "Student", "request_type": "Navigation_Only",
          "source": "Admin_Block", "destination": "Cafeteria", "search_algorithm": "BFS"}),
        ("11. Navigation_Only with UCS (weighted, no heuristic)",
         {"user_id": "Ali", "role": "Student", "request_type": "Navigation_Only",
          "source": "Admin_Block", "destination": "Cafeteria", "search_algorithm": "UCS"}),
        ("12. Navigation_Only with A* (weighted, heuristic)",
         {"user_id": "Ali", "role": "Student", "request_type": "Navigation_Only",
          "source": "Admin_Block", "destination": "Cafeteria", "search_algorithm": "A*"}),
        ("13. REJECTED: Sara claims the Staff role",
         {"user_id": "Sara", "role": "Staff", "request_type": "Urgent_Service_Request",
          "severity": "High", "time_sensitivity": "High"}),
        ("14. Invalid booking date and time",
         {"user_id": "DrKhan", "role": "Instructor", "request_type": "Booking_or_Scheduling",
          "resource": "Lab1", "date": "banana", "time": "99:99"}),
    ]


def print_algorithm_comparison(source, destination):
    """
    Run BFS, UCS and A* on the same route and print them side by side.
    """
    print(f"\n##### Search algorithm comparison: {source} -> {destination} #####")
    print(f"{'Algorithm':<10}{'Cost':<7}{'Nodes expanded':<16}Path")

    for result in compare_search_algorithms(source, destination):
        print(f"{result['algorithm']:<10}{result['cost']:<7}{result['nodes_expanded']:<16}"
              + " -> ".join(result["path"]))

    print("BFS minimises the number of roads, UCS and A* minimise the travel cost.")


def run_demo(model, facts, rules):
    """
    Run every sample request, then the BFS / UCS / A* comparison.
    """
    for title, raw_request in get_sample_requests():
        process_and_print(title, raw_request, model, facts, rules)

    print_algorithm_comparison("Admin_Block", "Cafeteria")


def compare_algorithms_from_input():
    """
    Ask for two campus locations and compare BFS, UCS and A* on that route.
    Raises ValueError if a location is not on the campus map.
    """
    source = normalize_location(ask("Source location (e.g. Admin_Block): "), "source")
    destination = normalize_location(ask("Destination location (e.g. Cafeteria): "), "destination")
    print_algorithm_comparison(source, destination)


# ---------------------------------------------------------------------------
# Interactive menu
# ---------------------------------------------------------------------------
def ask(prompt):
    """
    Read one line of input and strip spaces.
    """
    return input(prompt).strip()


def choose_from_list(title, options):
    """
    Show a numbered list and keep asking until the user picks a valid number.
    Returns the chosen option text.
    """
    print(f"\n{title}:")
    for number, option in enumerate(options, start=1):
        print(f"  {number}. {option}")

    while True:
        answer = ask("Enter number: ")
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        print(f"Please enter a number from 1 to {len(options)}.")


def build_custom_request():
    """
    Ask the user for the fields of one request and return the raw request
    dictionary. Validation itself is done by preprocessing.
    """
    raw = {
        "user_id": ask("User id (e.g. Ali, Sara, DrKhan, MsNadia): "),
        "role": choose_from_list("Role", ROLES),
    }
    request_type = choose_from_list("Request type", REQUEST_TYPES)
    raw["request_type"] = request_type

    for field, prompt, required in FIELDS_BY_REQUEST_TYPE[request_type]:
        value = ask(f"{prompt}: ")
        if value or required:              # blank optional fields are simply left out
            raw[field] = value

    return raw


def show_knowledge_base(facts, rules):
    """
    Print the current facts and rules of the knowledge base.
    """
    print("\nFacts:")
    for fact in sorted(facts):
        print("  ", format_atom(fact))
    print("Rules:")
    for rule in rules:
        print(f"   {rule['name']}: {rule['text']}")


def add_fact_from_input(facts):
    """
    Let the user add a fact such as 'Student Bilal' to the knowledge base.
    Raises ValueError for malformed input.
    """
    text = ask("Fact as words, e.g. 'Student Bilal' or "
               "'Completed Sara ProgrammingFundamentals': ")
    parts = text.split()

    if len(parts) < 2:
        raise ValueError("A fact needs a predicate and at least one argument.")

    add_fact(facts, parts[0], *parts[1:])
    print("Added fact:", format_atom(tuple(parts)))


def print_menu():
    """
    Print the main menu.
    """
    print("\n" + "=" * 62)
    print("SMART CAMPUS AI DECISION SUPPORT AND AUTOMATION SYSTEM")
    print("=" * 62)
    print("  1. Run all sample requests (demo)")
    print("  2. Enter a custom request")
    print("  3. Show the knowledge base")
    print("  4. Add a fact to the knowledge base")
    print("  5. Compare BFS, UCS and A* on one route")
    print("  0. Exit")


def main():
    """
    Start the system: train the ANN, then run the demo (--demo) or the menu loop.
    """
    print("Starting Smart Campus system...")

    facts, rules = build_knowledge_base()
    model = prepare_ann_model()

    if "--demo" in sys.argv:
        run_demo(model, facts, rules)
        return

    while True:
        try:
            print_menu()
            choice = ask("Choose an option: ")

            if choice == "1":
                run_demo(model, facts, rules)
            elif choice == "2":
                process_and_print("Custom request", build_custom_request(), model, facts, rules)
            elif choice == "3":
                show_knowledge_base(facts, rules)
            elif choice == "4":
                add_fact_from_input(facts)
            elif choice == "5":
                compare_algorithms_from_input()
            elif choice == "0":
                print("Goodbye!")
                break
            else:
                print("Invalid option. Please enter 0, 1, 2, 3, 4 or 5.")

        except ValueError as error:
            print(f"Input error: {error}")
        except (EOFError, KeyboardInterrupt):
            print("\nInput closed. Goodbye!")
            break
        except Exception as error:         # last safety net: never crash the menu
            print(f"UNEXPECTED INTERNAL ERROR ({type(error).__name__}): {error}")


if __name__ == "__main__":
    main()
