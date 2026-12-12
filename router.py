
"""
Router module for the Smart Campus AI Decision Support System.

Selects the appropriate processing pipeline and controls execution.

Pipelines follow the master architecture diagram of the project brief:
  Navigation_Only          : Search
  Eligibility_Check        : Logic/KB
  Booking_or_Scheduling    : Logic/KB -> CSP -> (Search if route guidance needed)
  Urgent_Service_Request   : ANN -> Logic/KB -> (Search if route guidance needed)
  Full_Service_Request     : ANN -> Logic/KB -> CSP -> Search

"Route guidance needed" means the request contains a source and a destination.
If Logic/KB rejects a request, the pipeline stops and nothing after it runs.
"""

import math

from search import select_search_algorithm
from preprocessing import validate_request, encode_request
from mlp import train_mlp_model
from knowledge_base import build_knowledge_base
from inference import (check_request, get_eligibility_feature,
                       canonical_name, knowledge_base_terms)
from csp_scheduler import schedule_request
from final_response import build_final_response


class ANNUnavailableError(RuntimeError):
    """
    Raised when the ANN model cannot be trained or used (for example the
    dataset file is missing). This is NOT an input error of the user.
    """


# ==========================================
# 1. SELECT REQUEST PIPELINE
# ==========================================

def route_request(request):
    """
    Determine which modules should process a request.

    Args:
        request: Validated request dictionary.

    Returns:
        List of modules in execution order.
    """

    request_type = request.get("request_type")

    # Order follows the master diagram: the ANN estimates priority first,
    # then Logic/KB decides whether the request is allowed, then CSP and Search.
    pipelines = {
        "Navigation_Only": ["Search"],
        "Eligibility_Check": ["Logic_KB"],
        "Booking_or_Scheduling": ["Logic_KB", "CSP", "Search"],
        "Urgent_Service_Request": ["ANN", "Logic_KB", "Search"],
        "Full_Service_Request": [
            "ANN", "Logic_KB", "CSP", "Search"
        ]
    }

    if request_type not in pipelines:
        raise ValueError("Invalid request type!")

    return pipelines[request_type]


def route_guidance_needed(request):
    """
    Decide whether the Search module should run ("Route guidance needed?"
    in the master diagram): only when a source and a destination are given.
    """

    return bool(request.get("source")) and bool(request.get("destination"))


def prepare_request(request):
    """
    Validate an incoming request and select its processing pipeline.

    Returns:
        Dictionary containing the cleaned request and selected pipeline.
    """

    cleaned_request = validate_request(request)
    pipeline = route_request(cleaned_request)

    return {
        "request": cleaned_request,
        "pipeline": pipeline
    }


# ==========================================
# 2. LOGIC/KB INTEGRATION
# ==========================================

def to_logic_request(request):
    """
    Copy the request and add the 'course_or_resource' field expected by
    Member B's Logic/KB module (taken from course or resource).
    """

    logic_request = request.copy()

    request_type = logic_request.get("request_type")

    # Eligibility and full-service requests need a course/resource target.
    if request_type in [
        "Eligibility_Check",
        "Full_Service_Request"
    ]:
        target = (
            logic_request.get("course")
            or logic_request.get("resource")
        )

    # Booking requests need a resource target.
    elif request_type == "Booking_or_Scheduling":
        target = logic_request.get("resource")

    else:
        target = None

    if target is not None:
        logic_request["course_or_resource"] = target

    return logic_request


def execute_logic(request, facts=None, rules=None):
    """
    Send a request to Member B's inference engine.

    facts and rules are optional: when given, that (live) knowledge base is
    used, otherwise the default knowledge base.

    Returns:
        Dictionary containing approval, reason and proof.
    """

    return check_request(to_logic_request(request), facts, rules)


# ==========================================
# 3. ANN INTEGRATION
# ==========================================

def execute_ann(request, trained_model, eligibility=0):
    """
    Predict the priority of a request with the trained MLP.

    The ANN runs BEFORE Logic/KB (master diagram). Its seventh input
    feature (eligibility, 0 or 1) is a knowledge-base lookup supplied by
    the caller. The ANN only predicts priority: it never approves or
    rejects a request.

    Returns the predicted priority, class, and confidence score.
    """

    if trained_model is None:
        raise ANNUnavailableError("The ANN model is not available!")

    if eligibility not in [0, 1]:
        raise ValueError("Eligibility must be either 0 or 1!")

    ann_request = request.copy()
    ann_request["eligibility"] = eligibility

    encoded_request = encode_request(ann_request)
    features = encoded_request["ann_features"]

    prediction_result = trained_model.predict_with_confidence(features)

    predicted_class = int(prediction_result["predictions"][0])
    confidence = float(prediction_result["confidence"][0])

    if not math.isfinite(confidence):
        raise ValueError("The ANN produced an invalid confidence value!")

    priority_mapping = {
        0: "Urgent",
        1: "High",
        2: "Normal",
        3: "Low"
    }

    return {
        "priority": priority_mapping[predicted_class],
        "priority_class": predicted_class,
        "confidence": confidence
    }


# ==========================================
# 4. CAMPUS NAVIGATION
# ==========================================

def resolve_search_settings(request, weighted=True, heuristic_available=True):
    """
    Decide which kind of route problem to solve.

    The optional request field "search_algorithm" overrides the defaults:
        BFS  -> unweighted problem (fewest roads)
        UCS  -> weighted problem without a heuristic
        A*   -> weighted problem with a heuristic
        Auto (or missing) -> the weighted / heuristic_available arguments
                             (project policy: A* on the weighted campus graph)

    Returns:
        (weighted, heuristic_available)
    """

    choice = request.get("search_algorithm", "Auto")

    if choice == "BFS":
        return False, heuristic_available

    if choice == "UCS":
        return True, False

    if choice == "A*":
        return True, True

    return weighted, heuristic_available


def execute_navigation(
    request,
    weighted=True,
    heuristic_available=True
):
    """
    Execute campus navigation using the selected search algorithm.

    Returns:
        Search result containing path, cost, algorithm
        and nodes expanded.
    """

    source = request["source"]
    destination = request["destination"]

    search_algorithm = select_search_algorithm(
        weighted=weighted,
        heuristic_available=heuristic_available
    )

    result = search_algorithm(source, destination)

    return result


def execute_csp(request, logic_result, number_of_slots=4):
    """
    Execute CSP scheduling only after Logic/KB approval.

    Returns:
        CSP scheduling result.
    """

    result = schedule_request(
        request,
        logic_result,
        number_of_slots
    )

    return result


# ==========================================
# 5. FULL REQUEST PROCESSING
# ==========================================

def process_request(request, trained_model=None, facts=None, rules=None,
                    weighted=True, heuristic_available=True,
                    number_of_slots=4):
    """
    Run the required modules for a request, in pipeline order, and generate
    one final response.

    Stops immediately if Logic/KB rejects the request. The returned final
    response also lists the pipeline that was planned and the modules that
    were actually executed.
    """

    # Step 1: Validate and prepare the request
    prepared = prepare_request(request)
    cleaned_request = prepared["request"]
    pipeline = prepared["pipeline"]

    # Match the typed names to the knowledge base ("ali" -> "Ali", "lab1" -> "Lab1")
    if facts is None or rules is None:
        names_facts, names_rules = build_knowledge_base()
    else:
        names_facts, names_rules = facts, rules
    knowledge_terms = knowledge_base_terms(names_facts, names_rules)

    for field in ["user_id", "course", "resource"]:
        if field in cleaned_request:
            cleaned_request[field] = canonical_name(cleaned_request[field], knowledge_terms)

    results = {}
    executed_modules = []

    # Step 2: Run every module of the pipeline in order
    for module in pipeline:

        if module == "ANN":

            if trained_model is None:
                try:
                    trained_model = train_mlp_model()
                except (OSError, KeyError, ValueError) as error:
                    raise ANNUnavailableError(
                        f"The ANN model could not be trained: {error}"
                    )

            # Seventh ANN feature: eligibility looked up from the knowledge base
            eligibility = get_eligibility_feature(
                to_logic_request(cleaned_request), facts, rules
            )

            results["ann"] = execute_ann(
                cleaned_request,
                trained_model,
                eligibility
            )

        elif module == "Logic_KB":

            results["logic"] = execute_logic(cleaned_request, facts, rules)

            # Gatekeeper: stop here if the request is not allowed
            if not results["logic"]["allowed"]:
                executed_modules.append(module)
                break

        elif module == "CSP":

            results["csp"] = execute_csp(
                cleaned_request,
                results.get("logic"),
                number_of_slots
            )

        elif module == "Search":

            # "Route guidance needed?" - skip Search when no route was asked
            if not route_guidance_needed(cleaned_request):
                continue

            search_weighted, search_heuristic = resolve_search_settings(
                cleaned_request,
                weighted,
                heuristic_available
            )

            results["search"] = execute_navigation(
                cleaned_request,
                search_weighted,
                search_heuristic
            )

        else:
            raise ValueError(f"Unknown module in pipeline: {module}")

        executed_modules.append(module)

    # Step 3: Generate the final response
    final = build_final_response(cleaned_request, results)
    final["pipeline_planned"] = pipeline
    final["pipeline_run"] = executed_modules

    return final


# ==========================================
# 6. TEST ROUTER
# ==========================================

if __name__ == "__main__":

    print("--- Testing All Request Pipelines ---")

    request_types = [
        "Navigation_Only",
        "Eligibility_Check",
        "Booking_or_Scheduling",
        "Urgent_Service_Request",
        "Full_Service_Request"
    ]

    for request_type in request_types:
        sample_request = {
            "request_type": request_type
        }

        print(
            request_type,
            ":",
            route_request(sample_request)
        )

    # Test invalid request type.
    print("\n--- Invalid Request Test ---")

    try:
        route_request({
            "request_type": "Unknown_Request"
        })

    except ValueError as error:
        print("Error:", error)

    # Test actual Logic/KB integration.
    print("\n--- Actual Logic/KB Integration Test ---")

    logic_test_request = {
        "user_id": "Ali",
        "request_type": "Eligibility_Check",
        "course": "AI"
    }

    logic_result = execute_logic(logic_test_request)

    print("Logic/KB Result:", logic_result)

    # Test navigation.
    navigation_request = {
        "source": "Main_Gate",
        "destination": "AI_Lab"
    }

    navigation_result = execute_navigation(
        navigation_request
    )

    print("\n--- Router Navigation Test ---")
    print("Path:", navigation_result["path"])
    print("Cost:", navigation_result["cost"])
    print("Algorithm:", navigation_result["algorithm"])
    print(
        "Nodes Expanded:",
        navigation_result["nodes_expanded"]
    )

    # Test preprocessing and router integration.
    print("\n--- Preprocessing and Router Integration Test ---")

    sample_request = {
        "user_id": "STU001",
        "role": "student",
        "request_type": "Navigation_Only",
        "source": "main_gate",
        "destination": "ai_lab"
    }

    prepared_result = prepare_request(sample_request)

    print("Cleaned Request:", prepared_result["request"])
    print("Selected Pipeline:", prepared_result["pipeline"])

    # Test ANN followed by Logic/KB (the order of the master diagram).
    print("\n--- ANN and Logic/KB Integration Test ---")

    ann_request = {
        "user_id": "Ali",
        "role": "Student",
        "request_type": "Urgent_Service_Request",
        "severity": "Critical",
        "time_sensitivity": "Immediate",
        "crowd_level": "High",
        "distance": 3.7
    }

    cleaned_ann_request = validate_request(ann_request)

    # Train the MLP model.
    trained_model = train_mlp_model()

    # Seventh ANN feature: eligibility looked up from the knowledge base.
    eligibility_feature = get_eligibility_feature(
        to_logic_request(cleaned_ann_request)
    )

    ann_result = execute_ann(
        cleaned_ann_request,
        trained_model,
        eligibility_feature
    )

    print("ANN Result:", ann_result)

    # Logic/KB then decides whether the request is allowed.
    urgent_logic_result = execute_logic(cleaned_ann_request)

    print("Logic/KB Result:", urgent_logic_result)

    # ==========================================
    # CSP INTEGRATION TEST
    # ==========================================

    print("\n--- CSP Integration Test ---")

    booking_request = {
        "user_id": "Ali",
        "request_type": "Booking_or_Scheduling",
        "resource": "Lab1"
    }

    # Obtain actual Logic/KB approval.
    booking_logic_result = execute_logic(booking_request)

    print("Logic/KB Result:", booking_logic_result)

    # Run CSP only if Logic/KB approves.
    csp_result = execute_csp(
        booking_request,
        booking_logic_result,
        number_of_slots=4
    )

    print("CSP Result:", csp_result)
