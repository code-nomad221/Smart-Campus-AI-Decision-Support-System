"""
final_response.py  (Member B)
-----------------------------
Final Response Layer of the Smart Campus system.

Collects the outputs of whichever modules ran (ANN, Logic/KB, CSP, Search)
and combines them into ONE coherent answer.

Input  : request dict + results dict, for example
         results = {"ann": {...}, "logic": {...}, "csp": {...}, "search": {...}}
         (a module that did not run is simply missing or None)
Output : a final dict (build_final_response) and printable text
         (format_final_response).
"""

import math

VALID_REQUEST_TYPES = ("Navigation_Only", "Eligibility_Check", "Booking_or_Scheduling",
                       "Urgent_Service_Request", "Full_Service_Request")

# Request fields that are echoed back so the user sees what was asked for.
DETAIL_FIELDS = ("course", "resource", "date", "time")

SCHEDULING_NOTE = ("The slots come from the project's fixed G1-G6 scheduling problem; "
                   "the requested date, time and resource are validated and shown but "
                   "do not change the assignment.")

ALGORITHM_NOTES = {
    "BFS": "BFS finds the route with the fewest roads and ignores road costs.",
    "UCS": "UCS finds the cheapest route without using a heuristic.",
    "A*": "A* finds the cheapest route and uses a heuristic to expand fewer locations.",
}


def build_priority_section(ann_result):
    """
    Turn the ANN output into a priority summary dict (or None if ANN did not run).
    """
    if not ann_result:
        return None
    confidence = ann_result.get("confidence")
    return {
        "priority": ann_result.get("priority", "Unknown"),
        "confidence": confidence,
        "note": "Priority is advisory only; it does not grant or deny permission.",
    }


def build_authorization_section(logic_result):
    """
    Turn the Logic/KB output into an authorization summary (or None).
    """
    if not logic_result:
        return None
    return {
        "allowed": bool(logic_result.get("allowed")),
        "reason": logic_result.get("reason", "No reason given."),
        "rules_used": logic_result.get("rules_used", []),
    }


def build_assignment_section(csp_result):
    """
    Turn the CSP output into an assignment summary (or None).
    """
    if not csp_result:
        return None
    return {
        "assigned": bool(csp_result.get("assigned")),
        "assignment": csp_result.get("assignment", {}),
        "conflicts": csp_result.get("conflicts", []),
    }


def build_route_section(search_result):
    """
    Turn the Search output into a route summary (or None).
    A route with an empty path means no route was found.
    """
    if not search_result:
        return None
    path = search_result.get("path") or []
    return {
        "found": len(path) > 0,
        "path": path,
        "cost": search_result.get("cost"),
        "algorithm": search_result.get("algorithm", "Unknown"),
        "nodes_expanded": search_result.get("nodes_expanded"),
    }


def build_details_section(request):
    """
    Collect what the user asked for (course, resource, date, time), keeping
    only the fields that are present. Returns None if there are none.
    """
    details = {field: request[field] for field in DETAIL_FIELDS if request.get(field)}
    return details or None


def decide_status(authorization, assignment, route):
    """
    Decide the overall status of the request from the module results.
    """
    if authorization is not None and not authorization["allowed"]:
        return "REJECTED"
    if assignment is not None and not assignment["assigned"]:
        return "NO SCHEDULE AVAILABLE"
    if route is not None and not route["found"]:
        return "NO ROUTE FOUND"
    return "COMPLETED"


def build_explanation(status, priority, authorization, assignment, route, modules_run):
    """
    Build a short list of plain-language sentences explaining the outcome.
    """
    lines = [f"Modules used: {', '.join(modules_run) if modules_run else 'none'}."]
    if authorization is not None:
        if authorization["allowed"]:
            lines.append(f"Logic/KB approved the request. {authorization['reason']}")
        else:
            lines.append("Logic/KB rejected the request, so the pipeline stopped here "
                         "and no scheduling or routing was done.")
            lines.append(f"Why: {authorization['reason']}")
    if priority is not None:
        lines.append(f"ANN estimated priority {priority['priority']}. {priority['note']}")
    if assignment is not None and not assignment["assigned"]:
        lines.append("CSP could not find a conflict-free assignment: "
                     + "; ".join(assignment["conflicts"][:2]))
    if assignment is not None and assignment["assigned"]:
        lines.append(SCHEDULING_NOTE)
    if route is not None and not route["found"]:
        lines.append("Search could not find a route between the given locations.")
    if route is not None and route["found"] and route["algorithm"] in ALGORITHM_NOTES:
        lines.append(f"Route algorithm: {ALGORITHM_NOTES[route['algorithm']]}")
    return lines


def build_final_response(request, results):
    """
    Combine request info and module results into one final dictionary.
    Raises ValueError for an invalid request or results object.
    """
    if not isinstance(request, dict) or request.get("request_type") not in VALID_REQUEST_TYPES:
        raise ValueError("Final response needs a request dict with a valid request_type.")
    if not isinstance(results, dict):
        raise ValueError("Module results must be given as a dictionary.")

    priority = build_priority_section(results.get("ann"))
    authorization = build_authorization_section(results.get("logic"))
    assignment = build_assignment_section(results.get("csp"))
    route = build_route_section(results.get("search"))

    # Gatekeeper rule: if Logic/KB rejected the request, CSP and Search
    # were never meant to run, so any result for them is ignored.
    if authorization is not None and not authorization["allowed"]:
        assignment = None
        route = None

    modules_run = [name for name, section in
                   (("ANN", priority), ("Logic/KB", authorization), ("CSP", assignment), ("Search", route))
                   if section is not None]
    status = decide_status(authorization, assignment, route)

    return {
        "user_id": request.get("user_id", "Unknown"),
        "role": request.get("role", "Unknown"),
        "request_type": request["request_type"],
        "details": build_details_section(request),
        "status": status,
        "priority": priority,
        "authorization": authorization,
        "assignment": assignment,
        "route": route,
        "explanation": build_explanation(status, priority, authorization, assignment, route, modules_run),
    }


def format_final_response(final):
    """
    Convert the final dict into a printable multi-line text block.
    """
    line = "=" * 62
    out = [line, "SMART CAMPUS - FINAL RESPONSE", line,
           f"User         : {final['user_id']} ({final['role']})",
           f"Request type : {final['request_type']}",
           f"STATUS       : {final['status']}", "-" * 62]

    if final.get("details"):
        out.append("Requested    : " + ", ".join(f"{name}={value}"
                                                for name, value in final["details"].items()))
    if final["priority"]:
        confidence = final["priority"]["confidence"]
        has_confidence = isinstance(confidence, (int, float)) and math.isfinite(confidence)
        shown = f" (confidence {confidence:.1%})" if has_confidence else ""
        out.append(f"Priority     : {final['priority']['priority']}{shown}")
    if final["authorization"]:
        auth = final["authorization"]
        out.append(f"Authorization: {'ALLOWED' if auth['allowed'] else 'DENIED'}")
        if auth["rules_used"]:
            out.append(f"Rules used   : {', '.join(auth['rules_used'])}")
    if final["assignment"]:
        out.append("Assignment   : " + ("conflict-free schedule found" if final["assignment"]["assigned"]
                                        else "not possible"))
        for group, slot in final["assignment"]["assignment"].items():
            out.append(f"   {group} -> {slot}")
    if final["route"]:
        route = final["route"]
        if route["found"]:
            out.append(f"Route        : {' -> '.join(route['path'])}")
            out.append(f"   cost={route['cost']}, algorithm={route['algorithm']}, "
                       f"nodes expanded={route['nodes_expanded']}")
        else:
            out.append("Route        : none found")

    out.append("-" * 62)
    out.append("Explanation:")
    out.extend(f"  * {sentence}" for sentence in final["explanation"])
    out.append(line)
    return "\n".join(out)
