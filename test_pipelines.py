"""
test_pipelines.py  (Member B)
-----------------------------
End-to-end tests of the whole Smart Campus system: all five request types,
the gatekeeper rule, the order of the pipeline, and bad input.

Run with:   python test_pipelines.py      (prints PASS / FAIL for every test)
or with:    pytest test_pipelines.py
"""

import contextlib
import io
import os
import tempfile

import mlp

from knowledge_base import build_knowledge_base, add_fact
from csp_scheduler import schedule_request, solve_csp, GROUPS, CONSTRAINTS, constraint_satisfied
from router import process_request, route_request, ANNUnavailableError
from final_response import format_final_response
from mlp import train_mlp_model

# Train the ANN once for all tests (its progress messages are hidden).
with contextlib.redirect_stdout(io.StringIO()):
    MODEL = train_mlp_model()

URGENT_FIELDS = {"severity": "High", "time_sensitivity": "High"}


def run(raw_request, facts=None, rules=None):
    """
    Process one request through the whole system and return the final response.
    """
    return process_request(raw_request, MODEL, facts, rules)


def full_service_request(user_id):
    """
    Build a Full_Service_Request for the given user.
    """
    return dict({"user_id": user_id, "role": "Student", "request_type": "Full_Service_Request",
                 "course": "AI", "resource": "Lab1", "source": "Library",
                 "destination": "AI_Lab"}, **URGENT_FIELDS)


# ---------------------------------------------------------------------------
# One test per request type
# ---------------------------------------------------------------------------
def test_navigation_only_uses_search_only():
    """Navigation_Only runs Search and nothing else."""
    final = run({"user_id": "Ali", "role": "Student", "request_type": "Navigation_Only",
                 "source": "Main_Gate", "destination": "AI_Lab"})
    assert final["pipeline_run"] == ["Search"]
    assert final["status"] == "COMPLETED"
    assert final["route"]["path"][0] == "Main_Gate" and final["route"]["path"][-1] == "AI_Lab"
    assert final["priority"] is None and final["authorization"] is None


def test_eligibility_check_uses_logic_only():
    """Eligibility_Check runs Logic/KB only (no ANN, CSP or Search)."""
    final = run({"user_id": "Ali", "role": "Student", "request_type": "Eligibility_Check",
                 "course": "AI"})
    assert final["pipeline_run"] == ["Logic_KB"]
    assert final["authorization"]["allowed"] is True
    assert final["assignment"] is None and final["route"] is None


def test_booking_runs_logic_then_csp():
    """Booking_or_Scheduling runs Logic/KB then CSP; Search is skipped without a route."""
    final = run({"user_id": "DrKhan", "role": "Instructor", "request_type": "Booking_or_Scheduling",
                 "resource": "Lab1", "date": "2026-12-01", "time": "10:00"})
    assert final["pipeline_run"] == ["Logic_KB", "CSP"]
    assert final["assignment"]["assigned"] is True
    assert final["route"] is None


def test_booking_with_route_guidance_adds_search():
    """When a source and destination are given, Search runs after CSP."""
    final = run({"user_id": "DrKhan", "role": "Instructor", "request_type": "Booking_or_Scheduling",
                 "resource": "Lab1", "date": "2026-12-01", "time": "10:00",
                 "source": "main gate", "destination": "ai lab"})
    assert final["pipeline_run"] == ["Logic_KB", "CSP", "Search"]
    assert final["route"]["found"] is True


def test_urgent_runs_ann_then_logic():
    """Urgent_Service_Request runs the ANN first, then Logic/KB."""
    final = run(dict({"user_id": "Ali", "role": "Student",
                      "request_type": "Urgent_Service_Request"}, **URGENT_FIELDS))
    assert final["pipeline_run"][:2] == ["ANN", "Logic_KB"]
    assert final["priority"]["priority"] in ["Urgent", "High", "Normal", "Low"]
    assert final["authorization"]["allowed"] is True


def test_full_service_runs_every_module():
    """Full_Service_Request runs ANN, Logic/KB, CSP and Search in that order."""
    final = run(full_service_request("Ali"))
    assert final["pipeline_run"] == ["ANN", "Logic_KB", "CSP", "Search"]
    assert final["status"] == "COMPLETED"
    assert final["priority"] and final["authorization"] and final["assignment"] and final["route"]


# ---------------------------------------------------------------------------
# Gatekeeper and safety rules
# ---------------------------------------------------------------------------
def test_rejected_request_stops_the_pipeline():
    """If Logic/KB rejects, CSP and Search never run, and the reason is given."""
    final = run(full_service_request("Sara"))
    assert final["status"] == "REJECTED"
    assert final["pipeline_run"] == ["ANN", "Logic_KB"]
    assert final["assignment"] is None and final["route"] is None
    assert "Completed(Sara, ProgrammingFundamentals)" in final["authorization"]["reason"]


def test_ann_priority_never_changes_the_decision():
    """The ANN predicts priority only: a rejected user still gets a priority but no approval."""
    final = run(full_service_request("Sara"))
    assert final["priority"] is not None
    assert final["authorization"]["allowed"] is False


def test_user_cannot_grant_themselves_eligibility():
    """A user-supplied 'eligibility': 1 is ignored; Logic/KB still rejects."""
    request = dict(full_service_request("Sara"), eligibility=1)
    assert run(request)["status"] == "REJECTED"


def test_new_fact_changes_the_decision():
    """A fact added to the live knowledge base changes the outcome."""
    facts, rules = build_knowledge_base()
    assert run(full_service_request("Sara"), facts, rules)["status"] == "REJECTED"
    add_fact(facts, "Completed", "Sara", "ProgrammingFundamentals")
    assert run(full_service_request("Sara"), facts, rules)["status"] == "COMPLETED"


def test_unknown_user_is_rejected():
    """A user that the knowledge base does not know is rejected by design."""
    final = run({"user_id": "Nobody", "role": "Student", "request_type": "Eligibility_Check",
                 "course": "AI"})
    assert final["status"] == "REJECTED"


def test_csp_refuses_to_run_without_logic_approval():
    """CSP must not run unless Logic/KB allowed the request."""
    result = schedule_request({}, {"allowed": False}, 4)
    assert result["assigned"] is False


# ---------------------------------------------------------------------------
# Router, CSP and bad input
# ---------------------------------------------------------------------------
def test_router_pipelines_follow_the_master_diagram():
    """The router returns the pipeline of every request type (ANN before Logic/KB)."""
    assert route_request({"request_type": "Navigation_Only"}) == ["Search"]
    assert route_request({"request_type": "Eligibility_Check"}) == ["Logic_KB"]
    assert route_request({"request_type": "Booking_or_Scheduling"}) == ["Logic_KB", "CSP", "Search"]
    assert route_request({"request_type": "Urgent_Service_Request"}) == ["ANN", "Logic_KB", "Search"]
    assert route_request({"request_type": "Full_Service_Request"}) == ["ANN", "Logic_KB", "CSP", "Search"]


def test_csp_schedule_satisfies_every_constraint():
    """The schedule found by the CSP breaks no constraint; 2 slots are not enough."""
    domains = {group: [1, 2, 3, 4] for group in GROUPS}
    solution, _ = solve_csp(GROUPS, domains, CONSTRAINTS)
    assert all(constraint_satisfied(c, solution[c["a"]], solution[c["b"]]) for c in CONSTRAINTS)
    two_slots = {group: [1, 2] for group in GROUPS}
    assert solve_csp(GROUPS, two_slots, CONSTRAINTS)[0] is None


def test_invalid_input_is_reported_not_crashed():
    """Bad requests raise a clear ValueError instead of crashing."""
    bad_requests = [
        {"user_id": "Ali", "role": "Student", "request_type": "Make_Coffee"},
        {"user_id": "Ali", "role": "Visitor", "request_type": "Eligibility_Check", "course": "AI"},
        {"user_id": "Ali", "role": "Student", "request_type": "Navigation_Only",
         "source": "Mars", "destination": "AI_Lab"},
        {"user_id": "Ali", "role": "Student", "request_type": "Urgent_Service_Request"},
        {"user_id": "", "role": "Student", "request_type": "Eligibility_Check", "course": "AI"},
        "not a dictionary",
    ]
    for bad_request in bad_requests:
        try:
            run(bad_request)
        except ValueError:
            continue
        raise AssertionError(f"Not rejected: {bad_request}")


# ---------------------------------------------------------------------------
# Regression tests for the fixes (dates, nan, paths, algorithms, roles, names)
# ---------------------------------------------------------------------------
def booking_request(**changes):
    """
    Build a valid Booking_or_Scheduling request for DrKhan, with optional changes.
    """
    return dict({"user_id": "DrKhan", "role": "Instructor",
                 "request_type": "Booking_or_Scheduling", "resource": "Lab1",
                 "date": "2026-12-01", "time": "10:00"}, **changes)


def urgent_request(**changes):
    """
    Build a valid Urgent_Service_Request for Ali, with optional changes.
    """
    request = {"user_id": "Ali", "role": "Student", "request_type": "Urgent_Service_Request"}
    request.update(URGENT_FIELDS)
    request.update(changes)
    return request


def expect_value_error(raw_request):
    """
    Assert that the request is rejected with a ValueError.
    """
    try:
        run(raw_request)
    except ValueError:
        return
    raise AssertionError(f"Not rejected: {raw_request}")


def test_booking_shows_requested_details():
    """The requested resource, date and time are validated and shown in the answer."""
    final = run(booking_request(time="9:30"))
    assert final["details"] == {"resource": "Lab1", "date": "2026-12-01", "time": "09:30"}
    text = format_final_response(final)
    assert "2026-12-01" in text and "09:30" in text and "Lab1" in text


def test_invalid_booking_date_or_time_is_rejected():
    """Dates and times that are not real are rejected instead of accepted."""
    for bad in [{"date": "banana"}, {"time": "99:99"}, {"date": "2026-02-30"},
                {"time": "25:00"}, {"date": "01/12/2026"}]:
        expect_value_error(booking_request(**bad))


def test_nan_and_inf_distance_are_rejected():
    """nan and inf are not distances; they must never reach the ANN."""
    for bad in ["nan", "inf", "-inf", "NaN", "1e999", float("nan"), float("inf"), "1e9"]:
        expect_value_error(urgent_request(distance=bad))


def test_ann_confidence_is_always_finite():
    """A normal urgent request returns a finite confidence."""
    confidence = run(urgent_request(distance=3.7))["priority"]["confidence"]
    assert confidence == confidence and 0 <= confidence <= 1


def test_dataset_is_found_from_any_working_folder():
    """The ANN trains even when the program is started from another folder."""
    original_folder = os.getcwd()
    try:
        with tempfile.TemporaryDirectory() as other_folder:
            os.chdir(other_folder)
            with contextlib.redirect_stdout(io.StringIO()):
                model = mlp.train_mlp_model()
            assert model is not None
    finally:
        os.chdir(original_folder)


def test_missing_dataset_is_reported_as_ann_problem_not_invalid_input():
    """A missing dataset raises ANNUnavailableError, which is not a ValueError."""
    original_path = mlp.DEFAULT_DATASET_PATH
    mlp.DEFAULT_DATASET_PATH = os.path.join(tempfile.gettempdir(), "no_such_dataset.csv")
    try:
        process_request(urgent_request(), None)
    except ANNUnavailableError as error:
        assert not isinstance(error, ValueError)
    else:
        raise AssertionError("A missing dataset was not reported")
    finally:
        mlp.DEFAULT_DATASET_PATH = original_path


def test_search_algorithm_field_reaches_bfs_ucs_and_astar():
    """The request field chooses BFS, UCS or A*; Auto follows the project policy (A*)."""
    base = {"user_id": "Ali", "role": "Student", "request_type": "Navigation_Only",
            "source": "Admin_Block", "destination": "Cafeteria"}
    routes = {name: run(dict(base, search_algorithm=name))["route"]
              for name in ["BFS", "UCS", "a*", "Auto"]}
    assert routes["BFS"]["algorithm"] == "BFS"
    assert routes["UCS"]["algorithm"] == "UCS"
    assert routes["a*"]["algorithm"] == "A*"
    assert routes["Auto"]["algorithm"] == "A*"
    assert routes["BFS"]["cost"] > routes["UCS"]["cost"] == routes["a*"]["cost"]
    assert run(base)["route"]["algorithm"] == "A*"
    expect_value_error(dict(base, search_algorithm="dijkstra"))


def test_role_must_match_the_knowledge_base():
    """A user cannot claim a role the knowledge base does not give them."""
    assert run(urgent_request(user_id="Sara", role="Staff"))["status"] == "REJECTED"
    assert run(urgent_request(user_id="DrKhan", role="Student"))["status"] == "REJECTED"
    assert run(urgent_request(user_id="DrKhan", role="Instructor"))["status"] == "COMPLETED"
    assert run(urgent_request(user_id="MsNadia", role="Staff"))["status"] == "COMPLETED"
    reason = run(urgent_request(user_id="Sara", role="Staff"))["authorization"]["reason"]
    assert "Role mismatch" in reason and "Student" in reason


def test_names_ignore_case_and_surrounding_spaces():
    """' Ali ', 'ali', 'ai' and 'lab1' are matched to the knowledge base."""
    final = run({"user_id": " ali ", "role": "Student", "request_type": "Eligibility_Check",
                 "course": "ai"})
    assert final["status"] == "COMPLETED" and final["user_id"] == "Ali"
    final = run(booking_request(user_id=" drkhan", resource="lab1"))
    assert final["status"] == "COMPLETED" and final["details"]["resource"] == "Lab1"


def test_other_courses_and_labs_are_known():
    """The knowledge base covers more than AI and Lab1."""
    ask = {"user_id": "Ali", "role": "Student", "request_type": "Eligibility_Check"}
    assert run(dict(ask, course="DataStructures"))["status"] == "COMPLETED"
    refused = run(dict(ask, course="DatabaseSystems"))
    assert refused["status"] == "REJECTED"
    assert "Completed(Ali, DataStructures)" in refused["authorization"]["reason"]
    unknown = run(dict(ask, course="CS999"))
    assert unknown["status"] == "REJECTED" and "not a course known" in unknown["authorization"]["reason"]
    assert run(booking_request(resource="Lab3"))["status"] == "COMPLETED"
    unknown_lab = run(booking_request(resource="Gym"))
    assert unknown_lab["status"] == "REJECTED" and "not a lab known" in unknown_lab["authorization"]["reason"]


def test_request_type_is_not_case_sensitive():
    """'eligibility_check' and 'Eligibility Check' are accepted."""
    for spelling in ["eligibility_check", "ELIGIBILITY CHECK", " Eligibility_Check "]:
        final = run({"user_id": "Ali", "role": "Student", "request_type": spelling, "course": "AI"})
        assert final["request_type"] == "Eligibility_Check"


def test_null_optional_fields_are_ignored():
    """None for an optional field is ignored; None for a required field is an error."""
    final = run(urgent_request(crowd_level=None, distance=None, source=None, destination=None))
    assert final["status"] == "COMPLETED" and final["route"] is None
    expect_value_error(urgent_request(severity=None))


if __name__ == "__main__":
    tests = [(name, function) for name, function in sorted(globals().items())
             if name.startswith("test_") and callable(function)]
    passed = 0
    for name, function in tests:
        try:
            function()
            print("PASS", name)
            passed += 1
        except Exception as error:
            print("FAIL", name, "->", type(error).__name__, error)
    print(f"\n{passed} of {len(tests)} tests passed")
