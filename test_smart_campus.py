
"""
test_smart_campus.py
--------------------
Automated tests for the Smart Campus AI Decision
Support and Automation System.

Modules tested:
1. Input Preprocessing
2. ANN Feature Encoding
3. Logic/KB Authorization
4. Campus Search Algorithms
"""

import pytest

from preprocessing import validate_request, encode_request
from inference import check_request
from search import bfs_search, ucs_search, astar_search, compare_search_algorithms


# ==========================================
# 1. PREPROCESSING TESTS
# ==========================================

def test_valid_navigation_request():
    """Test validation of a correct navigation request."""

    request = {
        "user_id": "STU001",
        "role": "Student",
        "request_type": "Navigation_Only",
        "source": "Main_Gate",
        "destination": "AI_Lab"
    }

    result = validate_request(request)

    assert result["user_id"] == "STU001"
    assert result["source"] == "Main_Gate"
    assert result["destination"] == "AI_Lab"


def test_missing_source():
    """Test rejection when source location is missing."""

    request = {
        "user_id": "STU001",
        "role": "Student",
        "request_type": "Navigation_Only",
        "destination": "AI_Lab"
    }

    with pytest.raises(ValueError):
        validate_request(request)


def test_invalid_role():
    """Test rejection of an unsupported user role."""

    request = {
        "user_id": "STU001",
        "role": "Visitor",
        "request_type": "Eligibility_Check",
        "course": "AI"
    }

    with pytest.raises(ValueError):
        validate_request(request)


# ==========================================
# 2. ANN FEATURE ENCODING TESTS
# ==========================================

def test_feature_encoding():
    """Test that preprocessing generates seven ANN features."""

    request = {
        "user_id": "STU001",
        "role": "Student",
        "request_type": "Navigation_Only",
        "source": "Main_Gate",
        "destination": "AI_Lab",
        "severity": "High",
        "time_sensitivity": "Immediate",
        "crowd_level": "Medium",
        "distance": 3.7
    }

    # Validate the request
    cleaned = validate_request(request)

    # Encode the validated request
    encoded = encode_request(cleaned)

    # Extract the seven ANN features
    features = encoded["ann_features"]

    assert len(features) == 7
    assert features[0] == 0
    assert features[1] == 0
    assert encoded["distance"] == 3.7


# ==========================================
# 3. LOGIC / KB TESTS
# ==========================================

def test_authorized_student():
    """Test approval of a recognized eligible student."""

    request = {
        "user_id": "Ali",
        "request_type": "Eligibility_Check",
        "course_or_resource": "AI"
    }

    result = check_request(request)

    assert result["allowed"] is True


def test_unknown_user_rejected():
    """Test rejection of a user not recognized by the KB."""

    request = {
        "user_id": "UnknownUser",
        "request_type": "Eligibility_Check",
        "course_or_resource": "AI"
    }

    result = check_request(request)

    assert result["allowed"] is False


# ==========================================
# 4. CAMPUS SEARCH TESTS
# ==========================================

def test_bfs_search():
    """Test BFS navigation between campus locations."""

    result = bfs_search("Main_Gate", "AI_Lab")

    assert result["path"][0] == "Main_Gate"
    assert result["path"][-1] == "AI_Lab"
    assert result["algorithm"] == "BFS"


def test_ucs_search():
    """Test UCS navigation between campus locations."""

    result = ucs_search("Main_Gate", "AI_Lab")

    assert result["path"][0] == "Main_Gate"
    assert result["path"][-1] == "AI_Lab"
    assert result["algorithm"] == "UCS"


def test_astar_search():
    """Test A* navigation between campus locations."""

    result = astar_search("Main_Gate", "AI_Lab")

    assert result["path"][0] == "Main_Gate"
    assert result["path"][-1] == "AI_Lab"
    assert result["algorithm"] == "A*"


def test_same_location():
    """Test navigation when source and destination are identical."""

    result = astar_search("Library", "Library")

    assert result["path"] == ["Library"]
    assert result["cost"] == 0


# ==========================================
# 5. PREPROCESSING: DATE, TIME, DISTANCE, NULLS, CASE
# ==========================================

BOOKING = {
    "user_id": "DrKhan",
    "role": "Instructor",
    "request_type": "Booking_or_Scheduling",
    "resource": "Lab1",
    "date": "2026-12-01",
    "time": "10:00"
}

URGENT = {
    "user_id": "Ali",
    "role": "Student",
    "request_type": "Urgent_Service_Request",
    "severity": "High",
    "time_sensitivity": "High"
}


def test_valid_booking_date_and_time_are_normalised():
    """Test that a valid date and time are accepted and written as YYYY-MM-DD and HH:MM."""

    result = validate_request(dict(BOOKING, time="9:30"))

    assert result["date"] == "2026-12-01"
    assert result["time"] == "09:30"


def test_invalid_booking_date_or_time_rejected():
    """Test rejection of dates and times that are not real."""

    for change in [{"date": "banana"}, {"time": "99:99"}, {"date": "2026-02-30"},
                   {"time": "24:00"}, {"date": "12/01/2026"}]:

        with pytest.raises(ValueError):
            validate_request(dict(BOOKING, **change))


def test_nan_and_infinite_distance_rejected():
    """Test that nan, inf and absurdly large distances never pass validation."""

    for bad_distance in ["nan", "inf", "-inf", "1e999", float("nan"), float("inf"), "1e9", -1, "abc"]:

        with pytest.raises(ValueError):
            validate_request(dict(URGENT, distance=bad_distance))


def test_encode_request_rejects_nan_distance():
    """Test that the encoder is also protected against nan, if called directly."""

    cleaned = validate_request(dict(URGENT, distance=2.0))
    cleaned["distance"] = float("nan")

    with pytest.raises(ValueError):
        encode_request(cleaned)


def test_request_type_is_case_insensitive():
    """Test that request types are accepted in any case."""

    for spelling in ["eligibility_check", "ELIGIBILITY_CHECK", "Eligibility Check"]:

        result = validate_request({
            "user_id": "Ali", "role": "Student",
            "request_type": spelling, "course": "AI"
        })

        assert result["request_type"] == "Eligibility_Check"


def test_none_optional_fields_are_ignored():
    """Test that None for an optional field is ignored, but not for a required one."""

    result = validate_request(dict(URGENT, crowd_level=None, distance=None, source=None))

    assert "crowd_level" not in result
    assert "distance" not in result

    with pytest.raises(ValueError):
        validate_request(dict(URGENT, severity=None))


def test_user_id_is_trimmed():
    """Test that spaces around the user id are removed."""

    assert validate_request(dict(URGENT, user_id="  Ali "))["user_id"] == "Ali"


def test_search_algorithm_field_is_normalised():
    """Test that the optional search_algorithm field is validated and normalised."""

    base = {"user_id": "Ali", "role": "Student", "request_type": "Navigation_Only",
            "source": "Main_Gate", "destination": "AI_Lab"}

    assert validate_request(dict(base, search_algorithm="bfs"))["search_algorithm"] == "BFS"
    assert validate_request(dict(base, search_algorithm="astar"))["search_algorithm"] == "A*"

    with pytest.raises(ValueError):
        validate_request(dict(base, search_algorithm="dijkstra"))


# ==========================================
# 6. LOGIC / KB: ROLES, NAMES, MORE COURSES AND LABS
# ==========================================

def logic_allowed(**request):
    """Run the gatekeeper on a request and return only the allowed flag."""

    return check_request(request)["allowed"]


def test_role_is_checked_against_knowledge_base():
    """Test that a claimed role must match the knowledge base."""

    base = {"request_type": "Urgent_Service_Request"}

    assert logic_allowed(user_id="Sara", role="Student", **base) is True
    assert logic_allowed(user_id="Sara", role="Staff", **base) is False
    assert logic_allowed(user_id="DrKhan", role="Student", **base) is False
    assert logic_allowed(user_id="DrKhan", role="Instructor", **base) is True
    assert logic_allowed(user_id="MsNadia", role="Staff", **base) is True


def test_logic_names_ignore_case_and_spaces():
    """Test that user and course names are matched to the knowledge base."""

    assert logic_allowed(user_id=" ali ", request_type="Eligibility_Check",
                         course_or_resource="ai") is True
    assert logic_allowed(user_id="drkhan", request_type="Booking_or_Scheduling",
                         course_or_resource="lab1") is True


def test_logic_knows_more_courses_and_labs():
    """Test eligibility and lab access beyond AI and Lab1."""

    ask = {"request_type": "Eligibility_Check"}

    assert logic_allowed(user_id="Ali", course_or_resource="DataStructures", **ask) is True
    assert logic_allowed(user_id="Ali", course_or_resource="DatabaseSystems", **ask) is False

    book = {"request_type": "Booking_or_Scheduling"}

    assert logic_allowed(user_id="DrKhan", course_or_resource="Lab3", **book) is True
    assert logic_allowed(user_id="Ali", course_or_resource="Lab3", **book) is False
    assert logic_allowed(user_id="Ali", course_or_resource="Gym", **book) is False


def test_logic_rejection_reasons_are_clear():
    """Test that rejection reasons name the real cause."""

    reason = check_request({"user_id": "Ali", "request_type": "Eligibility_Check",
                            "course_or_resource": "DatabaseSystems"})["reason"]
    assert "Completed(Ali, DataStructures)" in reason

    reason = check_request({"user_id": "Ali", "request_type": "Eligibility_Check",
                            "course_or_resource": "CS999"})["reason"]
    assert "not a course known" in reason

    reason = check_request({"user_id": "Sara", "role": "Staff",
                            "request_type": "Urgent_Service_Request"})["reason"]
    assert "Role mismatch" in reason


def test_logic_missing_fields_are_rejected_not_crashed():
    """Test that incomplete requests are rejected with a message instead of crashing."""

    assert logic_allowed(request_type="Eligibility_Check", course_or_resource="AI") is False
    assert logic_allowed(user_id="Ali", request_type="Eligibility_Check") is False


# ==========================================
# 7. SEARCH: ALL THREE ALGORITHMS ON ONE ROUTE
# ==========================================

def test_compare_search_algorithms():
    """Test that BFS finds fewest roads while UCS and A* find the cheapest route."""

    bfs, ucs, astar = compare_search_algorithms("Admin_Block", "Cafeteria")

    assert [bfs["algorithm"], ucs["algorithm"], astar["algorithm"]] == ["BFS", "UCS", "A*"]
    assert ucs["cost"] == astar["cost"] < bfs["cost"]
    assert astar["nodes_expanded"] <= ucs["nodes_expanded"]
