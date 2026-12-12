"""
Smart Campus AI Decision Support and Automation System
Module: Input Preprocessing
Purpose: Validate and prepare incoming user requests.
"""

import math
from datetime import datetime


# ==========================================
# 1. ACCEPTED VALUES
# ==========================================

VALID_ROLES = ["Student", "Instructor", "Staff"]

VALID_REQUEST_TYPES = [
    "Navigation_Only",
    "Eligibility_Check",
    "Booking_or_Scheduling",
    "Urgent_Service_Request",
    "Full_Service_Request"
]

VALID_LOCATIONS = [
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

LOCATION_MAPPING = {location.lower(): location for location in VALID_LOCATIONS}

REQUEST_TYPE_MAPPING = {
    request_type.lower(): request_type for request_type in VALID_REQUEST_TYPES
}

# Optional request field "search_algorithm": which route algorithm to use.
# "Auto" follows the project policy (A* for the weighted campus graph).
SEARCH_ALGORITHM_MAPPING = {
    "auto": "Auto",
    "bfs": "BFS",
    "ucs": "UCS",
    "a*": "A*",
    "astar": "A*",
    "a_star": "A*"
}

# Distances in the dataset are between 0.5 and 7. Anything above this limit
# is far outside what the ANN has seen and is rejected as a typing mistake.
MAX_DISTANCE = 1000


# ==========================================
# 2. SMALL VALIDATION HELPERS
# ==========================================

def is_blank(value):
    """
    Return True if a value is missing: None, or text with only spaces.
    """
    return value is None or (isinstance(value, str) and value.strip() == "")


def normalize_location(value, field):
    """
    Convert a typed location ("main gate", "AI_LAB") into the official
    campus location name. Raises ValueError if it is not a campus location.
    """
    if not isinstance(value, str):
        raise ValueError(f"{field.title()} location must be text!")

    key = value.strip().lower().replace(" ", "_")
    location = LOCATION_MAPPING.get(key)

    if location is None:
        raise ValueError(f"Invalid {field} location!")

    return location


def normalize_date(value):
    """
    Check a booking date and return it as YYYY-MM-DD.
    Raises ValueError for text that is not a real calendar date.
    """
    try:
        parsed_date = datetime.strptime(str(value).strip(), "%Y-%m-%d")
    except ValueError:
        raise ValueError("Date must be a real calendar date in YYYY-MM-DD format!")

    return parsed_date.strftime("%Y-%m-%d")


def normalize_time(value):
    """
    Check a booking time and return it as HH:MM (24-hour clock).
    Raises ValueError for text that is not a valid time of day.
    """
    try:
        parsed_time = datetime.strptime(str(value).strip(), "%H:%M")
    except ValueError:
        raise ValueError("Time must be a valid 24-hour time in HH:MM format!")

    return parsed_time.strftime("%H:%M")


def parse_distance(value):
    """
    Convert a distance to a float and check it is a finite, non-negative,
    realistic number. nan and inf are rejected: they are not distances and
    would make the ANN output meaningless values.
    Raises ValueError otherwise.
    """
    try:
        distance = float(value)
    except (ValueError, TypeError):
        raise ValueError("Distance must be a valid number!")

    if not math.isfinite(distance):
        raise ValueError("Distance must be a valid number!")

    if distance < 0:
        raise ValueError("Distance cannot be negative!")

    if distance > MAX_DISTANCE:
        raise ValueError(f"Distance is unrealistically large (maximum {MAX_DISTANCE})!")

    return distance


# ==========================================
# 3. VALIDATE REQUEST
# ==========================================

def validate_request(request):
    """
    Validate the incoming request and normalize its values.

    Checks required fields, role, request type, locations, booking date
    and time, severity, time sensitivity, crowd level, distance and the
    optional search algorithm. Fields that are None or blank are treated as
    "not given": optional ones are ignored, required ones raise an error.

    Returns:
        The cleaned and validated request dictionary.
    """

    if not isinstance(request, dict):
        raise ValueError("Request must be a dictionary!")

    # Work on a copy to preserve the original request, and leave out every
    # field that is None or blank (optional fields are then simply ignored).
    request = {
        key: value for key, value in request.items() if not is_blank(value)
    }

    # Step 1: Check required basic fields
    for field in ["user_id", "role", "request_type"]:
        if field not in request:
            raise ValueError(f"{field} is required!")

    # Step 2: Normalize basic values
    request["user_id"] = str(request["user_id"]).strip()

    if not isinstance(request["role"], str):
        raise ValueError("Role must be text!")

    if not isinstance(request["request_type"], str):
        raise ValueError("Request type must be text!")

    request["role"] = request["role"].strip().title()

    # "eligibility_check", "Eligibility Check" and "ELIGIBILITY_CHECK" all work
    request_type_key = request["request_type"].strip().lower().replace(" ", "_")
    request["request_type"] = REQUEST_TYPE_MAPPING.get(
        request_type_key,
        request["request_type"].strip()
    )

    # Step 3: Validate user role
    if request["role"] not in VALID_ROLES:
        raise ValueError("Invalid user role!")

    # Step 4: Validate request type
    request_type = request["request_type"]

    if request_type not in VALID_REQUEST_TYPES:
        raise ValueError("Invalid request type!")

    # Step 5: Validate navigation locations
    if request_type == "Navigation_Only":

        for field in ["source", "destination"]:

            if field not in request:
                raise ValueError(f"{field.title()} location is required!")

            request[field] = normalize_location(request[field], field)

    # Step 6: Validate eligibility request
    if request_type == "Eligibility_Check":

        if "course" not in request:
            raise ValueError("Course information is required!")

        request["course"] = str(request["course"]).strip()

    # Step 7: Validate booking request (date and time are checked in Step 11)
    if request_type == "Booking_or_Scheduling":

        for field in ["resource", "date", "time"]:

            if field not in request:
                raise ValueError(f"{field} is required for booking!")

        request["resource"] = str(request["resource"]).strip()

    # Step 8: Validate full-service request
    if request_type == "Full_Service_Request":

        for field in ["course", "resource", "source", "destination"]:

            if field not in request:
                raise ValueError(
                    f"{field} is required for full-service requests!"
                )

        request["course"] = str(request["course"]).strip()
        request["resource"] = str(request["resource"]).strip()

        for field in ["source", "destination"]:
            request[field] = normalize_location(request[field], field)

    # Step 9: Requests that use the ANN need severity and time sensitivity
    if request_type in ["Urgent_Service_Request", "Full_Service_Request"]:

        for field in ["severity", "time_sensitivity"]:

            if field not in request:
                raise ValueError(f"{field} is required for {request_type}!")

    # Step 10: Optional route guidance for booking and urgent requests.
    # If a source or destination is given, both are required and validated.
    if request_type in ["Booking_or_Scheduling", "Urgent_Service_Request"]:

        if "source" in request or "destination" in request:

            for field in ["source", "destination"]:

                if field not in request:
                    raise ValueError(
                        f"{field.title()} location is required for route guidance!"
                    )

                request[field] = normalize_location(request[field], field)

    # Step 11: Validate booking date and time (whenever they are given)
    if "date" in request:
        request["date"] = normalize_date(request["date"])

    if "time" in request:
        request["time"] = normalize_time(request["time"])

    # Step 12: Validate severity
    if "severity" in request:

        valid_severity = ["Low", "Medium", "High", "Critical"]

        if not isinstance(request["severity"], str):
            raise ValueError("Severity must be text!")

        request["severity"] = request["severity"].strip().title()

        if request["severity"] not in valid_severity:
            raise ValueError("Invalid severity level!")

    # Step 13: Validate time sensitivity
    if "time_sensitivity" in request:

        valid_time_sensitivity = ["Low", "Medium", "High", "Immediate"]

        if not isinstance(request["time_sensitivity"], str):
            raise ValueError("Time sensitivity must be text!")

        request["time_sensitivity"] = (
            request["time_sensitivity"].strip().title()
        )

        if request["time_sensitivity"] not in valid_time_sensitivity:
            raise ValueError("Invalid time sensitivity level!")

    # Step 14: Validate crowd level
    if "crowd_level" in request:

        valid_crowd_levels = ["Low", "Medium", "High"]

        if not isinstance(request["crowd_level"], str):
            raise ValueError("Crowd level must be text!")

        request["crowd_level"] = request["crowd_level"].strip().title()

        if request["crowd_level"] not in valid_crowd_levels:
            raise ValueError("Invalid crowd level!")

    # Step 15: Validate distance (finite, non-negative, realistic)
    if "distance" in request:
        request["distance"] = parse_distance(request["distance"])

    # Step 16: Validate the optional search algorithm
    if "search_algorithm" in request:

        if not isinstance(request["search_algorithm"], str):
            raise ValueError("Search algorithm must be text!")

        algorithm_key = request["search_algorithm"].strip().lower()

        if algorithm_key not in SEARCH_ALGORITHM_MAPPING:
            raise ValueError(
                "Invalid search algorithm! Use Auto, BFS, UCS or A*."
            )

        request["search_algorithm"] = SEARCH_ALGORITHM_MAPPING[algorithm_key]

    # Eligibility is never taken from the user: it is looked up from the
    # Logic/KB module later in the pipeline.
    request["eligibility"] = 0

    return request


# ==========================================
# 4. ENCODE REQUEST FOR THE ANN
# ==========================================

def encode_request(request):
    """
    Convert categorical request information into numerical values.

    Creates a fixed seven-feature input list for the ANN.

    Feature order:
        Role, RequestType, Severity, TimeSensitivity,
        CrowdLevel, Distance, Eligibility

    Returns:
        Dictionary containing encoded values and ANN features.
    """

    # Step 1: Define encoding mappings
    role_mapping = {
        "Student": 0,
        "Instructor": 1,
        "Staff": 2
    }

    request_type_mapping = {
        "Navigation_Only": 0,
        "Eligibility_Check": 1,
        "Booking_or_Scheduling": 2,
        "Urgent_Service_Request": 3,
        "Full_Service_Request": 4
    }

    severity_mapping = {
        "Low": 0,
        "Medium": 1,
        "High": 2,
        "Critical": 3
    }

    time_mapping = {
        "Low": 0,
        "Medium": 1,
        "High": 2,
        "Immediate": 3
    }

    crowd_mapping = {
        "Low": 0,
        "Medium": 1,
        "High": 2
    }

    # Step 2: Validate required encoded categories
    if request.get("role") not in role_mapping:
        raise ValueError("Invalid or missing role for ANN encoding!")

    if request.get("request_type") not in request_type_mapping:
        raise ValueError("Invalid or missing request type for ANN encoding!")

    # Step 3: Validate optional categories (a missing or None value means Low)
    severity = request.get("severity") or "Low"
    time_sensitivity = request.get("time_sensitivity") or "Low"
    crowd_level = request.get("crowd_level") or "Low"

    if severity not in severity_mapping:
        raise ValueError("Invalid severity for ANN encoding!")

    if time_sensitivity not in time_mapping:
        raise ValueError("Invalid time sensitivity for ANN encoding!")

    if crowd_level not in crowd_mapping:
        raise ValueError("Invalid crowd level for ANN encoding!")

    # Step 4: Validate distance (a missing or None value means 0)
    distance_value = request.get("distance")
    distance = parse_distance(0 if distance_value is None else distance_value)

    # Step 5: Validate eligibility
    eligibility = request.get("eligibility", 0)

    if eligibility not in [0, 1]:
        raise ValueError("Eligibility must be either 0 or 1!")

    # Step 6: Convert request values
    encoded_request = {
        "role": role_mapping[request["role"]],
        "request_type": request_type_mapping[request["request_type"]],
        "severity": severity_mapping[severity],
        "time_sensitivity": time_mapping[time_sensitivity],
        "crowd_level": crowd_mapping[crowd_level],
        "distance": distance,
        "eligibility": eligibility
    }

    # Step 7: Prepare fixed seven ANN features
    ann_features = [
        encoded_request["role"],
        encoded_request["request_type"],
        encoded_request["severity"],
        encoded_request["time_sensitivity"],
        encoded_request["crowd_level"],
        encoded_request["distance"],
        encoded_request["eligibility"]
    ]

    encoded_request["ann_features"] = ann_features

    return encoded_request


# Run tests only when this file is executed directly
if __name__ == "__main__":

    # Test 1: Valid navigation request
    sample_request = {
        "user_id": "STU001",
        "role": "student",
        "request_type": "Navigation_Only",
        "source": "main_gate",
        "destination": "ai_lab",
        "severity": "High",
        "time_sensitivity": "Immediate",
        "crowd_level": "Medium",
        "distance": 3.7
    }

    try:
        cleaned_request = validate_request(sample_request)

        print("\n--- Validated Request ---")
        print(cleaned_request)

        encoded_result = encode_request(cleaned_request)

        print("\n--- Encoded Request ---")
        print(encoded_result)

        print("\n--- ANN Features ---")
        print(encoded_result["ann_features"])

    except ValueError as error:
        print("Validation Error:", error)

    # Test 2: Missing source location
    print("\n--- Missing Source Test ---")

    invalid_request = {
        "user_id": "STU002",
        "role": "Student",
        "request_type": "Navigation_Only",
        "destination": "AI_Lab"
    }

    try:
        validate_request(invalid_request)

    except ValueError as error:
        print("Expected Error:", error)

    # Test 3: Missing Full Service resource
    print("\n--- Full Service Validation Test ---")

    invalid_full_request = {
        "user_id": "Ali",
        "role": "Student",
        "request_type": "Full_Service_Request",
        "course": "AI",
        "source": "Main_Gate",
        "destination": "AI_Lab"
    }

    try:
        validate_request(invalid_full_request)

    except ValueError as error:
        print("Expected Error:", error)

    # Test 4: Booking date and time, distance, null fields, request type case
    print("\n--- Date / Time / Distance / Null / Case Tests ---")

    booking_base = {
        "user_id": " DrKhan ",
        "role": "Instructor",
        "request_type": "booking_or_scheduling",
        "resource": "Lab1",
        "date": "2026-12-01",
        "time": "9:30"
    }

    cleaned_booking = validate_request(booking_base)
    print("Valid booking :", cleaned_booking["user_id"], cleaned_booking["request_type"],
          cleaned_booking["date"], cleaned_booking["time"])

    bad_inputs = [
        ("bad date", dict(booking_base, date="banana")),
        ("impossible date", dict(booking_base, date="2026-02-30")),
        ("bad time", dict(booking_base, time="99:99")),
        ("distance nan", dict(sample_request, distance="nan")),
        ("distance inf", dict(sample_request, distance="inf")),
        ("distance huge", dict(sample_request, distance="1e9")),
    ]

    for label, bad_request in bad_inputs:
        try:
            validate_request(bad_request)
            print(f"{label:<16}: NOT REJECTED (unexpected)")
        except ValueError as error:
            print(f"{label:<16}: rejected -> {error}")

    null_request = dict(sample_request, crowd_level=None, distance=None, severity=None)
    print("null optional fields ignored:", "crowd_level" not in validate_request(null_request))
