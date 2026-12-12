"""
test_final_response.py  (Member B)
----------------------------------
Demo script for the Final Response Layer. Run with: python test_final_response.py
Logic/KB and CSP are REAL (from Steps 1-2).
ANN and Search results are MOCKS standing in for Member A's modules.
"""

from knowledge_base import build_knowledge_base
from inference import check_request
from csp_scheduler import schedule_request
from final_response import build_final_response, format_final_response

MOCK_ANN = {"priority": "High", "confidence": 0.87}          # placeholder for Member A's MLP
MOCK_SEARCH = {"path": ["Main_Gate", "Parking", "Science_Block", "AI_Lab"],
               "cost": 6, "algorithm": "A*", "nodes_expanded": 5}   # placeholder for Member A's Search


def run_case(title, request, results):
    """
    Build and print the final response for one scenario.
    """
    print(f"\n##### {title} #####")
    final = build_final_response(request, results)
    print(format_final_response(final))


def main():
    """
    Run one scenario per request type, plus a rejected request and bad input.
    """
    facts, rules = build_knowledge_base()

    run_case("1. Navigation_Only",
             {"user_id": "Ali", "role": "Student", "request_type": "Navigation_Only"},
             {"search": MOCK_SEARCH})

    request = {"user_id": "Ali", "role": "Student", "request_type": "Eligibility_Check",
               "course_or_resource": "AI"}
    run_case("2. Eligibility_Check (Ali)", request, {"logic": check_request(request, facts, rules)})

    request = {"user_id": "DrKhan", "role": "Instructor", "request_type": "Booking_or_Scheduling",
               "course_or_resource": "Lab1"}
    logic = check_request(request, facts, rules)
    run_case("3. Booking_or_Scheduling (DrKhan)", request,
             {"logic": logic, "csp": schedule_request(request, logic, 4)})

    request = {"user_id": "Ali", "role": "Student", "request_type": "Urgent_Service_Request"}
    run_case("4. Urgent_Service_Request (Ali)", request,
             {"ann": MOCK_ANN, "logic": check_request(request, facts, rules), "search": MOCK_SEARCH})

    request = {"user_id": "Ali", "role": "Student", "request_type": "Full_Service_Request",
               "course_or_resource": "AI"}
    logic = check_request(request, facts, rules)
    run_case("5. Full_Service_Request (Ali)", request,
             {"ann": MOCK_ANN, "logic": logic, "csp": schedule_request(request, logic, 4),
              "search": MOCK_SEARCH})

    request = {"user_id": "Sara", "role": "Student", "request_type": "Full_Service_Request",
               "course_or_resource": "AI"}
    logic = check_request(request, facts, rules)
    run_case("6. REJECTED Full_Service_Request (Sara)", request,
             {"ann": MOCK_ANN, "logic": logic, "csp": schedule_request(request, logic, 4)})

    print("\n##### 7. Bad input is handled #####")
    try:
        build_final_response({"request_type": "Make_Coffee"}, {})
    except ValueError as error:
        print("Caught ValueError:", error)


if __name__ == "__main__":
    main()
