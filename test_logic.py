"""
test_logic.py  (Member B)
-------------------------
Demo script for the Logic / Knowledge Base module.
Run it with:  python test_logic.py
It prints the knowledge base, the full forward-chaining trace, and the
gatekeeper decision for several sample requests.
"""

from knowledge_base import build_knowledge_base, add_fact, format_atom
from inference import forward_chain, check_request, get_eligibility_feature


def show_knowledge_base(facts, rules):
    """
    Print all starting facts and rules of the knowledge base.
    """
    print("=" * 60)
    print("KNOWLEDGE BASE")
    print("=" * 60)
    print("Facts:")
    for fact in sorted(facts):
        print("  ", format_atom(fact))
    print("Rules:")
    for rule in rules:
        print(f"   {rule['name']}: {rule['text']}")


def show_forward_chaining(facts, rules):
    """
    Print every new fact derived by forward chaining, with the rule used.
    """
    print("\n" + "=" * 60)
    print("FORWARD CHAINING TRACE")
    print("=" * 60)
    _, trace = forward_chain(facts, rules)
    for step_number, step in enumerate(trace, start=1):
        premises = " AND ".join(format_atom(p) for p in step["from"])
        print(f"  Step {step_number}: [{step['rule']}] {premises}  =>  {format_atom(step['derived'])}")


def show_request_decision(request, facts, rules):
    """
    Run the gatekeeper on one request and print the decision,
    reason, rules used and proof steps.
    """
    result = check_request(request, facts, rules)
    status = "ALLOWED" if result["allowed"] else "REJECTED"
    print(f"\nRequest: {request['user_id']} | {request['request_type']} | {request.get('course_or_resource')}")
    print(f"  Decision   : {status}")
    print(f"  Reason     : {result['reason']}")
    print(f"  Rules used : {result['rules_used']}")
    print(f"  ANN feature x7 (Eligibility): {get_eligibility_feature(request, facts, rules)}")
    for step in result["trace"]:
        premises = " AND ".join(format_atom(p) for p in step["from"])
        print(f"    proof: [{step['rule']}] {premises} => {format_atom(step['derived'])}")


def main():
    """
    Build the KB, show it, then test the gatekeeper on sample requests.
    """
    facts, rules = build_knowledge_base()
    show_knowledge_base(facts, rules)
    show_forward_chaining(facts, rules)

    print("\n" + "=" * 60)
    print("GATEKEEPER DECISIONS")
    print("=" * 60)
    sample_requests = [
        {"user_id": "Ali", "request_type": "Eligibility_Check", "course_or_resource": "AI"},
        {"user_id": "Sara", "request_type": "Eligibility_Check", "course_or_resource": "AI"},
        {"user_id": "DrKhan", "request_type": "Booking_or_Scheduling", "course_or_resource": "Lab1"},
        {"user_id": "Sara", "request_type": "Booking_or_Scheduling", "course_or_resource": "Lab1"},
        {"user_id": "Ghost", "request_type": "Urgent_Service_Request", "course_or_resource": None},
        # --- added scenarios: role check, name matching, more courses and labs ---
        {"user_id": "Sara", "role": "Staff", "request_type": "Urgent_Service_Request"},
        {"user_id": "DrKhan", "role": "Instructor", "request_type": "Urgent_Service_Request"},
        {"user_id": " ali ", "request_type": "Eligibility_Check", "course_or_resource": "ai"},
        {"user_id": "Ali", "request_type": "Eligibility_Check", "course_or_resource": "DataStructures"},
        {"user_id": "Ali", "request_type": "Eligibility_Check", "course_or_resource": "DatabaseSystems"},
        {"user_id": "DrKhan", "request_type": "Booking_or_Scheduling", "course_or_resource": "Lab3"},
        {"user_id": "Ali", "request_type": "Booking_or_Scheduling", "course_or_resource": "Gym"},
    ]
    for request in sample_requests:
        show_request_decision(request, facts, rules)

    print("\n" + "=" * 60)
    print("ADDING A NEW FACT: Completed(Sara, ProgrammingFundamentals)")
    print("=" * 60)
    add_fact(facts, "Completed", "Sara", "ProgrammingFundamentals")
    show_request_decision(sample_requests[1], facts, rules)


if __name__ == "__main__":
    main()
