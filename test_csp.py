"""
test_csp.py  (Member B)
-----------------------
Demo script for the CSP Scheduler. Run with:  python test_csp.py
Shows: successful schedule, comparison of search strategies,
a failing case (too few slots) and the Logic-gate rule.
"""

from csp_scheduler import (GROUPS, CONSTRAINTS, solve_csp, schedule_request)


def print_result(title, result):
    """
    Print the outcome of schedule_request() in a readable form.
    """
    print(f"\n--- {title} ---")
    print("Assigned:", result["assigned"])
    if result["assigned"]:
        for group, slot_text in result["assignment"].items():
            print(f"  {group} -> {slot_text}")
    else:
        for line in result["conflicts"][:2]:
            print("  ", line)


def compare_strategies(number_of_slots):
    """
    Run the search with different combinations of techniques on the same
    problem and print how much work each one did.
    MRV/DH = which variable first, LCV = which value first,
    FC = forward checking (prune neighbour domains).
    """
    print(f"\n=== Strategy comparison ({number_of_slots} slots) ===")
    domains = {g: list(range(1, number_of_slots + 1)) for g in GROUPS}
    options = [
        ("Plain backtracking", False, False, False, False),
        ("MRV only", True, False, False, False),
        ("DH only", False, False, True, False),
        ("LCV only", False, False, False, True),
        ("Forward checking only", False, True, False, False),
        ("MRV + FC", True, True, False, False),
        ("MRV + DH + FC", True, True, True, False),
        ("MRV + DH + LCV + FC (all)", True, True, True, True),
    ]
    for name, use_mrv, use_fc, use_dh, use_lcv in options:
        solution, stats = solve_csp(GROUPS, domains, CONSTRAINTS, use_mrv=use_mrv,
                                    use_forward_checking=use_fc, use_degree=use_dh,
                                    use_lcv=use_lcv)
        print(f"  {name:<28} solved={solution is not None}  "
              f"values tried={stats['nodes_tried']:>3}  backtracks={stats['backtracks']:>3}")


def main():
    """
    Run all CSP demonstrations.
    """
    approved = {"allowed": True, "reason": "ok", "rules_used": []}
    rejected = {"allowed": False, "reason": "not eligible", "rules_used": []}
    request = {"user_id": "Ali", "request_type": "Booking_or_Scheduling"}

    print("CONSTRAINTS:")
    for constraint in CONSTRAINTS:
        print("  ", constraint["label"])

    print_result("4 slots, Logic approved", schedule_request(request, approved, 4))
    compare_strategies(4)
    print_result("2 slots (impossible)", schedule_request(request, approved, 2))
    print_result("Logic REJECTED the request", schedule_request(request, rejected, 4))


if __name__ == "__main__":
    main()
