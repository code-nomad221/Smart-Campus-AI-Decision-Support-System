"""
csp_scheduler.py  (Member B)
----------------------------
CSP Scheduler of the Smart Campus system.

Problem (from the CSP diagram):
  Variables  : groups G1..G6
  Domains    : time slots 1..N
  Constraints: not-equal edges, precedence (G4 before G3),
               examiner clash (G1 != G3), supervisor clash (G2 != G5)

Solver: backtracking search with optional MRV / degree heuristic (variable
ordering), LCV (value ordering) and forward checking (domain pruning).

IMPORTANT PROJECT RULE: CSP must only run AFTER Logic/KB has allowed
the request. schedule_request() enforces this.
"""

GROUPS = ["G1", "G2", "G3", "G4", "G5", "G6"]

# kind "neq"    : value(a) != value(b)
# kind "before" : value(a) <  value(b)   (a must be scheduled earlier than b)
CONSTRAINTS = [
    {"a": "G1", "b": "G2", "kind": "neq", "label": "G1 != G2"},
    {"a": "G1", "b": "G4", "kind": "neq", "label": "G1 != G4"},
    {"a": "G2", "b": "G4", "kind": "neq", "label": "G2 != G4"},
    {"a": "G3", "b": "G5", "kind": "neq", "label": "G3 != G5"},
    {"a": "G3", "b": "G6", "kind": "neq", "label": "G3 != G6"},
    {"a": "G5", "b": "G6", "kind": "neq", "label": "G5 != G6"},
    {"a": "G4", "b": "G3", "kind": "before", "label": "G4 < G3 (precedence)"},
    {"a": "G1", "b": "G3", "kind": "neq", "label": "G1 != G3 (examiner clash)"},
    {"a": "G2", "b": "G5", "kind": "neq", "label": "G2 != G5 (supervisor clash)"},
]

SLOT_LABELS = {1: "09:00-10:00", 2: "10:00-11:00", 3: "11:00-12:00",
               4: "12:00-13:00", 5: "14:00-15:00", 6: "15:00-16:00"}


# ---------------------------------------------------------------------------
# Constraint checking
# ---------------------------------------------------------------------------
def constraint_satisfied(constraint, value_a, value_b):
    """
    Check one constraint for a pair of values (value of 'a', value of 'b').
    """
    if constraint["kind"] == "neq":
        return value_a != value_b
    if constraint["kind"] == "before":
        return value_a < value_b
    raise ValueError(f"Unknown constraint kind: {constraint['kind']}")


def is_consistent(variable, value, assignment, constraints):
    """
    Return True if giving 'variable' this value breaks no constraint with
    the variables that are already assigned.
    """
    for constraint in constraints:
        if constraint["a"] == variable and constraint["b"] in assignment:
            if not constraint_satisfied(constraint, value, assignment[constraint["b"]]):
                return False
        elif constraint["b"] == variable and constraint["a"] in assignment:
            if not constraint_satisfied(constraint, assignment[constraint["a"]], value):
                return False
    return True


# ---------------------------------------------------------------------------
# Heuristics and pruning
# ---------------------------------------------------------------------------
def select_variable(unassigned, domains, constraints, use_mrv, use_degree=False):
    """
    Choose the next variable to assign.
    MRV (Minimum Remaining Values): the variable with the fewest legal values.
    DH (Degree Heuristic): the variable involved in the most constraints with
    other unassigned variables (used as the tie-breaker for MRV, or alone).
    With neither heuristic: simply the first unassigned variable.
    """
    def degree(variable):
        """
        Count the constraints between this variable and other unassigned ones.
        """
        return sum(1 for c in constraints
                   if (c["a"] == variable and c["b"] in unassigned)
                   or (c["b"] == variable and c["a"] in unassigned))

    if use_mrv and use_degree:
        return min(unassigned, key=lambda v: (len(domains[v]), -degree(v)))
    if use_mrv:
        return min(unassigned, key=lambda v: len(domains[v]))
    if use_degree:
        return max(unassigned, key=degree)
    return unassigned[0]


def order_values(variable, domains, assignment, constraints, use_lcv):
    """
    Decide the order in which the values of a variable are tried.
    LCV (Least Constraining Value): try first the value that removes the
    fewest options from the neighbouring unassigned variables.
    Without LCV the values are tried in their normal order.
    """
    values = list(domains[variable])

    if not use_lcv:
        return values

    def options_removed(value):
        """
        Count how many neighbour values this value would rule out.
        """
        removed = 0
        for constraint in constraints:
            if constraint["a"] == variable and constraint["b"] not in assignment:
                other = constraint["b"]
                removed += sum(1 for v in domains[other]
                               if not constraint_satisfied(constraint, value, v))
            elif constraint["b"] == variable and constraint["a"] not in assignment:
                other = constraint["a"]
                removed += sum(1 for v in domains[other]
                               if not constraint_satisfied(constraint, v, value))
        return removed

    return sorted(values, key=lambda value: (options_removed(value), value))


def forward_check(variable, value, domains, assignment, constraints, stats):
    """
    After assigning variable=value, remove neighbour values that would now
    violate a constraint. Returns the pruned copy of the domains, or None
    if some neighbour ends up with an EMPTY domain (dead end).
    """
    new_domains = {name: list(values) for name, values in domains.items()}
    new_domains[variable] = [value]
    for constraint in constraints:
        if constraint["a"] == variable:
            other, other_is_b = constraint["b"], True
        elif constraint["b"] == variable:
            other, other_is_b = constraint["a"], False
        else:
            continue
        if other in assignment:
            continue
        if other_is_b:
            kept = [v for v in new_domains[other] if constraint_satisfied(constraint, value, v)]
        else:
            kept = [v for v in new_domains[other] if constraint_satisfied(constraint, v, value)]
        new_domains[other] = kept
        if not kept:
            stats["wipeouts"][other] = stats["wipeouts"].get(other, 0) + 1
            return None
    return new_domains


# ---------------------------------------------------------------------------
# Backtracking search
# ---------------------------------------------------------------------------
def backtrack(assignment, domains, variables, constraints, use_mrv,
              use_forward_checking, stats, use_degree=False, use_lcv=False):
    """
    Recursive backtracking search. Returns a complete assignment dict,
    or None if no conflict-free assignment exists from this state.
    Optional improvements: MRV / DH (variable order), LCV (value order)
    and forward checking (domain pruning).
    """
    if len(assignment) == len(variables):
        return assignment

    unassigned = [v for v in variables if v not in assignment]
    variable = select_variable(unassigned, domains, constraints, use_mrv, use_degree)

    for value in order_values(variable, domains, assignment, constraints, use_lcv):
        stats["nodes_tried"] += 1
        if not is_consistent(variable, value, assignment, constraints):
            continue
        assignment[variable] = value
        next_domains = domains
        if use_forward_checking:
            next_domains = forward_check(variable, value, domains, assignment, constraints, stats)
        if next_domains is not None:
            result = backtrack(assignment, next_domains, variables, constraints,
                               use_mrv, use_forward_checking, stats, use_degree, use_lcv)
            if result is not None:
                return result
        del assignment[variable]          # undo = backtrack
        stats["backtracks"] += 1
    return None


def solve_csp(variables, domains, constraints, use_mrv=True,
              use_forward_checking=True, use_degree=True, use_lcv=True):
    """
    Solve the CSP. Returns (assignment_or_None, stats_dict).
    By default every technique of the project diagram is on:
    MRV + DH (variable order), LCV (value order) and forward checking.
    stats has: nodes_tried, backtracks, wipeouts (domain wipe-out counts).
    """
    stats = {"nodes_tried": 0, "backtracks": 0, "wipeouts": {}}
    start_domains = {v: list(domains[v]) for v in variables}
    solution = backtrack({}, start_domains, variables, constraints, use_mrv,
                         use_forward_checking, stats, use_degree, use_lcv)
    return solution, stats


# ---------------------------------------------------------------------------
# Public entry point used by the pipeline
# ---------------------------------------------------------------------------
def schedule_request(request, logic_result, number_of_slots=4):
    """
    Pipeline entry point. Refuses to run unless Logic/KB allowed the request.
    Returns {"assigned": bool, "assignment": dict, "conflicts": list,
             "stats": dict}  (matches the shared interface).
    """
    if not logic_result or not logic_result.get("allowed", False):
        return {"assigned": False, "assignment": {},
                "conflicts": ["CSP was not run: Logic/KB did not approve the request."],
                "stats": {}}

    if not isinstance(number_of_slots, int) or number_of_slots < 1:
        raise ValueError("number_of_slots must be a positive integer.")

    domains = {group: list(range(1, number_of_slots + 1)) for group in GROUPS}
    solution, stats = solve_csp(GROUPS, domains, CONSTRAINTS)

    if solution is None:
        hardest = max(stats["wipeouts"], key=stats["wipeouts"].get) if stats["wipeouts"] else "unknown"
        conflicts = [f"No valid assignment exists with {number_of_slots} slot(s).",
                     f"Most conflicted group: {hardest}."] + [c["label"] for c in CONSTRAINTS]
        return {"assigned": False, "assignment": {}, "conflicts": conflicts, "stats": stats}

    readable = {group: f"Slot {slot} ({SLOT_LABELS.get(slot, 'extra slot')})"
                for group, slot in sorted(solution.items())}
    return {"assigned": True, "assignment": readable, "conflicts": [],
            "stats": stats, "raw_slots": dict(sorted(solution.items()))}
