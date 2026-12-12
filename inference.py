"""
inference.py  (Member B)
------------------------
Inference engine for the Logic / Knowledge Base module.

Main public functions:
  forward_chain(facts, rules)   -> all derivable facts + trace of steps
  entails(goal, facts, rules)   -> is the goal provable? + proof steps
  check_request(request, ...)   -> gatekeeper used by the pipeline
  get_eligibility_feature(...)  -> 0/1 value used as ANN feature x7
  canonical_name(name, terms)   -> match a typed name to the knowledge base
                                   (ignores case, spaces and underscores)

IMPORTANT PROJECT RULE: this module (not the ANN) decides if a request
is allowed.
"""

from knowledge_base import is_variable, format_atom, build_knowledge_base


# ---------------------------------------------------------------------------
# Low-level matching helpers
# ---------------------------------------------------------------------------
def unify_atom(pattern, fact, bindings):
    """
    Try to match a pattern atom (may contain ?variables) against a ground
    fact. Returns an extended bindings dict on success, or None on failure.
    Example: pattern ("Enrolled","?x","?y") vs fact ("Enrolled","Ali","AI")
             -> {"?x": "Ali", "?y": "AI"}
    """
    if len(pattern) != len(fact) or pattern[0] != fact[0]:
        return None
    new_bindings = dict(bindings)
    for pattern_term, fact_term in zip(pattern[1:], fact[1:]):
        if is_variable(pattern_term):
            if pattern_term in new_bindings and new_bindings[pattern_term] != fact_term:
                return None
            new_bindings[pattern_term] = fact_term
        elif pattern_term != fact_term:
            return None
    return new_bindings


def match_premises(premises, facts, bindings):
    """
    Generator: yields every variable-binding that makes ALL premises true
    against the known facts (this is the logical AND of the premises).
    """
    if not premises:
        yield bindings
        return
    first_premise, remaining = premises[0], premises[1:]
    for fact in facts:
        extended = unify_atom(first_premise, fact, bindings)
        if extended is not None:
            yield from match_premises(remaining, facts, extended)


def substitute(atom, bindings):
    """
    Replace variables in an atom with their bound values.
    """
    return tuple(bindings.get(term, term) if is_variable(term) else term for term in atom)


# ---------------------------------------------------------------------------
# Forward chaining and entailment
# ---------------------------------------------------------------------------
def forward_chain(facts, rules):
    """
    Apply rules repeatedly until no new fact can be derived.
    Returns (all_known_facts, trace). Each trace step is a dict:
        {"rule": "R3", "from": [premise facts], "derived": new_fact}
    """
    known_facts = set(facts)
    trace = []
    something_new = True
    while something_new:
        something_new = False
        for rule in rules:
            for bindings in list(match_premises(rule["premises"], known_facts, {})):
                new_fact = substitute(rule["conclusion"], bindings)
                if new_fact not in known_facts:
                    known_facts.add(new_fact)
                    used = [substitute(p, bindings) for p in rule["premises"]]
                    trace.append({"rule": rule["name"], "from": used, "derived": new_fact})
                    something_new = True
    return known_facts, trace


def extract_proof(goal, trace):
    """
    From the full trace, keep only the steps needed to prove the goal
    (so the explanation is short and relevant).
    """
    derived_by = {step["derived"]: step for step in trace}
    proof, seen = [], set()

    def collect(atom):
        """
        Add the step that derived this atom (and, first, the steps for its
        premises) to the proof list. Facts given at the start need no step.
        """
        if atom in seen or atom not in derived_by:
            return
        seen.add(atom)
        step = derived_by[atom]
        for premise in step["from"]:
            collect(premise)
        proof.append(step)

    collect(goal)
    return proof


def entails(goal, facts, rules):
    """
    Check whether KB |= goal using forward chaining.
    Returns (is_entailed, known_facts, proof_steps).
    """
    known_facts, trace = forward_chain(facts, rules)
    return goal in known_facts, known_facts, extract_proof(goal, trace)


def find_missing_premises(premises, facts, bindings):
    """
    Walk through the premises of a rule in order and return the premises that
    no known fact can satisfy, as (position, grounded_premise) pairs.
    Variables that an earlier premise already bound are carried into the later
    premises, so a missing premise is shown with real names, e.g.
    Completed(Ali, DataStructures).
    """
    candidates = [bindings]
    missing = []
    for position, premise in enumerate(premises):
        extended = []
        for candidate in candidates:
            for fact in facts:
                result = unify_atom(premise, fact, candidate)
                if result is not None:
                    extended.append(result)
        if extended:
            candidates = extended
        else:
            missing.append((position, substitute(premise, candidates[0])))
    return missing


def explain_failure(goal, known_facts, rules):
    """
    Explain WHY a goal could not be proven. Every rule that could conclude
    the goal is checked; the explanation names the rule that came CLOSEST
    to firing and the premise facts it is missing. Closest means: fewest
    missing premises, then the rule that got furthest through its premises
    before failing, then the earliest rule.
    """
    sorted_facts = sorted(known_facts)
    best = None            # (missing_count, -first_missing_position, rule_index, rule, missing)
    for index, rule in enumerate(rules):
        bindings = unify_atom(rule["conclusion"], goal, {})
        if bindings is None:
            continue
        missing = find_missing_premises(rule["premises"], sorted_facts, bindings)
        if not missing:
            continue
        candidate = (len(missing), -missing[0][0], index, rule, missing)
        if best is None or candidate[:3] < best[:3]:
            best = candidate
    if best is None:
        return f"No rule in the knowledge base can conclude {format_atom(goal)}."
    rule, missing = best[3], best[4]
    missing_text = ", ".join(format_atom(atom) for _, atom in missing)
    return f"Rule {rule['name']} ({rule['text']}) failed: missing {missing_text}"


# ---------------------------------------------------------------------------
# Name matching: make the typed names match the knowledge base
# ---------------------------------------------------------------------------
ROLE_PREDICATES = ("Student", "Instructor", "Staff")


def name_key(text):
    """
    Reduce a name to a comparison key: lower case, without spaces, underscores
    or hyphens.  "Data Structures", "data_structures" and "DataStructures"
    all give the same key.
    """
    return "".join(ch for ch in str(text).lower() if ch not in " _-")


def knowledge_base_terms(facts, rules):
    """
    Collect every individual / constant the knowledge base knows about
    (the arguments of the facts and the constants written inside the rules).
    Predicate names and variables are not included.
    """
    terms = set()
    for fact in facts:
        terms.update(str(term) for term in fact[1:])
    for rule in rules:
        for atom in list(rule["premises"]) + [rule["conclusion"]]:
            terms.update(term for term in atom[1:] if not is_variable(term))
    return terms


def canonical_name(name, terms):
    """
    Return the spelling used by the knowledge base for a typed name.
    An exact match wins; otherwise a unique match that ignores case, spaces
    and underscores is used ("ai" -> "AI", " ali " -> "Ali"). A name that is
    not known (or is ambiguous) is returned stripped but unchanged, so Logic/KB
    can reject it with a clear message.
    """
    name = str(name).strip()
    if name in terms:
        return name
    matches = {term for term in terms if name_key(term) == name_key(name)}
    return matches.pop() if len(matches) == 1 else name


def get_user_roles(user, known_facts):
    """
    Return the sorted roles (Student / Instructor / Staff) that the knowledge
    base establishes for this user. The facts may have any number of arguments
    (the diagram uses Instructor(x, y)), only the first argument is the user.
    """
    return sorted({fact[0] for fact in known_facts
                   if fact[0] in ROLE_PREDICATES and len(fact) >= 2 and fact[1] == user})


# ---------------------------------------------------------------------------
# Gatekeeper used by the Request Router
# ---------------------------------------------------------------------------
def build_goal(request):
    """
    Decide which logical goal must be proven for this request type.
      Eligibility_Check / Full_Service_Request -> Eligible(user, course)
      Booking_or_Scheduling                    -> UsesLab(user, resource)
      Urgent_Service_Request                   -> no goal of its own: the user
                                                  only needs a valid role
                                                  (checked in check_request)
    Returns a list of alternative goals (any ONE proven is enough).
    """
    user = request["user_id"]
    target = request.get("course_or_resource")
    request_type = request["request_type"]

    if request_type in ("Eligibility_Check", "Full_Service_Request"):
        return [("Eligible", user, target)]
    if request_type == "Booking_or_Scheduling":
        return [("UsesLab", user, target)]
    if request_type == "Urgent_Service_Request":
        return []
    raise ValueError(f"Logic/KB does not handle request type '{request_type}'.")


def reject(reason):
    """
    Build the standard 'request not allowed' answer of the gatekeeper.
    """
    return {"allowed": False, "reason": reason, "rules_used": [], "trace": []}


def check_request(request, facts=None, rules=None):
    """
    Gatekeeper. Takes the request dict and returns:
        {"allowed": bool, "reason": str, "rules_used": list, "trace": list}
    If allowed is False the pipeline must stop and show the reason.

    Steps: (1) typed names are matched to the knowledge base (case-, space-
    and underscore-insensitive); (2) if the request states a role, the
    knowledge base must establish that role for the user; (3) the goal of the
    request type must be entailed (Urgent requests only need a valid role).
    """
    if facts is None or rules is None:
        facts, rules = build_knowledge_base()

    known_facts, trace = forward_chain(facts, rules)
    terms = knowledge_base_terms(facts, rules)

    try:
        request = dict(request)
        request["user_id"] = canonical_name(request["user_id"], terms)
        target = request.get("course_or_resource")
        if target is not None and str(target).strip() != "":
            request["course_or_resource"] = canonical_name(target, terms)
        goals = build_goal(request)
    except KeyError as error:
        return reject(f"Invalid request for logic check: missing field {error}.")
    except ValueError as error:
        return reject(f"Invalid request for logic check: {error}")

    user = request["user_id"]
    request_type = request["request_type"]
    roles = get_user_roles(user, known_facts)

    # Step 2: the role stated in the request must match the knowledge base
    claimed_role = request.get("role")
    if claimed_role is not None:
        claimed_role = next((role for role in ROLE_PREDICATES
                             if role.lower() == str(claimed_role).strip().lower()),
                            str(claimed_role).strip())
        if claimed_role not in roles:
            if not roles:
                return reject(f"User '{user}' has no recognised role in the knowledge base.")
            return reject(f"Role mismatch: '{user}' claims to be {claimed_role}, but the "
                          f"knowledge base only establishes: {', '.join(roles)}.")

    # Step 3a: Urgent requests only need a recognised role
    if request_type == "Urgent_Service_Request":
        if not roles:
            return reject(f"User '{user}' has no recognised role in the knowledge base.")
        role = claimed_role if claimed_role is not None else roles[0]
        role_fact = next(fact for fact in sorted(known_facts)
                         if fact[0] == role and len(fact) >= 2 and fact[1] == user)
        proof = extract_proof(role_fact, trace)
        return {"allowed": True,
                "reason": f"{format_atom(role_fact)} is entailed by the knowledge base.",
                "rules_used": [step["rule"] for step in proof], "trace": proof}

    # Step 3b: the goal of the request type must be entailed
    target = request.get("course_or_resource")
    if target is None or str(target).strip() == "":
        needed = "resource" if request_type == "Booking_or_Scheduling" else "course"
        return reject(f"Invalid request for logic check: a {needed} is required.")

    for goal in goals:
        if goal in known_facts:
            proof = extract_proof(goal, trace)
            rules_used = [step["rule"] for step in proof]
            reason = f"{format_atom(goal)} is entailed by the knowledge base."
            return {"allowed": True, "reason": reason, "rules_used": rules_used, "trace": proof}

    # Not proven: say whether the course / lab is simply unknown
    if request_type == "Booking_or_Scheduling" and ("Lab", target) not in known_facts:
        known_labs = sorted(fact[1] for fact in known_facts if fact[0] == "Lab")
        return reject(f"Resource '{target}' is not a lab known to the knowledge base "
                      f"(known labs: {', '.join(known_labs)}).")
    if request_type != "Booking_or_Scheduling" and ("Course", target) not in known_facts:
        known_courses = sorted(fact[1] for fact in known_facts if fact[0] == "Course")
        return reject(f"Course '{target}' is not a course known to the knowledge base "
                      f"(known courses: {', '.join(known_courses)}).")

    return reject(explain_failure(goals[0], known_facts, rules))


def get_eligibility_feature(request, facts=None, rules=None):
    """
    Return 1 if the user is eligible/authorized for the request, else 0.
    This becomes feature x7 (Eligibility) of the ANN input vector.
    """
    result = check_request(request, facts, rules)
    return 1 if result["allowed"] else 0
