"""
knowledge_base.py  (Member B)
-----------------------------
Stores the First-Order-Logic (FOL) knowledge base of the Smart Campus system.

Representation used everywhere in the project:
  * A fact is a tuple:  (predicate, arg1, arg2, ...)
        Example:  ("Enrolled", "Ali", "AI")   means  Enrolled(Ali, AI)
  * A variable is a string that starts with '?'   (e.g. "?x")
  * A rule is a dict with:
        name        -> short id such as "R1"
        text        -> human readable form (used in explanations)
        premises    -> list of atoms that must ALL be true (logical AND)
        conclusion  -> the atom that becomes true

The facts and rules R1-R4 follow the FOL diagram of the project brief
(section 3.4), including its two-argument form Teacher(DrKhan, AI) and
Instructor(x, y).  Rules R5-R9 are extensions that let the system answer
for courses and labs other than AI and Lab1 (see the comments below).
"""

# ---------------------------------------------------------------------------
# Ground facts (things we know are true about specific people / things)
# ---------------------------------------------------------------------------
INITIAL_FACTS = [
    # --- facts of the FOL diagram in the project brief --------------------
    ("Teacher", "DrKhan", "AI"),
    ("Student", "Ali"),
    ("Student", "Sara"),
    ("Enrolled", "Ali", "AI"),
    ("Completed", "Ali", "ProgrammingFundamentals"),

    # --- extension: one staff member so the optional Staff role can be used
    ("Staff", "MsNadia"),

    # --- extension: the courses and labs the system knows about -----------
    ("Course", "AI"),
    ("Course", "ProgrammingFundamentals"),
    ("Course", "DataStructures"),
    ("Course", "DatabaseSystems"),
    ("Lab", "Lab1"),
    ("Lab", "Lab2"),
    ("Lab", "Lab3"),

    # Course prerequisites: Prerequisite(course, required_course)
    ("Prerequisite", "DataStructures", "ProgrammingFundamentals"),
    ("Prerequisite", "DatabaseSystems", "DataStructures"),
    # A course with no prerequisite is open to every student
    ("OpenCourse", "ProgrammingFundamentals"),
    # The lab that a course needs: RequiresLab(course, lab)
    ("RequiresLab", "DataStructures", "Lab2"),
]

# ---------------------------------------------------------------------------
# Rules (general statements; variables like ?x match any individual)
# ---------------------------------------------------------------------------
RULES = [
    # --- rules R1-R4 of the FOL diagram ------------------------------------
    {
        "name": "R1",
        "text": "Teacher(x, y) -> Instructor(x, y)",
        "premises": [("Teacher", "?x", "?y")],
        "conclusion": ("Instructor", "?x", "?y"),
    },
    {
        "name": "R2",
        "text": "Enrolled(x, y) -> UsesLab(x, Lab1)",
        "premises": [("Enrolled", "?x", "?y")],
        "conclusion": ("UsesLab", "?x", "Lab1"),
    },
    {
        "name": "R3",
        "text": "Student(x) AND Completed(x, ProgrammingFundamentals) -> Eligible(x, AI)",
        "premises": [("Student", "?x"), ("Completed", "?x", "ProgrammingFundamentals")],
        "conclusion": ("Eligible", "?x", "AI"),
    },
    {
        "name": "R4",
        "text": "Instructor(x, y) -> UsesLab(x, Lab1)",
        "premises": [("Instructor", "?x", "?y")],
        "conclusion": ("UsesLab", "?x", "Lab1"),
    },

    # --- extension rules (general versions so other courses/labs work) -----
    {
        "name": "R5",
        "text": "Student(x) AND Prerequisite(c, p) AND Completed(x, p) -> Eligible(x, c)",
        "premises": [("Student", "?x"), ("Prerequisite", "?c", "?p"),
                     ("Completed", "?x", "?p")],
        "conclusion": ("Eligible", "?x", "?c"),
    },
    {
        "name": "R6",
        "text": "Student(x) AND OpenCourse(c) -> Eligible(x, c)",
        "premises": [("Student", "?x"), ("OpenCourse", "?c")],
        "conclusion": ("Eligible", "?x", "?c"),
    },
    {
        "name": "R7",
        "text": "Instructor(x, y) AND Lab(l) -> UsesLab(x, l)",
        "premises": [("Instructor", "?x", "?y"), ("Lab", "?l")],
        "conclusion": ("UsesLab", "?x", "?l"),
    },
    {
        "name": "R8",
        "text": "Staff(x) AND Lab(l) -> UsesLab(x, l)",
        "premises": [("Staff", "?x"), ("Lab", "?l")],
        "conclusion": ("UsesLab", "?x", "?l"),
    },
    {
        "name": "R9",
        "text": "Enrolled(x, c) AND RequiresLab(c, l) -> UsesLab(x, l)",
        "premises": [("Enrolled", "?x", "?c"), ("RequiresLab", "?c", "?l")],
        "conclusion": ("UsesLab", "?x", "?l"),
    },
]


def is_variable(term):
    """
    Return True if the given term is a logic variable (starts with '?').
    """
    return isinstance(term, str) and term.startswith("?")


def format_atom(atom):
    """
    Convert an atom tuple into readable text.
    Example: ("Enrolled", "Ali", "AI") -> "Enrolled(Ali, AI)"
    """
    return f"{atom[0]}({', '.join(atom[1:])})"


def build_knowledge_base():
    """
    Return a fresh copy of (facts_set, rules_list) so callers can add
    facts without modifying the original lists in this file.
    """
    return set(INITIAL_FACTS), list(RULES)


def add_fact(facts, predicate, *arguments):
    """
    Add a new fact to the given facts set.
    Example: add_fact(facts, "Student", "Bilal")
    """
    if not predicate or any(not str(arg).strip() for arg in arguments):
        raise ValueError("A fact needs a predicate and non-empty arguments.")
    facts.add((predicate,) + tuple(arguments))
