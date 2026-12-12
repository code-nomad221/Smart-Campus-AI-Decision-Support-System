SMART CAMPUS AI DECISION SUPPORT AND AUTOMATION SYSTEM
AL2002 - Artificial Intelligence Lab (Fall 2026)

WHAT IT DOES
A user submits a structured request. Preprocessing validates it, the Router
picks the pipeline, the selected AI modules run, and the Final Response layer
shows ONE combined answer. ANN only predicts priority; Logic/KB decides
whether a request is allowed.

REQUIREMENTS
Python 3.10 or newer, and:  pip install numpy pandas matplotlib scikit-learn pytest
(matplotlib and scikit-learn are only needed by train_eval.py; pytest only for
running test_smart_campus.py with pytest.)

HOW TO RUN  (all files must be in the same folder, dataset.csv included;
             the program finds its files itself, so it can be started from any
             folder, e.g.  python path/to/main.py --demo)
  python main.py --demo      runs 14 sample requests (all 5 request types, a
                             rejected request, invalid requests, BFS / UCS / A*
                             navigation, a wrong role claim) and then compares
                             BFS, UCS and A* on one route; then exits
  python main.py             interactive menu: demo, custom request, show / add
                             knowledge-base facts, compare BFS / UCS / A*

PIPELINES (order of the master diagram)
  Navigation_Only          Search
  Eligibility_Check        Logic/KB
  Booking_or_Scheduling    Logic/KB -> CSP -> (Search if route guidance needed)
  Urgent_Service_Request   ANN -> Logic/KB -> (Search if route guidance needed)
  Full_Service_Request     ANN -> Logic/KB -> CSP -> Search
If Logic/KB rejects a request the pipeline stops and the reason is shown.

REQUEST FIELDS
  always      user_id, role (Student / Instructor / Staff), request_type
              (not case-sensitive: "eligibility_check" works)
  Navigation  source, destination
  Eligibility course
  Booking     resource, date (YYYY-MM-DD, a real date), time (HH:MM, 24 h);
              optional source + destination for route guidance
  Urgent      severity, time_sensitivity; optional crowd_level, distance
              (a finite number from 0 to 1000), source + destination
  Full        course, resource, source, destination, severity, time_sensitivity
  optional    search_algorithm = Auto | BFS | UCS | A*  (any request that
              returns a route). Auto follows the project policy: A* on the
              weighted campus graph. BFS = unweighted (fewest roads),
              UCS = weighted without a heuristic.
  A field set to None or left blank is treated as "not given": optional fields
  are ignored, required fields give an error.

LOGIC / KNOWLEDGE BASE
  * Rules R1-R4 and their facts follow the FOL diagram of the brief
    (Teacher(DrKhan, AI), Instructor(x, y), ...).
  * Rules R5-R9 are extensions so that more than AI and Lab1 work:
    prerequisite-based eligibility (DataStructures, DatabaseSystems), the open
    course ProgrammingFundamentals, labs Lab1-Lab3 for instructors and staff,
    and the lab a course requires. A staff member (MsNadia) exists so the
    optional Staff role can be tried.
  * The role in the request must match the knowledge base: Sara cannot claim
    Staff and DrKhan cannot claim Student.
  * Names are matched ignoring case, surrounding spaces and underscores
    (" ali " = Ali, "ai" = AI, "lab1" = Lab1).

FILES
  Input and preprocessing   preprocessing.py
  Router                    router.py
  ANN                       perceptron.py (binary baseline), mlp.py (final
                            multiclass model), dataset.csv, train_eval.py
  Search                    campus_graph.py, search.py (BFS, UCS, A*)
  Logic / Knowledge Base    knowledge_base.py, inference.py
  CSP scheduler             csp_scheduler.py
  Final response            final_response.py
  Main program              main.py
  Tests                     test_logic.py, test_csp.py, test_final_response.py,
                            test_pipelines.py (all 5 request types and the
                            regression tests, runs without pytest),
                            test_smart_campus.py (preprocessing, logic, search;
                            needs pytest)

SELF-TESTS  (run each one separately; each prints its own results)
  python campus_graph.py   python search.py        python preprocessing.py
  python perceptron.py     python mlp.py           python router.py
  python test_logic.py     python test_csp.py      python test_final_response.py
  python test_pipelines.py python train_eval.py    pytest test_smart_campus.py
Note: knowledge_base.py, inference.py, csp_scheduler.py and final_response.py
only define code, so running them alone prints nothing; use the test_*.py files.

ASSUMPTIONS
  * Users type structured input; the campus map and the knowledge base are
    predefined. Users not in the knowledge base (Ali, Sara, DrKhan and
    MsNadia are defined) are rejected by design; facts can be added from
    the menu.
  * Eligibility is never taken from the user: it is looked up in the
    knowledge base.

LIMITATIONS AND HONEST NOTES  (also to be stated in the report)
  CSP / bookings
  * The CSP always solves the fixed G1-G6 problem of the brief (section 3.5).
    The requested date, time and resource are validated and shown in the
    final response, but they do not change the slot assignment.
  Logic / KB
  * Full_Service_Request checks course eligibility only; the requested lab is
    validated as text but its access is not checked by Logic/KB.
  ANN (all numbers below are printed by train_eval.py)
  * dataset.csv has 40 rows (10 per class). Severity alone predicts 38 of the
    40 labels, so the data is almost a lookup table on severity.
  * Eligibility is 1 in every row, so the model cannot learn from it, and a
    request with Eligibility = 0 (for example Sara) was never seen in training.
  * Held-out MLP accuracy over five seeds ranges from 60% to 100% (average
    80%); with 10 test rows this estimate is very unstable. Seed 42, the one
    used by the system, scored 60% on the held-out split. The deployed model
    is trained on all 40 rows, so it has no held-out score of its own.
  * The Perceptron scores 90% on the test split, but it solves a binary task
    (Urgent or not), so its accuracy cannot be compared with the four-class
    MLP. The majority-class baseline for that test set is 70%.
  * The ANN only predicts priority; it never approves or rejects a request.
