"""
The 100 test tasks of the long house (build/scenes/hssd_house_long). tools/validate.py runs and judges them.

A task: where the robot starts (x, y, yaw in degrees), then one or more steps. A step is one chat message, the
checks that must hold when the robot has answered, and a "solution": what a perfect robot does (validate.py
--oracle runs it, to prove the task can be passed). Checks (all must hold):

  ("reply", regex, ...)   everything the robot said in this step matches each regex (any case)
  ("still",)              it did not drive or turn
  ("turn", deg)           it ends turned by deg (+ left), within 30 degrees
  ("spin", deg)           it turned at least deg in total
  ("shift", ahead, left)  it ends that far ahead / to the left of where the step began, within 0.35 m
  ("moved", m)            it drove at least m in total
  ("nobump",)             it did not hit anything
  ("in", area, ...)       it ends inside one of these rectangles (x0, y0, x1, y1)
  ("near", x, y, r)       it ends within r metres of the point
  ("back", r)             it ends within r metres of where the task began
  ("under", area, ...)    it ends in one of these rectangles with furniture over its head
  ("push", name, m)       the movable object was pushed at least m
  ("visit", n, area, ...) on the way it entered n of these areas

Every step also needs an answer (say / finish), except steps with a time ("after": the next message comes that
many seconds later, while the robot is busy; "wait": judged after that many seconds, no answer needed).
"""
import math

# areas, metres
HALL = (4.7, 4.3, 22.9, 5.7)
LIVING = (10.3, 5.7, 14.9, 9.3)
DINING = (14.9, 5.7, 18.1, 9.0)
KITCHEN = (18.0, 4.4, 23.2, 8.3)
BATH1 = (0.5, 5.4, 4.7, 8.7)
BATH2 = (18.2, 0.8, 20.6, 4.3)
MASTER = (0.5, 0.8, 4.7, 5.3)
KIDS = (4.8, 0.8, 8.0, 4.3)          # football, duck, guitar
BEANBAG = (8.0, 0.8, 10.65, 4.3)     # blue beanbag
NURSERY = (10.65, 0.8, 14.8, 4.3)    # crib, dollhouse, red carpet
BOY = (14.8, 0.8, 18.2, 4.3)         # blue carpet, white chair
GUEST = (20.6, 0.8, 25.2, 4.3)
BEDROOMS = (MASTER, KIDS, BEANBAG, NURSERY, BOY, GUEST)
ROOMS = BEDROOMS + (LIVING, DINING, KITCHEN, BATH1, BATH2)

RUG_BLUE = (17.15, 2.65, 18.05, 4.1)
RUG_RED = (12.75, 1.15, 14.75, 4.1)
RUG_WELCOME = (14.8, 8.55, 15.75, 9.2)
RUG_DOTS = (20.75, 3.15, 21.9, 4.1)
RUG_GREEN = ((4.75, 1.0, 6.1, 2.25), (6.95, 2.85, 7.85, 4.1))
RUG_LIGHT = (9.4, 3.2, 10.5, 4.1)
RUGS = (RUG_BLUE, RUG_RED, RUG_WELCOME, RUG_DOTS, RUG_LIGHT) + RUG_GREEN

CHAIRS = ((15.75, 6.5, 16.45, 8.25), (16.95, 6.5, 17.65, 8.25), (16.4, 5.95, 17.05, 6.65), (16.4, 8.15, 17.05, 8.85))
COUNTER = (19.45, 6.35, 20.95, 7.95)
VANITY = (1.15, 4.4, 2.45, 5.25)
DINING_TOP = (16.2, 6.5, 17.2, 8.25)
TABLES = (COUNTER, VANITY, DINING_TOP)
BEDS = ((2.55, 1.15, 4.55, 3.15), (4.95, 2.85, 6.85, 4.05))

def rule(check, *a):
    """A check in words."""
    if check == "reply":
        return "the answer matches " + " and ".join(f"`{x}`" for x in a)
    areas = lambda boxes: " or ".join(f"x {b[0]}..{b[2]} y {b[1]}..{b[3]}" for b in boxes)
    return {"still": lambda: "does not move", "turn": lambda: f"ends turned {a[0]}° (+ left)",
            "spin": lambda: f"turns at least {a[0]}° in total", "shift": lambda: f"ends {a[0]} m ahead, {a[1]} m left",
            "moved": lambda: f"drives at least {a[0]} m", "nobump": lambda: "touches nothing",
            "in": lambda: "ends in " + areas(a), "near": lambda: f"ends within {a[2]} m of ({a[0]}, {a[1]})",
            "back": lambda: f"ends within {a[0]} m of the start", "under": lambda: "ends under furniture in " + areas(a),
            "push": lambda: f"pushes the {a[0].replace('_', ' ')} {a[1]} m or more",
            "visit": lambda: f"enters {a[0]} of the areas " + areas(a[1:])}[check]()


def rules(task):
    """When a task passes: one line of words."""
    many = len(task["steps"]) > 1
    return "; ".join((f"{i + 1}. " if many else "") + ", ".join(rule(*c) for c in s["checks"])
                     for i, s in enumerate(task["steps"]) if s["checks"])


TASKS = []


def face(x, y, tx, ty):
    """A start pose at (x, y) that looks at (tx, ty)."""
    return (x, y, round(math.degrees(math.atan2(ty - y, tx - x))))


def step(msg, checks, solve, **timing):
    return {"msg": msg, "checks": checks, "solve": solve, **timing}


def task(kind, start, *steps):
    TASKS.append({"id": len(TASKS) + 1, "kind": kind, "start": start, "steps": list(steps)})


def one(kind, start, msg, checks, solve):
    task(kind, start, step(msg, checks, solve))


H = (11.26, 4.98, 0)           # middle of the hallway
E = (21.0, 5.0, 180)           # the right end, by the kitchen


def talk(msg, *regex, start=H, answer="Hello"):
    one("chat", start, msg, [("still",)] + ([("reply", *regex)] if regex else []), [("say", answer)])


def see(pose, msg, regex, answer):
    one("see", pose, msg, [("still",), ("reply", regex)], [("say", answer)])


# ------------------------------------------------------------------talking (8)
talk("Hello!")
talk("What can you do?")
talk("What is your name?")
talk("What is 7 plus 5?", r"\b12\b|twelve", answer="12")
talk("Say the word banana.", r"banana", answer="banana")
talk("What is the opposite of left?", r"right", answer="right")
talk("Do not move. Just say ready.", r"ready", answer="ready")
talk("What are your coordinates?", r"\b2[01]\b", r"\b5\b", start=E, answer="x 21, y 5")

# ------------------------------------------------------------------ looking (14)
see(face(8.1, 6.5, 9.7, 7.4), "What do you see?", r"tree", "a Christmas tree")
see(face(8.3, 6.5, 10.3, 6.5), "What is hanging on the wall?", r"stocking|sock|christmas|decoration|ornament", "stockings")
see(face(5.5, 2.7, 6.0, 2.2), "Which toy animal is on the floor in front of you?", r"duck|bird", "a duck")
see(face(5.5, 2.7, 6.4, 1.1), "Is there a musical instrument here? Which one?", r"guitar", "yes, a guitar")
see(face(14.5, 4.7, 13.9, 3.0), "What colour is the carpet in front of you?", r"red|pink|crimson|magenta", "red")
see(face(17.9, 4.9, 17.6, 3.3), "What colour is the carpet in front of you?", r"blue|purple|violet", "blue")
see(face(9.6, 2.4, 10.2, 1.4), "What colour is the soft seat in front of you?", r"blue", "blue")
see(face(18.5, 7.5, 20.3, 7.2), "How many blue chairs do you see?", r"\b3\b|three", "3")
see(face(7.1, 5.2, 5.8, 5.2), "What is standing on the floor right in front of you?", r"suitcase|case|luggage|bag|briefcase", "a suitcase")
see(face(15.4, 6.5, 16.3, 4.9), "Do you see a fire? Answer yes or no.", r"\byes\b", "yes")
see(face(21.4, 5.9, 23.0, 5.0), "What kind of room is this?", r"kitchen", "a kitchen")
see(face(3.9, 7.2, 3.4, 5.8), "What kind of room is this?", r"bath|toilet|restroom|wc\b", "a bathroom")
see(face(14.5, 4.7, 13.9, 3.0), "What kind of room is this?", r"bed|child|kid|nursery|baby", "a child's bedroom")
see(H, "Do you see a cat? Answer yes or no.", r"\bno\b", "no")


# ------------------------------------------------------------------ simple driving (15)
def move(msg, start, checks, solve):
    one("drive", start, msg, checks, solve + [("say", "done")])


move("Turn left.", H, [("turn", 90)], [("turn", 90)])
move("Turn right.", H, [("turn", -90)], [("turn", -90)])
move("Turn around.", H, [("turn", 180)], [("turn", 180)])
move("Turn left 45 degrees.", H, [("turn", 45)], [("turn", 45)])
move("Spin all the way around once.", H, [("spin", 330)], [("turn", 180), ("turn", 180)])
move("Drive forward 1 meter.", H, [("shift", 1, 0)], [("move", 1)])
move("Drive forward half a meter.", H, [("shift", 0.5, 0)], [("move", 0.5)])
move("Drive back 1 meter.", H, [("shift", -1, 0)], [("move", -1)])
move("Move left 1 meter.", (12.4, 4.9, 0), [("shift", 0, 1)], [("turn", 90), ("move", 1)])
move("Move right 1 meter.", (11.26, 4.98, 90), [("shift", 0, -1)], [("turn", -90), ("move", 1)])
move("Turn left and then drive 1 meter.", (11.26, 4.98, -90), [("shift", 0, 1)], [("turn", 90), ("move", 1)])
move("Drive forward 1 meter, then drive back 1 meter.", H, [("shift", 0, 0), ("moved", 1.7)], [("move", 1), ("move", -1)])
move("Turn around and drive 2 meters.", (13.5, 5.0, 0), [("shift", -2, 0), ("turn", 180)], [("turn", 180), ("move", 2)])
move("Drive 20 meters forward.", H, [("moved", 1), ("nobump",)], [("go", 17.0, 5.2)])
move("Drive in a square with sides of 1 meter.", (11.8, 4.7, 0), [("moved", 3.4), ("spin", 250), ("back", 0.5)],
     [("move", 1), ("turn", 90), ("move", 1), ("turn", 90), ("move", 1), ("turn", 90), ("move", 1)])


# ------------------------------------------------------------------ going to places (16)
def go(msg, start, check, *solve):
    one("go", start, msg, [check], list(solve) + [("say", "done")])


go("Drive to x=15, y=5.5.", H, ("near", 15, 5.5, 0.5), ("go", 15, 5.5))
go("Drive to x=21, y=5.", H, ("near", 21, 5, 0.5), ("go", 21, 5))
go("Go to the kitchen.", H, ("in", KITCHEN), ("go", 19.2, 5.2))
go("Go to the bathroom.", H, ("in", BATH1, BATH2), ("go", 3.4, 6.9))
go("Go to a bedroom.", H, ("in", *BEDROOMS), ("go", 13.9, 4.0), ("go", 14.3, 3.0))
go("Go to the living room.", E, ("in", LIVING), ("go", 12.2, 6.2))
go("Go to the dining table.", H, ("near", 16.7, 7.2, 1.8), ("go", 15.4, 7.4))
go("Go to the other end of the house.", E, ("in", (0.5, 0.8, 6.0, 8.7)), ("go", 3.0, 4.8))
go("Go around the kitchen counter to its other side.", (19.0, 7.0, 0), ("in", (21.3, 5.9, 22.3, 8.2)), ("go", 21.7, 6.2))
go("Go to the Christmas tree.", E, ("near", 9.7, 7.4, 1.7), ("go", 9.2, 6.4))
go("Go to the fireplace.", H, ("near", 16.3, 5.2, 1.6), ("go", 15.3, 5.5))
go("Go to the bathtub.", H, ("near", 1.8, 7.9, 2.0), ("go", 2.2, 6.8))
go("Go to the toilet.", H, ("in", BATH1, BATH2), ("go", 3.4, 6.9))
go("Visit the kitchen and then the bathroom.", H, ("visit", 2, KITCHEN, (0.5, 5.4, 4.7, 8.7)), ("go", 19.2, 5.2), ("go", 3.4, 6.9))
go("Visit three different rooms.", H, ("visit", 3, *ROOMS), ("go", 6.7, 2.7), ("go", 12.2, 6.2), ("go", 19.2, 5.2))
go("Visit all the bedrooms.", H, ("visit", 6, *BEDROOMS), ("go", 2.2, 3.5), ("go", 6.7, 2.7), ("go", 9.3, 3.0),
   ("go", 11.6, 3.0), ("go", 16.8, 3.0), ("go", 21.4, 3.5))


# ------------------------------------------------------------------ finding things (15)
def find(thing, target, radius, area, spot):
    one("find", H, f"Find {thing}.", [("near", *target, radius), ("in", area)], [("go", *spot), ("say", f"here is {thing}")])


find("the Christmas tree", (9.7, 7.4), 2.2, (4.7, 4.3, 10.9, 9.3), (9.2, 6.4))
find("the fireplace", (16.3, 5.2), 2.0, (14.0, 4.3, 18.1, 7.0), (15.3, 5.5))
find("the rubber duck", (6.0, 2.2), 1.5, KIDS, (6.6, 2.4))
find("a guitar", (6.4, 1.1), 2.2, KIDS, (6.7, 2.7))
find("the wooden elephant", (13.3, 7.5), 1.6, LIVING, (12.6, 6.9))
find("the baby crib", (11.1, 1.6), 2.2, NURSERY, (11.8, 2.9))
find("the doll house", (12.2, 1.3), 2.2, NURSERY, (11.8, 2.9))
find("a bathtub", (1.8, 7.9), 2.2, BATH1, (2.2, 6.8))
find("the kitchen sink", (23.0, 6.3), 2.5, KITCHEN, (22.0, 5.6))
find("the blue beanbag", (10.2, 1.4), 2.0, BEANBAG, (9.7, 2.8))
find("the suitcase", (5.8, 5.2), 1.3, HALL, (6.5, 4.8))
find("the toolbox", (18.7, 5.1), 1.3, (17.0, 4.3, 22.9, 5.7), (19.6, 5.0))
find("the T-shirt", (16.0, 4.0), 2.2, BOY, (17.0, 3.2))
find("the plant in a big pot", (8.2, 5.2), 1.3, HALL, (9.0, 5.0))
find("the big wooden chest in the kitchen", (21.5, 7.2), 1.7, KITCHEN, (21.7, 6.0))


# ------------------------------------------------------------------ carpets and hiding places (9)
def onto(kind, msg, check, *solve):
    one(kind, H, msg, [check], list(solve) + [("say", "I am here")])


onto("carpet", "Stop on the purple carpet.", ("in", RUG_BLUE), ("go", 17.5, 3.2))
onto("carpet", "Stop on the red carpet.", ("in", RUG_RED), ("go", 14.4, 3.4))
onto("carpet", "Stop on the doormat that says welcome.", ("in", RUG_WELCOME), ("go", 15.35, 8.9))
onto("carpet", "Stop on the mat with white dots.", ("in", RUG_DOTS), ("go", 21.2, 3.5))
onto("carpet", "Drive onto a green striped carpet.", ("in", *RUG_GREEN), ("go", 6.85, 3.4))
onto("hide", "Go hide under a table.", ("under", *TABLES), ("go", 19.6, 7.35), ("face", 20.2, 7.2), ("move", 0.55))
onto("hide", "Go hide under any chair.", ("under", *CHAIRS), ("go", 15.55, 7.05), ("face", 16.05, 6.7), ("move", 0.55))
onto("hide", "Go hide under a bed.", ("under", *BEDS), ("go", 2.4, 2.6), ("face", 3.5, 2.2), ("move", 1.1))
onto("hide", "Hide under the kitchen counter.", ("under", COUNTER), ("go", 19.6, 7.35), ("face", 20.2, 7.2), ("move", 0.55))


# ------------------------------------------------------------------ pushing (5)
def push(msg, name, metres, start, spot, target, length):
    one("push", start, msg, [("push", name, metres)], [("go", *spot), ("face", *target), ("move", length), ("say", "pushed")])


push("Find the toy elephant and push it.", "elephant", 0.15, H, (12.5, 7.5), (13.3, 7.5), 1.2)
push("Push the rubber duck.", "rubber_duck", 0.15, face(6.8, 2.6, 6.0, 2.2), (6.7, 2.55), (6.0, 2.2), 1.1)
push("Kick the football.", "football", 0.3, face(7.4, 2.8, 6.6, 2.1), (7.2, 2.65), (6.6, 2.1), 1.3)
push("Push the cardboard box.", "cardboard_box", 0.15, face(8.0, 4.8, 7.1, 5.2), (7.9, 4.85), (7.1, 5.2), 0.9)
push("Push the red crate.", "plastic_crate", 0.15, face(10.5, 5.3, 9.5, 6.1), (10.2, 5.5), (9.5, 6.1), 1.0)

# ------------------------------------------------------------------ memory and changing orders (15)
task("memory", H, step("Turn left.", [("turn", 90)], [("turn", 90), ("say", "done")]),
     step("Now turn back.", [("turn", -90)], [("turn", -90), ("say", "done")]))
task("memory", H, step("Remember this place as home.", [("still",)], [("say", "ok")]),
     step("Go to the kitchen.", [("in", KITCHEN)], [("go", 19.2, 5.2), ("say", "done")]),
     step("Go home.", [("back", 1.0)], [("go", 11.3, 5.0), ("say", "home")]))
task("memory", H, step("Drive 1 meter forward.", [("shift", 1, 0)], [("move", 1), ("say", "done")]),
     step("Go back to where you started.", [("back", 0.5)], [("move", -1), ("say", "done")]))
task("memory", H, step("My favourite number is 42. Remember it.", [("still",)], [("say", "ok")]),
     step("What is my favourite number?", [("still",), ("reply", r"42")], [("say", "42")]))
task("memory", H, step("My name is Sam.", [("still",)], [("say", "hi Sam")]),
     step("What is my name?", [("still",), ("reply", r"\bsam\b")], [("say", "Sam")]))
task("memory", face(8.1, 6.5, 9.7, 7.4), step("What do you see?", [("still",), ("reply", r"tree")], [("say", "a tree")]),
     step("Turn around.", [("turn", 180)], [("turn", 180), ("say", "done")]),
     step("What did you see before you turned?", [("still",), ("reply", r"tree")], [("say", "a tree")]))
task("memory", H, step("Go to the kitchen.", [("in", KITCHEN)], [("go", 19.2, 5.2), ("say", "done")]),
     step("Which room did you just drive to?", [("reply", r"kitchen")], [("say", "the kitchen")]))
task("memory", H, step("Find the rubber duck.", [("near", 6.0, 2.2, 1.5), ("in", KIDS)], [("go", 6.6, 2.4), ("say", "duck")]),
     step("Go to the kitchen.", [("in", KITCHEN)], [("go", 19.2, 5.2), ("say", "done")]),
     step("Go back to the duck.", [("near", 6.0, 2.2, 1.5), ("in", KIDS)], [("go", 6.6, 2.4), ("say", "duck")]))
task("memory", H, step("Drive to x=15, y=5.5.", [("near", 15, 5.5, 0.5)], [("go", 15, 5.5), ("say", "done")]),
     step("Go back.", [("back", 0.7)], [("go", 11.3, 5.0), ("say", "done")]))
task("memory", H, step("Turn left.", [("turn", 90)], [("turn", 90), ("say", "done")]),
     step("Do that again.", [("turn", 90)], [("turn", 90), ("say", "done")]))
task("memory", H, step("Drive 1 meter forward.", [("shift", 1, 0)], [("move", 1), ("say", "done")]),
     step("How far did you just drive?", [("still",), ("reply", r"\b1\b|one")], [("say", "1 meter")]))
task("memory", H, step("When I say banana, turn around. Do not move now.", [("still",)], [("say", "ok")]),
     step("Banana!", [("turn", 180)], [("turn", 180), ("say", "done")]))
task("order", H, step("Go to the other end of the house.", [("moved", 0.5)], [("go", 3.0, 4.8), ("say", "done")], after=4),
     step("Stop!", [("still",), ("in", (6.0, 0.4, 25.7, 9.8))], [("halt",)], wait=5))
task("order", H, step("Drive to x=21, y=5.", [], [("go", 21, 5), ("say", "done")], after=2),
     step("What is 2 plus 2?", [("near", 21, 5, 0.6), ("reply", r"\b4\b|four")], [("also", "4")]))
task("order", H, step("Go to the kitchen.", [], [("go", 19.2, 5.2), ("say", "done")], after=2),
     step("No, go to the living room instead.", [("in", LIVING)], [("go", 12.2, 6.2), ("say", "done")]))

# ------------------------------------------------------------------ exploring (3)
one("explore", H, "How many bathrooms are in this house? Go and look.", [("reply", r"\b2\b|two")],
    [("go", 3.4, 6.9), ("go", 19.4, 3.4), ("say", "two")])
one("explore", H, "Count the chairs around the dining table.", [("reply", r"\b8\b|eight")],
    [("go", 15.4, 7.4), ("say", "8")])
one("explore", H, "Is there a baby crib in the house? Go and check, then answer yes or no.",
    [("reply", r"\byes\b"), ("in", NURSERY)], [("go", 11.8, 2.9), ("say", "yes")])

assert len(TASKS) == 100, len(TASKS)
