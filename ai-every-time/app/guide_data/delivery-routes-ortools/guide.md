## Introduction: 7 pm, Rain, and Every Order at Once

Every evening in Bangkok there is a moment when the dinner rush, the traffic and the weather all arrive together. Orders pile up, riders are already out, and then the first drops hit the visor. A good dispatch system doesn't panic. It looks at what has been delivered, what is still in the boxes and what just came in, and it re-plans, one rider at a time.

Under the hood, it is solving a **vehicle routing problem** (VRP): which vehicle visits which stops, in what order, so the total cost is lowest while every rule is respected. Fifteen stops shared between three riders already gives more possible plans than you could check in a lifetime, so we use a solver with good heuristics instead.

This tutorial builds one step by step with **Google OR-Tools**, the free, open-source optimisation library, on a toy version of my evening: one kitchen, three riders and 15 orders on a Bangkok-style street grid. You will:

1. Turn locations into a travel-time matrix.
2. Solve a basic route plan for three riders.
3. Add box capacities, so nobody carries more than fits.
4. Add delivery time windows, so food arrives when the customer wants it.
5. Re-plan at 18:25 when rain slows everyone down and two new orders arrive.
6. Tune the solver settings that actually matter, and decide when a plan is good enough.
7. Wrap the solver as a tool an AI agent can call.

You need basic Python and a terminal. Every output below came from running the code with OR-Tools 9.15 and Python 3.13 in December 2026; your routes may differ slightly. Mai pen rai, let's ride.

## Setting Up

OR-Tools is a normal pip package with the solver compiled inside:

```bash
mkdir routes && cd routes
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install ortools==9.15.6755
python -c "import ortools; print(ortools.__version__)"
```

We import two things from `ortools.constraint_solver`: `pywrapcp` (the model, index manager and search parameters) and `routing_enums_pb2` (the strategy names), the same imports as the official [OR-Tools routing guide](https://developers.google.com/optimization/routing).

## The Toy City

For learning, a grid is perfect: every location is a pair of block numbers `(x, y)`, the kitchen sits at `(4, 4)`, and travel is the **Manhattan distance** (blocks across plus blocks up). A block is about 400 metres, roughly 2 minutes by motorbike in evening traffic. Every hand-over takes 3 minutes: park, find the condo lobby, hand over, take the photo.

Save this as `data.py`:

```python
# data.py: a toy Bangkok evening. Grid blocks are about 400 m; times are minutes after 18:00.
KITCHEN = (4, 4)
ORDERS = [  # (x, y, bags, earliest, latest)
    (1, 8, 2, 0, 40), (2, 6, 1, 10, 40), (0, 3, 3, 0, 30), (1, 1, 1, 20, 60),
    (3, 0, 2, 0, 45), (5, 1, 1, 15, 50), (7, 0, 2, 30, 70), (8, 2, 1, 0, 35),
    (9, 5, 3, 20, 60), (7, 4, 1, 0, 25), (8, 8, 2, 25, 70), (6, 9, 1, 10, 50),
    (4, 7, 2, 0, 30), (5, 6, 1, 30, 60), (2, 4, 2, 0, 25),
]
NUM_RIDERS = 3
CAPACITY = 9           # bags per rider box
MIN_PER_BLOCK = 2      # motorbike in evening traffic
SERVICE_MIN = 3        # park, hand over, take a photo

POINTS = [KITCHEN] + [(x, y) for x, y, *_ in ORDERS]
BAGS = [0] + [b for _, _, b, _, _ in ORDERS]
WINDOWS = [(0, 120)] + [(e, l) for *_, e, l in ORDERS]

def travel_matrix(points, min_per_block=MIN_PER_BLOCK):
    """Minutes between every pair of points, Manhattan distance on the grid."""
    return [[(abs(a[0] - b[0]) + abs(a[1] - b[1])) * min_per_block for b in points] for a in points]
```

Notice:

- **Node 0 is the kitchen**; order 1 becomes node 1 and so on. Routing code talks in node numbers.
- **Times are whole minutes after 18:00.** OR-Tools works with integers: use seconds or metres for precision, never floats.
- **Time windows**: `(30, 70)` means "not before 18:30, not after 19:10" (a customer still on the train home).
- **The box holds 9 bags** and there are 25 bags in total, so three riders can carry everything, only just.

In production, `travel_matrix` would call a routing engine once for all pairs and cache the result. The solver only needs `matrix[i][j]`, the cost from node `i` to node `j`.

## Step 1: A Basic Route Plan

A basic VRP has an **index manager** (your node numbers to the solver's indices), a **routing model** and a **cost** for every move. Save this as `step1.py`:

```python
from ortools.constraint_solver import pywrapcp, routing_enums_pb2
from data import POINTS, NUM_RIDERS, travel_matrix

matrix = travel_matrix(POINTS)
manager = pywrapcp.RoutingIndexManager(len(matrix), NUM_RIDERS, 0)
routing = pywrapcp.RoutingModel(manager)

def travel(from_index, to_index):
    i, j = manager.IndexToNode(from_index), manager.IndexToNode(to_index)
    return matrix[i][j]

transit = routing.RegisterTransitCallback(travel)
routing.SetArcCostEvaluatorOfAllVehicles(transit)

# Without this, one rider takes everything: the cheapest total is a single long loop.
routing.AddDimension(transit, 0, 200, True, "Distance")
routing.GetDimensionOrDie("Distance").SetGlobalSpanCostCoefficient(100)

params = pywrapcp.DefaultRoutingSearchParameters()
params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
params.time_limit.FromSeconds(5)

solution = routing.SolveWithParameters(params)

def print_routes(manager, routing, solution):
    total = 0
    for rider in range(NUM_RIDERS):
        index = routing.Start(rider)
        stops, minutes = [], 0
        while not routing.IsEnd(index):
            stops.append(manager.IndexToNode(index))
            nxt = solution.Value(routing.NextVar(index))
            minutes += routing.GetArcCostForVehicle(index, nxt, rider)
            index = nxt
        stops.append(manager.IndexToNode(index))
        print(f"Rider {rider}: {' -> '.join(map(str, stops))}  ({minutes} min riding)")
        total += minutes
    print(f"Total riding: {total} min")

if solution:
    print_routes(manager, routing, solution)
else:
    print("No solution found")
```

Run it:

```bash
python step1.py
```

```text
Rider 0: 0 -> 10 -> 8 -> 9 -> 11 -> 14 -> 0  (44 min riding)
Rider 1: 0 -> 6 -> 7 -> 5 -> 4 -> 3 -> 15 -> 0  (44 min riding)
Rider 2: 0 -> 2 -> 1 -> 12 -> 13 -> 0  (40 min riding)
Total riding: 128 min
```

Every order visited once, every route starting and ending at the kitchen. The parts that trip people up:

### Indices are not nodes

The solver adds indices for each vehicle's start and end, so its numbers don't match yours. Use `manager.IndexToNode(index)` in callbacks and when printing, `manager.NodeToIndex(node)` when you set a rule on a node. Forget it and routes look almost right, the worst kind of wrong.

### The callback is how the solver asks for costs

`RegisterTransitCallback(travel)` hands the solver a function it calls millions of times. A list lookup is fine; a web API call inside it is not.

### Why the "Distance" dimension?

Try deleting the two `Distance` lines and running again. The total drops to 100 minutes, but rider 2 takes all 15 orders while the other two sit at the kitchen scrolling their phones. Mathematically that is cheapest, because a single long loop avoids extra trips out of the kitchen; in real life the last customer waits over an hour and a half, before you even count the hand-overs. A **dimension** is a running total along each route (distance, time, load). `SetGlobalSpanCostCoefficient(100)` charges for the gap between the longest and shortest route, the simplest fairness rule there is.

### Reading the route

Start at `routing.Start(rider)`, follow `solution.Value(routing.NextVar(index))` and stop when `routing.IsEnd(index)` is true. Every OR-Tools printer is this loop.

## Step 2: Riders Have Boxes, Boxes Have Limits

In step 1, rider 1 visits nodes 6, 7, 5, 4, 3 and 15: 11 bags in a box that holds 9. Someone is riding with two bags of som tam on their lap. Capacity is another dimension, counting bags. Make a copy called `step2.py`, change the import line to `from data import POINTS, BAGS, NUM_RIDERS, CAPACITY, travel_matrix` and add this block just before `params = ...`:

```python
def bags(from_index):
    return BAGS[manager.IndexToNode(from_index)]

bags_cb = routing.RegisterUnaryTransitCallback(bags)
routing.AddDimensionWithVehicleCapacity(
    bags_cb,
    0,                         # no slack: bags don't appear from nowhere
    [CAPACITY] * NUM_RIDERS,   # one capacity per rider, so mixed fleets are easy
    True,                      # every box starts empty at the kitchen
    "Bags",
)
```

And in `print_routes`, report the load:

```python
        load = sum(BAGS[n] for n in stops)
        print(f"Rider {rider}: {' -> '.join(map(str, stops))}  ({minutes} min, {load}/{CAPACITY} bags)")
```

```text
Rider 0: 0 -> 14 -> 12 -> 1 -> 2 -> 15 -> 0  (40 min, 7/9 bags)
Rider 1: 0 -> 13 -> 11 -> 9 -> 8 -> 10 -> 0  (44 min, 9/9 bags)
Rider 2: 0 -> 3 -> 4 -> 5 -> 7 -> 6 -> 0  (44 min, 9/9 bags)
Total riding: 128 min
```

Every box is now within 9 bags and riding is still 128 minutes; tighter boxes usually cost extra minutes, and that trade-off is the solver's job. The demand depends only on the stop, hence the one-argument `RegisterUnaryTransitCallback`. For a rider with a car, write `[9, 9, 20]`.

## Step 3: Time Windows, Because Cold Food Is Bad Food

Now the real constraint: each order has a window. This **VRP with time windows** needs a time dimension that counts riding plus the 3-minute hand-over.

Copy `step2.py` to `step3.py`. Add `WINDOWS` and `SERVICE_MIN` to the import, then replace the two `Distance` lines with this:

```python
def travel_and_service(from_index, to_index):
    i, j = manager.IndexToNode(from_index), manager.IndexToNode(to_index)
    service = SERVICE_MIN if i != 0 else 0     # no hand-over at the kitchen
    return matrix[i][j] + service

time_cb = routing.RegisterTransitCallback(travel_and_service)
routing.AddDimension(
    time_cb,
    15,      # a rider may wait up to 15 min if they arrive before a window opens
    120,     # nobody rides past 20:00
    False,   # don't force the clock to zero at the start
    "Time",
)
time_dim = routing.GetDimensionOrDie("Time")
time_dim.SetGlobalSpanCostCoefficient(100)     # keep the riders' finish times close

for node in range(1, len(POINTS)):
    earliest, latest = WINDOWS[node]
    time_dim.CumulVar(manager.NodeToIndex(node)).SetRange(earliest, latest)

for rider in range(NUM_RIDERS):
    time_dim.CumulVar(routing.Start(rider)).SetValue(0)     # everyone leaves at 18:00
    routing.AddVariableMinimizedByFinalizer(time_dim.CumulVar(routing.End(rider)))
```

Change the first solution strategy to `PARALLEL_CHEAPEST_INSERTION` (why, in the solver section) and print the clock:

```python
def clock(minutes):
    return f"{18 + minutes // 60}:{minutes % 60:02d}"

def print_timed_routes(manager, routing, solution):
    for rider in range(NUM_RIDERS):
        index = routing.Start(rider)
        parts, load = [], 0
        while True:
            node = manager.IndexToNode(index)
            arrive = solution.Min(time_dim.CumulVar(index))
            parts.append(f"{node}@{clock(arrive)}")
            load += BAGS[node]
            if routing.IsEnd(index):
                break
            index = solution.Value(routing.NextVar(index))
        print(f"Rider {rider} ({load}/{CAPACITY} bags): {' -> '.join(parts)}")

if solution:
    print_timed_routes(manager, routing, solution)
else:
    print("No solution. Status:", routing.status())
```

```text
Rider 0 (9/9 bags): 0@18:00 -> 3@18:10 -> 4@18:20 -> 5@18:29 -> 7@18:40 -> 6@18:49 -> 0@19:00
Rider 1 (9/9 bags): 0@18:00 -> 10@18:06 -> 8@18:15 -> 9@18:26 -> 11@18:37 -> 12@18:46 -> 14@18:57 -> 0@19:06
Rider 2 (7/9 bags): 0@18:00 -> 15@18:04 -> 13@18:17 -> 1@18:28 -> 2@18:37 -> 0@18:48
```

Check a few against `data.py`: node 10 (by 18:25) at 18:06, node 7 (not before 18:30) at 18:40, node 14 (18:30 to 19:00) at 18:57. Boxes fit, riders are back by 19:06. I would send this plan.

### What the time dimension is really doing

`CumulVar(index)` is the clock when the rider arrives; `SetRange` keeps it inside the window. The **slack** (15) is allowed waiting: arrive at 18:24 for an 18:30 window and wait. With slack 0, early arrivals are impossible and the problem often becomes infeasible.

### When there is no solution

Make a window impossible (node 7 between 18:00 and 18:02) and you get `No solution`. `routing.status()` returns a number from the `RoutingSearchStatus` enum; in OR-Tools 9.15 the ones you will meet most are 1 (success), 3 (no solution found), 4 (time limit reached before any solution) and 6 (proven infeasible). Here it prints 3. Rather than no plan at all, let each order be skipped at a high price:

```python
for node in range(1, len(POINTS)):
    routing.AddDisjunction([manager.NodeToIndex(node)], 1000)

# after solving: a skipped stop points to itself
dropped = [n for n in range(1, len(POINTS))
           if solution.Value(routing.NextVar(manager.NodeToIndex(n))) == manager.NodeToIndex(n)]
```

With the impossible window still in place, the solver now finds a plan for the other 14 orders and `dropped` is `[7]`. An order is skipped only when keeping it would cost more than the penalty, and the dropped list goes to a human dispatcher instead of disappearing.

## Step 4: Re-Planning When the Rain Starts

18:25. Rain. Everyone slows by about 25%, and two new orders land: two bags for `(3, 9)` and one for `(9, 1)`, promised between 18:30 and 19:30.

Don't re-solve the evening from scratch: some orders are delivered, and the rest are physically in boxes. A rider can't hand their pad kra pao to someone across town. The recipe:

1. **Freeze the past.** Anything delivered is done; remove it.
2. **Start each rider where they are**, at the current time, with the bags they still carry.
3. **Lock carried orders to their rider.** Only the new orders are free to go to anyone.
4. **New orders need a pickup.** Their food is at the kitchen, so each new order becomes a pickup and delivery pair.
5. **Soften the windows.** In rain, a perfect plan may not exist. Lateness becomes a cost, not a wall.
6. **Re-solve the small problem** with a short time limit.

Save this as `replan.py`:

```python
from ortools.constraint_solver import pywrapcp, routing_enums_pb2
from data import POINTS, BAGS, WINDOWS, KITCHEN, NUM_RIDERS, CAPACITY, SERVICE_MIN, MIN_PER_BLOCK

NOW = 25              # 18:25, the rain starts
RAIN_SLOWDOWN = 1.25  # everyone rides 25% slower
PLAN = {              # the live plan from step 3: (order, arrival minute)
    0: [(3, 10), (4, 20), (5, 29), (7, 40), (6, 49)],
    1: [(10, 6), (8, 15), (9, 26), (11, 37), (12, 46), (14, 57)],
    2: [(15, 4), (13, 17), (1, 28), (2, 37)],
}
NEW_ORDERS = [(3, 9, 2, 30, 90), (9, 1, 1, 30, 90)]   # (x, y, bags, earliest, latest)

# Nodes: (label, point, bag change, window, locked rider)
nodes, starts, pairs, carried = [("kitchen", KITCHEN, 0, (0, 120), None)], [], [], []
for r, stops in PLAN.items():
    done = [s for s, t in stops if t + SERVICE_MIN <= NOW]
    todo = [s for s, t in stops if t + SERVICE_MIN > NOW]
    starts.append(len(nodes))
    nodes.append((f"rider {r} now", POINTS[done[-1]] if done else KITCHEN, 0, (NOW, NOW), r))
    nodes += [(f"order {s}", POINTS[s], -BAGS[s], WINDOWS[s], r) for s in todo]
    carried.append(sum(BAGS[s] for s in todo))
for k, (x, y, bags, early, late) in enumerate(NEW_ORDERS):
    pairs.append((len(nodes), len(nodes) + 1))
    nodes.append((f"pickup N{k + 1}", KITCHEN, +bags, (NOW, 120), None))
    nodes.append((f"new order N{k + 1}", (x, y), -bags, (early, late), None))

manager = pywrapcp.RoutingIndexManager(len(nodes), NUM_RIDERS, starts, [0] * NUM_RIDERS)
routing = pywrapcp.RoutingModel(manager)

def travel(i, j):
    a, b = nodes[manager.IndexToNode(i)], nodes[manager.IndexToNode(j)]
    blocks = abs(a[1][0] - b[1][0]) + abs(a[1][1] - b[1][1])
    service = SERVICE_MIN if "order" in a[0] else 0
    return round(blocks * MIN_PER_BLOCK * RAIN_SLOWDOWN) + service

time_cb = routing.RegisterTransitCallback(travel)
routing.SetArcCostEvaluatorOfAllVehicles(time_cb)
routing.AddDimension(time_cb, 15, 180, False, "Time")
time_dim = routing.GetDimensionOrDie("Time")

bag_cb = routing.RegisterUnaryTransitCallback(lambda i: nodes[manager.IndexToNode(i)][2])
routing.AddDimensionWithVehicleCapacity(bag_cb, 0, [CAPACITY] * NUM_RIDERS, False, "Bags")
bags_dim = routing.GetDimensionOrDie("Bags")

for r in range(NUM_RIDERS):
    bags_dim.CumulVar(routing.Start(r)).SetValue(carried[r])   # the box is not empty
    time_dim.CumulVar(routing.Start(r)).SetValue(NOW)
    routing.AddVariableMinimizedByFinalizer(time_dim.CumulVar(routing.End(r)))

for n, (label, point, change, (early, late), rider) in enumerate(nodes):
    if n == 0 or n in starts:
        continue
    index = manager.NodeToIndex(n)
    time_dim.CumulVar(index).SetMin(early)
    time_dim.SetCumulVarSoftUpperBound(index, late, 50)   # late costs 50 per minute
    if rider is not None:
        routing.VehicleVar(index).SetValue(rider)         # the food is in that box

for p, d in pairs:
    pi, di = manager.NodeToIndex(p), manager.NodeToIndex(d)
    routing.AddPickupAndDelivery(pi, di)
    routing.solver().Add(routing.VehicleVar(pi) == routing.VehicleVar(di))
    routing.solver().Add(time_dim.CumulVar(pi) <= time_dim.CumulVar(di))
    routing.AddDisjunction([pi], 1000)                    # may wait for the next wave
    routing.AddDisjunction([di], 1000)

params = pywrapcp.DefaultRoutingSearchParameters()
params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
params.time_limit.FromSeconds(3)
solution = routing.SolveWithParameters(params)

def clock(minutes):
    return f"{18 + minutes // 60}:{minutes % 60:02d}"

for r in range(NUM_RIDERS):
    index, parts = routing.Start(r), []
    while not routing.IsEnd(index):
        n = manager.IndexToNode(index)
        t, latest = solution.Min(time_dim.CumulVar(index)), nodes[n][3][1]
        parts.append(nodes[n][0] + f" {clock(t)}" + (f" (late {t - latest} min)" if t > latest else ""))
        index = solution.Value(routing.NextVar(index))
    parts.append(f"kitchen {clock(solution.Min(time_dim.CumulVar(index)))}")
    print(f"Rider {r}: " + " -> ".join(parts))
```

```text
Rider 0: rider 0 now 18:25 -> order 5 18:33 -> order 6 18:44 -> order 7 18:55 -> pickup N1 19:16 -> new order N1 19:31 (late 1 min) -> kitchen 19:49
Rider 1: rider 1 now 18:25 -> order 9 18:35 -> order 14 18:50 -> order 12 19:03 (late 13 min) -> order 11 19:14 (late 4 min) -> kitchen 19:37
Rider 2: rider 2 now 18:25 -> order 2 18:33 -> order 1 18:44 (late 4 min) -> pickup N2 19:05 -> new order N2 19:25 -> kitchen 19:48
```

### What changed

- **Own starts.** The manager takes a start node per rider and sends everyone home to node 0. I place riders at their last completed stop; a real system would add a node at their GPS position.
- **The box is not empty.** Deliveries remove bags, pickups add them, and `SetValue(carried[r])` says how full each box is now.
- **Locked orders.** `VehicleVar(index).SetValue(rider)` pins an order to the rider carrying it.
- **Pickup and delivery.** Same rider for both, pickup first.
- **Soft windows.** `SetCumulVarSoftUpperBound` makes lateness cost 50 per minute instead of making the plan impossible.
- **Disjunctions.** A new order that would wreck the evening can wait for the next wave.

### Reading the new plan

The rain costs four late deliveries: order 12 by 13 minutes, orders 11 and 1 by 4, new order N1 by 1. Riders 0 and 2, with the most room, took the new orders. Rider 1 now delivers 14 before 12 and 11, which keeps total lateness lower in the rain.

The useful part: you know at 18:25, not 19:03, that order 12 will be late, so you can message that customer now with an honest time.

## Solver Settings That Actually Matter

OR-Tools builds a **first solution** with a construction heuristic, then improves it with **local search** (moving, swapping, reversing stops). Three settings matter most.

### First solution strategy

I ran the step 3 model with three first solution strategies, alone (`params.solution_limit = 1`, no metaheuristic) and then with Guided Local Search for 1 and 5 seconds. The number is total riding minutes; lower is better.

| First solution strategy | First solution alone | With 1 s local search | With 5 s local search |
|---|---|---|---|
| `PATH_CHEAPEST_ARC` | 168 (took about 2.5 s) | no solution in time | 148 |
| `PARALLEL_CHEAPEST_INSERTION` | 128 (under 1 s) | 128 | 128 |
| `SAVINGS` | 144 (instant) | 132 | 132 |

`PATH_CHEAPEST_ARC` is the strategy most examples use and works well without time windows, but with tight windows it struggled to find any valid plan: with a 1-second limit it returned nothing at all (status 4). Insertion handles windows much better. If you see "no solution" with a short time limit, try another strategy before loosening constraints.

### Local search metaheuristic

```python
params.local_search_metaheuristic = (
    routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH)
params.time_limit.FromSeconds(5)
```

Guided Local Search keeps escaping local optima, so **always give it a time limit**. The default stops at the first local optimum: fast, but it often leaves minutes on the table.

### Time limit

For 15 stops, a few seconds. For hundreds, tens of seconds. For mid-evening re-plans I use 2 to 5 seconds: a good plan now beats a perfect one after the rider has turned the wrong way.

### When is a heuristic good enough?

OR-Tools routing search is heuristic: apart from tiny problems, it won't prove a plan is optimal. My three checks:

- **Run it twice as long.** If the cost barely moves, stop.
- **Compare with today.** Beating the manual plan by 10% is a win.
- **Watch constraints, not just cost.** Zero late orders and balanced loads beat a slightly cheaper plan.

## Calling the Solver from an Agent

A language model is good at reading messy messages ("deliver after 7, building B") and bad at combinatorial optimisation. So my agents call the solver as a **tool**. Refactor `replan.py` into `replan(plan, new_orders, now, slowdown)` returning plain data, and describe it with a JSON Schema (the key is `input_schema` or `parameters`, depending on the provider):

```python
REPLAN_TOOL = {
    "name": "replan_routes",
    "description": (
        "Re-plan riders' remaining routes when new orders arrive or traffic slows. "
        "Carried orders stay with their rider. Returns stops, arrival times and late orders."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "now_minute": {"type": "integer", "description": "Minutes after 18:00"},
            "slowdown": {"type": "number", "description": "1.0 normal, 1.25 rain"},
            "new_orders": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "x": {"type": "integer"}, "y": {"type": "integer"},
                        "bags": {"type": "integer", "minimum": 1},
                        "earliest": {"type": "integer"}, "latest": {"type": "integer"},
                    },
                    "required": ["x", "y", "bags", "earliest", "latest"],
                },
            },
        },
        "required": ["now_minute", "slowdown", "new_orders"],
    },
}
```

Three rules keep it safe:

- **Validate first.** Reject an order bigger than a box or a window that ends before it starts, with an error message the agent can act on ("split this order").
- **The solver decides, the agent explains.** The agent never edits routes; it reads the result and writes to the rider or customer. Big reshuffles go to a human dispatcher first.
- **Log every call**, inputs, outputs and status, so you can replay a bad evening.

## Common Mistakes

- **Mixing up nodes and indices.** Convert in every callback and rule.
- **Floats in the matrix.** Scale to seconds or metres and round.
- **Forgetting service time.** Plans look faster than reality.
- **No time limit with Guided Local Search.**
- **Hard windows in bad weather.** "No solution" exactly when you need a plan. Soften them.
- **Re-planning from scratch.** Freeze the past and lock carried orders.
- **Slow callbacks.** Pre-compute the matrix.

## Action Checklist

- [ ] Pin the OR-Tools version in a virtual environment.
- [ ] Build an integer travel-time matrix plus service time.
- [ ] Add capacity and time dimensions, with slack for waiting.
- [ ] Add disjunctions so impossible orders are reported, not silently failed.
- [ ] Pick a first solution strategy that suits time windows; set a time limit.
- [ ] For re-plans: freeze completed stops, start riders where they are, lock carried orders, soften windows.
- [ ] Wrap the solver as a validated tool before an agent uses it.

## Key Takeaways

- Dimensions (distance, bags, time) are running totals along a route; most real rules are limits on them.
- Time windows need waiting slack and a strategy that copes with them.
- Re-planning is a smaller problem: freeze the past, respect the boxes, let lateness be a cost.
- Agents call the solver as a tool and explain the result.

## Next Steps

Break the scripts on purpose: tighten a window, shrink a box to 6 bags, add a fourth rider, double the rain. Then swap the grid for a real travel-time matrix and try 100 orders. Something will break, it always does. Mai pen rai: that's how the agent learns.
