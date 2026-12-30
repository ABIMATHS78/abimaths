## Introduction to Search: How a Canoe Finds Its Way

In 1976 the voyaging canoe Hōkūleʻa sailed from Hawaiʻi to Tahiti with no compass and no charts. The navigator held a picture of the ocean in his mind: how far the canoe had come, and how far the island still lay ahead. Every swell and every star updated that picture. Guess, check, adjust.

A computer finding the shortest path does almost the same thing. A robot crossing a warehouse, a game character walking around a wall, an AI agent choosing its next step: all of them are searching. One of the most useful search methods ever written down, **A\*** (say "A star"), keeps two numbers for every place it considers: how far it has already come, and a guess of how far it still has to go. That guess, the **heuristic**, is the navigator's picture of the island over the horizon.

In this guide we sail a small canoe across a 6 by 6 chart with reefs and strong currents. You will work breadth-first search, Dijkstra's algorithm and A\* by hand, filling in a real f = g + h table row by row. Then about 60 lines of Python will reproduce every pencil number, and we will compare how many cells each method had to look at before reaching the island. Spoiler: 29, 29 and 19. The difference is the heuristic.

## Who This Guide Is for and What You Need

This guide is for students, teachers, game makers, robotics hobbyists and developers who have heard the name A\* and want to understand it from the inside. You need:

- School arithmetic: adding, comparing, counting squares.
- A pencil, squared paper and about 45 minutes.
- Python 3. Everything uses the standard library (`heapq`, `itertools`, `math`), so there is nothing to install.

## The Chart: Reefs, Currents and One Island

Columns are labelled A to F from west to east, rows 1 to 6 from south to north, like a chessboard. The canoe starts at **A1**. The island is at **E5**.

```text
     A  B  C  D  E  F
  6  .  .  .  .  .  .
  5  ~  .  .  #  I  .
  4  ~  .  .  #  #  #
  3  .  #  .  .  .  .
  2  .  #  .  .  .  .
  1  S  .  .  .  .  .
```

- `.` is open sea. Moving into it costs **1**.
- `#` is reef. The canoe cannot enter it.
- `~` is a strong current. Moving into it costs **3**.

The canoe moves one cell at a time, north, east, south or west, never diagonally. Look at the island: it sits in a lagoon, with reef to the south (E4, F4) and west (D5, D4). The only way in is from the north. A navigator who simply points the bow at the island will hit the reef.

Three words you will need:

- A **node** is a place the search can be. Here, each open cell.
- The **frontier** is the to-do list of cells found but not yet explored.
- To **expand** a cell means to take it off the frontier and add its neighbours. The number of cells expanded is our measure of effort.

Every search in this guide is the same loop: take a cell from the frontier, expand it, repeat until you take out the island. The only difference between the methods is **which cell you take out next**.

## Step One: Breadth-First Search, the Ripple

Breadth-first search (BFS) takes cells out in the order they were added, like a queue at a shop. The result is a ripple: every cell one step from the start, then every cell two steps away, and so on.

Write 0 in A1. Its open neighbours, A2 and B1, get 1. Their new neighbours get 2, and so on:

```text
     A  B  C  D  E  F
  6  5  6  7  8  9 10
  5  4  5  6  #  10 11
  4  3  4  5  #  #  #
  3  2  #  4  5  6  7
  2  1  #  3  4  5  6
  1  0  1  2  3  4  5
```

The island is 10 steps away, and BFS expanded **29** of the 30 open cells before taking it off the queue. To read the route, walk back from the island to the cell that first discovered it, and so on. Checking neighbours in the order north, east, south, west, column A is discovered first, so the route runs up the west side: A1 → A2 → A3 → A4 → A5 → A6 → B6 → C6 → D6 → E6 → E5.

That is the fewest steps possible. But A4 and A5 are currents: 8 calm cells at 1 plus 2 currents at 3 gives a cost of **14**. BFS counts steps, not effort. When every move costs the same it finds the cheapest route; on our chart it does not.

## Step Two: Dijkstra's Algorithm, the Honest Ripple

Edsger Dijkstra published his method in 1959. It makes one change to BFS: take out the cell with the **lowest cost so far**, called **g**. Each round, cross out the frontier cell with the smallest g, and for each neighbour work out g of the current cell plus the cost of entering the neighbour. If that beats the neighbour's current g, write it down. Ties go to the cell added first.

| Round | Expand | g | New frontier entries |
| --- | --- | --- | --- |
| 1 | A1 | 0 | A2 g=1, B1 g=1 |
| 2 | A2 | 1 | A3 g=2 |
| 3 | B1 | 1 | C1 g=2 |
| 4 | A3 | 2 | A4 g=5 (current: 2 + 3) |
| 5 | C1 | 2 | C2 g=3, D1 g=3 |
| 6 | C2 | 3 | C3 g=4, D2 g=4 |

Look at round 4. A4's g jumps to 5, so it waits while cheaper calm cells go first. Carry on and the island comes out with g = **10** by the calm route A1 → B1 → C1 → C2 → C3 → C4 → C5 → C6 → D6 → E6 → E5. Dijkstra found the truly cheapest route. But it also expanded **29** cells, just like BFS. It spreads evenly in every direction, including east to D1, E1, F1, F2 and F3, which lead nowhere near the island.

## Step Three: A\*, the Navigator's Guess

In 1968 Peter Hart, Nils Nilsson and Bertram Raphael published A\* while working on Shakey, a mobile robot. For every cell it keeps:

- **g**: the real cost from the start to this cell, as in Dijkstra.
- **h**: a guess of the cost from this cell to the island. This is the heuristic.
- **f = g + h**: the estimated cost of the whole voyage through this cell.

Each round, A\* expands the frontier cell with the **lowest f**. Dijkstra asks "which water is cheapest to reach?" A\* asks "which water is on the cheapest voyage to the island?"

### Choosing h: Manhattan Distance

Every move costs at least 1, and the canoe cannot move diagonally. So from any cell, the voyage to E5 costs at least the number of columns across plus the number of rows up or down. That is the **Manhattan distance**, named after a taxi driving a grid of streets:

h = |column − E| + |row − 5|

Fill in h for every cell yourself, then check:

```text
     A  B  C  D  E  F
  6  5  4  3  2  1  2
  5  4  3  2  #  0  1
  4  5  4  3  #  #  #
  3  6  #  4  3  2  3
  2  7  #  5  4  3  4
  1  8  7  6  5  4  5
```

Manhattan distance ignores reefs and currents. It is an **optimistic** navigator who always believes the way ahead is clear and calm. Hold on to that word.

### Working A\* by Hand: the f = g + h Table

Three rules: expand the cell with the lowest f; on a tie, take the lower h (it looks closer to the island); still tied, take the one added first. Check neighbours north, east, south, west. Each new entry is written g + h = f.

| Step | Expand | g | h | f | New or better frontier entries |
| --- | --- | --- | --- | --- | --- |
| 1 | A1 | 0 | 8 | 8 | A2 1+7=8, B1 1+7=8 |
| 2 | A2 | 1 | 7 | 8 | A3 2+6=8 |
| 3 | A3 | 2 | 6 | 8 | A4 5+5=10 |
| 4 | B1 | 1 | 7 | 8 | C1 2+6=8 |
| 5 | C1 | 2 | 6 | 8 | C2 3+5=8, D1 3+5=8 |
| 6 | C2 | 3 | 5 | 8 | C3 4+4=8, D2 4+4=8 |
| 7 | C3 | 4 | 4 | 8 | C4 5+3=8, D3 5+3=8 |
| 8 | C4 | 5 | 3 | 8 | C5 6+2=8, B4 6+4=10 |
| 9 | C5 | 6 | 2 | 8 | C6 7+3=10, B5 7+3=10 |
| 10 | D3 | 5 | 3 | 8 | E3 6+2=8 |
| 11 | E3 | 6 | 2 | 8 | F3 7+3=10, E2 7+3=10 |
| 12 | D2 | 4 | 4 | 8 | E2 5+3=8 (better than 7) |
| 13 | E2 | 5 | 3 | 8 | F2 6+4=10, E1 6+4=10 |
| 14 | D1 | 3 | 5 | 8 | E1 4+4=8 (better than 6) |
| 15 | E1 | 4 | 4 | 8 | F1 5+5=10 |
| 16 | C6 | 7 | 3 | 10 | D6 8+2=10, B6 8+4=12 |
| 17 | D6 | 8 | 2 | 10 | E6 9+1=10 |
| 18 | E6 | 9 | 1 | 10 | F6 10+2=12, E5 10+0=10 |
| 19 | E5 | 10 | 0 | 10 | Island reached |

### Reading the Table Like a Navigator

**Step 3: the current is put aside.** A4 gets f = 10. Every cell with f = 8 is more promising, so A4 waits, and A\* never comes back to it.

**Steps 9 to 15: the reef costs us.** At C5 the island is 2 cells away on the chart, but D5 is reef. A\* does not know the lagoon opens only to the north, so it checks every cell that still promises a voyage of 8: the patch from D1 to E3. None gets through. This is the price of an optimistic guess: when it is wrong, the search has to prove it wrong.

**Step 16: the guess is corrected.** With no f = 8 left, A\* accepts that the voyage costs at least 10 and goes round by the north. The first time the island comes off the frontier, its f is the true cheapest cost.

Steps 12 and 14 show something else: E2 and E1 were found by a longer route, then improved while waiting. A cell's g can fall while it is on the frontier; once it is expanded, its g is final.

Same route as Dijkstra, cost **10**, but only **19** cells expanded instead of 29. A\* never expanded A4, A5, A6, B4, B5, B6, F1, F2, F3, F5 or F6; some of them sat on the frontier, but none ever looked promising enough. The ripple became a cone pointing at the island.

## Step Four: The Same Voyage in Python

The frontier is a **priority queue**: a list that always gives back its smallest item first. Python's `heapq` provides one. Each entry is a tuple `(f, h, tie, cell)`, and Python compares tuples one position at a time, so this one design choice gives us all three rules: lowest f, then lowest h, then the order added (`tie` is a counter). Save this as `voyage.py`:

```python
import heapq, itertools

CHART = """\
......
~..#I.
~..###
.#....
.#....
S....."""
GRID = CHART.splitlines()
ROWS, COLS = len(GRID), len(GRID[0])
COST = {".": 1, "S": 1, "I": 1, "~": 3}   # a current costs 3

def find(mark):
    for r, line in enumerate(GRID):
        if mark in line:
            return (r, line.index(mark))

def name(cell):                    # (row, col) -> chart label like "A1"
    return "ABCDEF"[cell[1]] + str(ROWS - cell[0])

def neighbours(cell):              # north, east, south, west
    r, c = cell
    for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS and GRID[nr][nc] != "#":
            yield (nr, nc)

def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def a_star(start, goal, h):
    tie = itertools.count()        # equal f and h: first added goes first
    frontier = [(h(start, goal), h(start, goal), next(tie), start)]
    g = {start: 0}
    came_from = {start: None}
    closed = set()
    while frontier:
        f, _, _, cell = heapq.heappop(frontier)
        if cell in closed:         # an old, worse copy: skip it
            continue
        closed.add(cell)
        if cell == goal:
            break
        for nxt in neighbours(cell):
            new_g = g[cell] + COST[GRID[nxt[0]][nxt[1]]]
            if new_g < g.get(nxt, float("inf")):
                g[nxt] = new_g
                came_from[nxt] = cell
                hn = h(nxt, goal)
                heapq.heappush(frontier, (new_g + hn, hn, next(tie), nxt))
    path, cell = [], goal
    while cell is not None:
        path.append(name(cell))
        cell = came_from[cell]
    return path[::-1], g[goal], len(closed)

start, island = find("S"), find("I")

if __name__ == "__main__":
    path, cost, expanded = a_star(start, island, manhattan)
    print(" ".join(path), "| cost", cost, "| expanded", expanded)
```

Run `python3 voyage.py` and you should see:

```text
A1 B1 C1 C2 C3 C4 C5 C6 D6 E6 E5 | cost 10 | expanded 19
```

Route, cost and count match the table. Three details worth noticing:

- **Rows are counted from the top** in `GRID`; `name()` turns (row, column) back into chart labels like A1.
- **Old copies are skipped, not removed.** When E2 improved from 7 to 5 we pushed a new entry. Heaps cannot cheaply edit items, so `if cell in closed: continue` throws stale copies away when they surface.
- **The search stops when the goal is popped, not when it is first seen.** At step 18 the island entered the frontier; only when it comes out at step 19 is its cost certain.

## Step Five: Compare the Searches

Dijkstra is A\* with h = 0 everywhere: then f = g. So one function runs every weighted search. Save this as `compare.py` next to `voyage.py`:

```python
import math
from voyage import a_star, start, island, manhattan

searches = {
    "Dijkstra": lambda a, b: 0,
    "Euclidean": lambda a, b: math.dist(a, b),
    "Manhattan": manhattan,
    "2 x Manhattan": lambda a, b: 2 * manhattan(a, b),
}
for label, h in searches.items():
    path, cost, expanded = a_star(start, island, h)
    print(f"{label:<13}", cost, expanded, " ".join(path))
```

Output (cost, cells expanded, route):

```text
Dijkstra      10 29 A1 B1 C1 C2 C3 C4 C5 C6 D6 E6 E5
Euclidean     10 24 A1 B1 C1 C2 C3 C4 C5 C6 D6 E6 E5
Manhattan     10 19 A1 B1 C1 C2 C3 C4 C5 C6 D6 E6 E5
2 x Manhattan 12 12 A1 A2 A3 A4 B4 B5 C5 C6 D6 E6 E5
```

Together with your BFS result:

| Method | Guess h | Cost | Cells expanded | Cheapest route? |
| --- | --- | --- | --- | --- |
| BFS | none, counts steps | 14 | 29 | No |
| Dijkstra | 0 everywhere | 10 | 29 | Yes |
| A\* Euclidean | straight line | 10 | 24 | Yes |
| A\* Manhattan | columns + rows | 10 | 19 | Yes |
| A\* 2 × Manhattan | double the guess | 12 | 12 | No |

On 36 cells the saving is 10. On a game map with a million cells, the same idea is the difference between a plan in milliseconds and a character standing still.

## What Makes a Good Heuristic

### Admissible: Never Overestimate

A heuristic is **admissible** if it never guesses more than the true remaining cost. Manhattan distance is admissible here: reefs and currents can only make the real voyage longer, never shorter. With an admissible heuristic, A\* always returns a cheapest route, because while a cheaper voyage exists, some cell on it waits on the frontier with a lower f than any costlier arrival at the island.

### Consistent: No Sudden Jumps

**Consistency** is stronger: for every move, h of a cell is no more than the move's cost plus h of the neighbour. The guess never drops by more than the step you paid for. Manhattan drops by at most 1 per move and every move costs at least 1, so it is consistent. That is why no cell in our table was expanded twice. Every consistent heuristic is also admissible.

### Euclidean: Correct but Weaker

Straight-line distance is admissible too, but smaller: from A1 it guesses about 5.66 where Manhattan guesses 8 (the true cost is 10). A weaker guess spreads the search wider: 24 cells instead of 19. The rule of thumb: **among admissible heuristics, larger is better**. h = 0 is Dijkstra, the widest of all; a perfect heuristic would expand only the route itself.

### Overestimate: Fast and Wrong

Double the Manhattan guess and A\* turns impatient. The cost already paid matters less than the distance ahead, so it rushes up column A through the A4 current and arrives at cost **12** after only 12 cells. Faster, and wrong. Sometimes that is the right trade: in a game, a slightly longer path decided instantly can beat a perfect one that arrives late. This deliberate version is called **weighted A\***; with weight w and an admissible h, its route costs at most w times the cheapest.

### Match the Heuristic to the Moves

If you allow diagonal moves costing about 1.4, Manhattan overestimates: a diagonal covers one column and one row for 1.4, but Manhattan counts 2. Use the **octile** or Euclidean distance instead. Always ask: could the real voyage ever be cheaper than my guess?

## Puzzles to Test Yourself

**Puzzle 1.** What is h of B6, and what f did it get in step 16?

*Answer:* 3 + 1 = 4. Reached from C6 with g = 8, so f = 12. It was never expanded: the island came out at f = 10 first.

**Puzzle 2.** Is h = Manhattan ÷ 2 admissible? More or fewer cells than full Manhattan?

*Answer:* Admissible, since half an underestimate is still an underestimate. It is weaker, so more cells: 25, between 19 and 29. Check with `a_star(start, island, lambda a, b: manhattan(a, b) / 2)`.

**Puzzle 3.** A storm drops a new reef on C6. What does `voyage.py` do?

*Answer:* No open water now leads into the lagoon, so the frontier empties and `g[goal]` raises a `KeyError`. Add `if goal not in g: return None, None, len(closed)` before building the path. Real planners must always handle "no route".

**Puzzle 4.** On a chart with no currents, do BFS and Dijkstra find routes of the same cost?

*Answer:* Yes. When every move costs 1, cost equals steps, and BFS finds the fewest steps. That is why BFS is fine for simple mazes.

## Common Mistakes When Writing A\*

- **Stopping when the goal is first seen.** It can enter the frontier by a poor route. Stop when it is popped.
- **An accidental overestimate.** Manhattan with diagonal moves, or a distance in metres when costs are in seconds. Check your moves and your units.
- **A plain list as the frontier.** Scanning the whole list for the smallest f works on 36 cells and crawls on a million. Use `heapq`.
- **No tie-breaker.** On equal f and h, Python compares the next item in the tuple; custom cell objects then raise a `TypeError`. The `itertools.count()` counter prevents it.
- **Mixing rows and columns.** Decide once whether a cell is (row, column) or (x, y), and write it in a comment.

## Where the Same Idea Sails Today

**Robots.** Nav2, the navigation framework of ROS 2, ships planners built on these ideas. Its NavFn planner runs Dijkstra by default and A\* when `use_astar` is true, and its Smac Planner offers 2D A\*, Hybrid-A\* for car-like and legged robots, and a State Lattice planner that respects how tightly a robot can turn.

**Games.** Unity's navigation system stores walkable ground as convex polygons and searches from polygon to polygon with A\*, then steers the character along the result. Fewer, larger nodes; the same loop.

**AI agents.** Planning is search over states instead of squares: a state might be "files edited so far", a move "call this tool", a cost time or money. Classical AI planners pair A\* with heuristics computed from simplified versions of the problem, just as Manhattan distance is the cost on a chart with the reefs removed. Any agent that weighs several candidate plans before committing is making your two choices from today: what does each step cost, and how good is my guess of what remains?

## Action Checklist

- [ ] Draw the chart on squared paper and fill in the BFS ripple. Confirm the route costs 14.
- [ ] Fill in the Manhattan h grid without looking.
- [ ] Complete the 19-step f = g + h table by hand.
- [ ] Run `voyage.py` and `compare.py` and match every number.
- [ ] Add the "no route" fix from Puzzle 3 and test it.
- [ ] Draw a bigger chart of your own and predict the cell counts before running the code.

## Key Takeaways

- Every search is one loop: take a cell from the frontier, expand it, repeat. Only the choice of the next cell differs.
- BFS finds the fewest steps, which is not the cheapest route when costs differ.
- Dijkstra takes the lowest g and finds the cheapest route, spreading evenly in every direction.
- A\* takes the lowest f = g + h. With an admissible heuristic it finds the cheapest route with less work: 19 cells instead of 29 here.
- Among admissible heuristics, larger is better; an overestimate is faster but can return a worse route.

## Wrapping Up

A navigator never sees the island until the end of the voyage. What brings the canoe home is a good estimate held honestly: never pretending the island is closer than it can be, never wasting days on water that leads away from it. That is A\* in one sentence, and now you have done it with a pencil.

Your next step: give the canoe diagonal moves at a cost of 1.4, switch to octile distance, and watch how the route and the cell count change.

ʻImi ʻike: always seek knowledge.
