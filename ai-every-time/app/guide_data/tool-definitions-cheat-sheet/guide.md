## Introduction: The Model Only Knows What the Definition Says

Your agent calls the wrong tool. It passes "next Tuesday" where you expected `2026-01-13`. It refunds an order when the customer only asked where the parcel was. You blame the model, swap it for a bigger one, and the same mistakes come back in a new shape.

Most of these failures are not model failures. They are **specification failures**. When you give a language model a list of tools, the model never sees your code, your database or your intentions. It sees a name, a description and a JSON Schema. That text is the whole contract. If the contract is vague, the model fills the gaps with guesses, and guesses at scale become incidents.

So treat tool definitions the way you treat a public API: they are code, they need review, and they need tests. If it isn't tested, it doesn't work.

This cheat sheet covers the parts of a definition that decide whether a model calls a tool correctly: names, descriptions, parameters, return values and error messages, how many tools to expose, and how to protect tools that change things. Every section has a bad example and a better one. At the end you get a copy-ready template, a small lint script for your definitions and a regression test that checks the model picks the right tool for a table of prompts.

### Who This Cheat Sheet Is for

It is written for developers who already wire tools or functions into an LLM application, an agent framework or an MCP server, and want fewer wrong calls. You should be comfortable with JSON Schema basics (`type`, `properties`, `required`, `enum`) and Python. Everything here is provider-neutral: OpenAI, Anthropic, Google and the Model Context Protocol (MCP) all take a name, a description and a JSON Schema for the input, with small differences in field names (`parameters`, `input_schema`, `inputSchema`). Check your provider's documentation for its exact limits.

## How a Model Chooses a Tool

Before the rules, the mechanism. On each turn the model reads the conversation plus every tool definition you sent, then decides one of three things: answer in text, call one tool, or call several. If it calls a tool, it writes the arguments as JSON that should match your schema. Your code runs the tool and sends the result back. The model reads the result and decides again.

Three consequences follow:

- **Selection is a reading task.** The model compares the user's request with your names and descriptions. Two tools with overlapping descriptions produce coin-flip selection.
- **Arguments are a writing task.** The model fills in each parameter from the conversation. Every parameter without a clear type, format or allowed values is an invitation to improvise.
- **Results and errors are prompts too.** Whatever your tool returns becomes input for the next decision. An error message that says only `500` teaches the model nothing; one that says what to fix lets it recover on its own.

## Names: Short, Specific, Verb First

The name is the first thing the model matches against the request. Make it carry meaning.

| Rule | Bad | Good |
|---|---|---|
| Verb plus object | `orders` | `search_orders` |
| One job per name | `order_manager` | `get_order`, `cancel_order` |
| Prefix by service when you have several | `send` | `slack_send_message`, `email_send_message` |
| Match the words users use | `fetch_shipment_entity` | `track_parcel` |
| Stable casing | `getOrder`, `cancel-order`, `Refund_Order` | `get_order`, `cancel_order`, `refund_order` |

Character rules differ by platform, so stay inside the common subset: ASCII letters, digits, underscores and hyphens, no spaces, and short. The MCP specification recommends names of 1 to 128 characters using letters, digits, underscore, hyphen and dot; Anthropic's API accepts `^[a-zA-Z0-9_-]{1,128}$`. Snake case under about 40 characters works everywhere and reads well in logs. Names only have to be unique within one MCP server, so a client that loads two servers can see two `search` tools; the specification asks such clients to disambiguate, for example by prefixing the server name, which is one more reason to prefix your own names.

Do not encode behaviour in the name that the description contradicts. If `get_order` also writes an audit record, fine, but if it can change the order, it is not a `get`.

## Descriptions: What, When, When Not, and What Comes Back

The description is the most important field you write. Anthropic's tool-use documentation calls detailed descriptions "by far the most important factor in tool performance" and suggests at least three to four sentences per tool. A good description answers four questions:

1. **What does it do?** One sentence, concrete.
2. **When should the model use it?** The user intents it serves.
3. **When should it not?** The neighbouring tool to use instead.
4. **What does it return, and what are the limits?** Fields, maximum rows, what it does not include.

Bad:

```json
{
  "name": "search_orders",
  "description": "Searches orders."
}
```

Better:

```json
{
  "name": "search_orders",
  "description": "Find a customer's orders by email address, optionally filtered by status and date range. Use it when the user does not know the order number, or asks about several orders. Do not use it when the user gives an order number: call get_order instead. Returns at most 20 orders, newest first, each with order_id, status, total and created_at. It does not return line items or delivery tracking."
}
```

The "do not use it when" sentence is the cheapest fix for wrong-tool errors. Whenever two tools could plausibly serve the same request, each description should name the other and draw the line between them.

### Description Pitfalls

- **Instructions for the whole agent hidden in one tool.** Rules like "always be polite" belong in the system prompt, not in a tool description.
- **Stale descriptions.** You added a `status` filter in code but not in the text. The model will never use it. Review descriptions in the same pull request as the code.
- **Asking for hidden reasoning.** If you add a parameter such as `reason`, ask for a short justification or the evidence ("which message the user sent that asked for this"), not for the model's full step-by-step thinking.

## Parameters: Make Invalid Calls Impossible

Every parameter is a small prompt. Design the schema so that the easiest call to write is also a correct one.

### Enums over Free Text

If a value has a fixed set of options, list them. Free text produces `"shipped"`, `"Shipped"`, `"sent"` and `"on its way"` for the same state.

```json
"status": {
  "type": "string",
  "enum": ["pending", "paid", "shipped", "delivered", "cancelled", "refunded"],
  "description": "Only return orders in this state. Omit to return all states."
}
```

### Say the Format and the Unit

The model cannot read your parser. Put the format, unit and an example in the description, and use JSON Schema keywords where your provider supports them.

| Bad | Good |
|---|---|
| `"date": {"type": "string"}` | `"created_after": {"type": "string", "description": "ISO 8601 date, YYYY-MM-DD, in UTC. Example: 2026-12-01."}` |
| `"amount": {"type": "number"}` | `"amount_cents": {"type": "integer", "minimum": 1, "description": "Refund amount in cents of the order currency. 1999 means 19.99."}` |
| `"timeout": {"type": "integer"}` | `"timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 60}` |

Putting the unit in the parameter name (`_cents`, `_seconds`, `_km`) is the strongest signal of all, because the model sees it every time it writes the argument.

### Required Means Required

List every parameter the tool cannot work without in `required`. Leave a parameter optional only when there is a sensible default, and write that default in the description: "Omit to use the last 30 days."

### No Ambiguous Flags

Booleans that interact create invalid states. A tool with `include_cancelled: true` and `only_active: true` invites a call that asks for both. Replace interacting flags with one enum:

```json
"scope": {
  "type": "string",
  "enum": ["active", "cancelled", "all"],
  "description": "Which orders to include. Default: active."
}
```

The same goes for mode switches that change what a tool does. A `delete: true` flag on an update tool is a second tool hiding inside the first. Split it out.

### Close the Object

Set `"additionalProperties": false` so invented parameters are rejected, not silently ignored. If your provider offers a strict mode (OpenAI's `strict: true`, Anthropic's strict tool use), consider turning it on: the model's arguments are then constrained to match the schema. Strict modes have rules of their own. OpenAI's, for example, requires every property to be listed in `required` and `additionalProperties: false` on every object; you express an optional value by allowing `null` in its type. Read the rules before you rely on it.

### Keep Nesting Shallow

Deeply nested objects and long arrays of objects are where malformed arguments come from. Flatten where you can. When a complex input is unavoidable, give one or two complete examples in the description, or use your provider's examples field if it has one (Anthropic's API accepts `input_examples`).

## Return Values: High Signal, Small, Stable

Results go straight back into the context window, so shape them for the model, not for your internal API.

- **Return only what the next step needs.** Twenty fields per order, times twenty orders, buries the one fact that matters.
- **Use stable, meaningful identifiers.** `order_id: "ORD-48213"` is useful in a later call. An internal row number is not.
- **Name fields clearly and keep units.** `total_cents`, `currency`, `created_at` in ISO 8601.
- **Say when results were cut.** `"truncated": true, "next_cursor": "..."` stops the model from claiming "you have exactly 20 orders".
- **Return something on empty.** `{"orders": [], "note": "No orders found for this email."}` is better than an empty string the model may read as a failure.

## Error Messages the Model Can Act On

When a call fails, the error text becomes the model's next prompt. Write errors for a reader who will try again.

Bad:

```json
{"error": "Bad Request"}
```

Better:

```json
{
  "error": "invalid_argument",
  "message": "created_after must be an ISO 8601 date (YYYY-MM-DD). You sent 'next Tuesday'. Work out the date and call search_orders again.",
  "retryable": true
}
```

A good error message says three things: **what was wrong, what a valid value looks like, and whether to retry**. For errors the model cannot fix, say so plainly: `"retryable": false, "message": "The payment provider is down. Tell the user to try again later. Do not retry."`

Mark failures the way your platform expects, so the model knows the call did not succeed. Anthropic's API uses `is_error: true` on the tool result. The MCP specification separates protocol errors (unknown tool, malformed request) from tool execution errors, which are returned in the result with `isError: true` and should contain "actionable feedback" the model can use to correct itself and retry.

Two more rules:

- **Validate before you act.** Check arguments against the schema and your business rules first, and return a specific error. Never let a half-valid call reach the database.
- **Never leak internals.** Stack traces, SQL and secrets in an error message end up in the conversation and possibly in front of the user.

## How Many Tools, and Where to Split

Every tool you add costs context and makes selection harder. OpenAI's function-calling guide suggests aiming for fewer than 20 functions available at the start of a turn, and calls this a soft suggestion. Treat it as a smell threshold, not a law.

| Symptom | Fix |
|---|---|
| Two tools differ by one filter (`search_open_orders`, `search_closed_orders`) | **Merge** into one tool with an enum parameter |
| A family of actions on one resource (`create_pr`, `review_pr`, `merge_pr`) | Consider **one tool with an `action` enum**, as Anthropic's guide suggests, if descriptions stay clear |
| One tool with a parameter that changes its risk (`update_order` that can also delete) | **Split** the risky action into its own tool |
| Tools from several services in one agent | **Prefix** names by service, or load only the tools this task needs |
| The model always calls A then B with A's output | **Combine** into one higher-level tool that does both |

The rule of thumb: merge when tools differ only in data, split when they differ in risk.

## Side Effects: Idempotency and Confirmation

Read-only tools can fail without harm. Tools that send, pay, delete or publish cannot. Design them so a repeated or mistaken call does limited damage.

- **Separate read from write.** `get_order` and `refund_order`, never one tool with a mode.
- **Say the side effect in the description.** "This sends money back to the customer's card. It cannot be undone."
- **Make writes idempotent.** Accept an `idempotency_key` (or derive one from the arguments) so that the same refund requested twice is only executed once. Models do retry after timeouts.
- **Confirm before irreversible actions.** Use a two-step pattern: `prepare_refund` returns a summary and a short-lived `confirmation_id`; `confirm_refund` only accepts that ID after the user has said yes. Or have your application ask the user in its own interface before it runs the call. The MCP specification also recommends that clients show confirmation prompts to the user for operations, to keep a human in the loop.
- **Enforce limits in code, not in prose.** "Never refund more than the order total" in a description is a hint. A check in the tool is a guarantee.
- **Declare behaviour where your platform supports it.** MCP tools can carry annotations such as `readOnlyHint`, `destructiveHint` and `idempotentHint`. Clients must treat them as untrusted unless the server is trusted, so they never replace real checks.

## A Copy-Ready Template

Adapt the field name for the schema (`parameters`, `input_schema` or `inputSchema`) to your provider.

```json
{
  "name": "refund_order",
  "description": "Refund all or part of a paid order to the customer's original payment method. Use it only after the user has clearly asked for a refund and confirmed the amount. Do not use it to cancel an unpaid order: call cancel_order instead. This moves money and cannot be undone. Returns refund_id, amount_cents and status. Repeating a call with the same idempotency_key does not refund twice.",
  "input_schema": {
    "type": "object",
    "properties": {
      "order_id": {
        "type": "string",
        "pattern": "^ORD-[0-9]{5}$",
        "description": "Order ID as returned by get_order or search_orders, e.g. ORD-48213."
      },
      "amount_cents": {
        "type": "integer",
        "minimum": 1,
        "description": "Amount to refund in cents of the order currency. Must not exceed the order total."
      },
      "reason": {
        "type": "string",
        "enum": ["damaged", "not_received", "wrong_item", "changed_mind", "other"],
        "description": "The reason the user gave."
      },
      "idempotency_key": {
        "type": "string",
        "description": "A unique key for this refund request. Reuse the same key if you retry."
      }
    },
    "required": ["order_id", "amount_cents", "reason", "idempotency_key"],
    "additionalProperties": false
  }
}
```

Note the verb-first name, the four-part description, the pattern on the ID, the unit in the name, the enum, the closed object and the stated side effect.

## Lint Your Definitions Before Any Model Sees Them

Cheap static checks catch most sloppy definitions in CI. This script uses the `jsonschema` package to confirm each input schema is valid, then applies the rules from this cheat sheet.

```python
# lint_tools.py  -  run in CI: python lint_tools.py tools.json
import json, re, sys
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")

def lint(tool):
    problems = []
    name, desc = tool.get("name", ""), tool.get("description", "")
    schema = tool.get("input_schema") or tool.get("parameters") or tool.get("inputSchema") or {}
    if not NAME.match(name):
        problems.append("name should be snake_case, at most 40 characters")
    if len(re.findall(r"[.!?](\s|$)", desc)) < 3:
        problems.append("description should have at least 3 sentences")
    if "instead" not in desc.lower() and "do not use" not in desc.lower():
        problems.append("description should say when NOT to use the tool")
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        problems.append(f"invalid JSON Schema: {exc.message}")
    if schema.get("additionalProperties") is not False:
        problems.append("set additionalProperties to false")
    for pname, prop in schema.get("properties", {}).items():
        if not prop.get("description"):
            problems.append(f"parameter '{pname}' has no description")
        if prop.get("type") == "boolean":
            problems.append(f"parameter '{pname}' is a boolean: would an enum be clearer?")
    return problems

if __name__ == "__main__":
    tools = json.load(open(sys.argv[1]))
    failed = False
    for tool in tools:
        for p in lint(tool):
            print(f"{tool.get('name', '?')}: {p}")
            failed = True
    sys.exit(1 if failed else 0)
```

## Test Tool Selection Like You Test Code

A lint proves the definitions are well formed. It does not prove the model picks the right tool. For that you need a table of prompts and expected calls, run on every change to a name, a description, a schema or the model version.

Start with the table. Include the easy cases, the near misses between neighbouring tools, and the cases where the right answer is no tool at all.

| Prompt | Expected tool | Expected arguments |
|---|---|---|
| "Where is order ORD-48213?" | `get_order` | `order_id = ORD-48213` |
| "What have I ordered since December? My email is ana@example.com" | `search_orders` | `email`, `created_after = 2026-12-01` |
| "Show me my cancelled orders, ana@example.com" | `search_orders` | `status = cancelled` |
| "ORD-48213 arrived broken, I want my 19.99 back" | `refund_order` (or `prepare_refund`) | `amount_cents = 1999`, `reason = damaged` |
| "What is your returns policy?" | none | answer from the system prompt |
| "Cancel ORD-51007, I haven't paid yet" | `cancel_order` | not `refund_order` |

Then automate it. Wrap your provider's API in one small function that returns the tool calls, and keep the test itself provider-neutral:

```python
# test_tool_selection.py  -  pytest; runs real model calls, so mark it and run it in CI nightly
import pytest
from my_agent import TOOLS, SYSTEM_PROMPT, first_tool_call  # your wrapper around the provider SDK

CASES = [
    ("Where is order ORD-48213?", "get_order", {"order_id": "ORD-48213"}),
    ("What have I ordered since December? My email is ana@example.com",
     "search_orders", {"email": "ana@example.com", "created_after": "2026-12-01"}),
    ("Show me my cancelled orders, ana@example.com", "search_orders", {"status": "cancelled"}),
    ("ORD-48213 arrived broken, I want my 19.99 back",
     "refund_order", {"order_id": "ORD-48213", "amount_cents": 1999, "reason": "damaged"}),
    ("What is your returns policy?", None, {}),
    ("Cancel ORD-51007, I haven't paid yet", "cancel_order", {"order_id": "ORD-51007"}),
]

@pytest.mark.llm
@pytest.mark.parametrize("prompt,tool,args", CASES)
@pytest.mark.parametrize("run", range(3))  # models are not deterministic: repeat each case
def test_tool_selection(prompt, tool, args, run):
    call = first_tool_call(prompt, tools=TOOLS, system=SYSTEM_PROMPT)  # returns (name, args) or None
    if tool is None:
        assert call is None, f"expected no tool, got {call}"
        return
    assert call is not None, "expected a tool call, got a text answer"
    name, got = call
    assert name == tool
    for key, value in args.items():  # check only the arguments that matter
        assert got.get(key) == value, f"{key}: expected {value!r}, got {got.get(key)!r}"
```

Notes from running suites like this:

- **Register the marker.** Add `markers = llm: calls a real model` under `[pytest]` in `pytest.ini`, run the suite with `pytest -m llm`, and keep it out of the fast unit-test run with `pytest -m "not llm"`.
- **Repeat each case.** Three runs per case catches flaky selection that a single run hides. Track the pass rate per case, not only pass or fail for the whole suite.
- **Check only the arguments that matter.** Asserting the full argument object makes tests brittle for no gain.
- **Pin the date.** "Since December" depends on today's date. Put the current date in the system prompt during tests so expected arguments stay stable.
- **Add a case for every bug.** When a wrong call reaches production, its prompt goes into `CASES` before the fix. That is how the suite grows teeth.
- **Run it when anything changes.** A new tool, an edited description or a new model version can all move selection. Same table, same score, before and after.

If you have never built a test set for a prompt, [Test Your Prompt Before You Trust It](/guides/test-your-prompt-before-you-trust-it-build-a-20-case-test-set-and-score-every) walks through the method step by step; tool selection is the same idea with a stricter check.

## Common Mistakes

- **One-line descriptions.** The most frequent cause of wrong-tool calls. Write what, when, when not and what comes back.
- **Two tools that sound alike.** `find_customer` and `search_users` in the same agent. Merge them or draw the line in both descriptions.
- **Errors without guidance.** `"Error 400"` gives the model nothing to correct. Say what was wrong and what valid input looks like.
- **Trusting the model to respect limits written in prose.** Enforce limits in the tool's code.
- **Write tools without idempotency.** Timeouts lead to retries; retries lead to double refunds.
- **Testing once by hand.** Selection that worked on Monday can break on Friday after an innocent description edit. Automate the table.

## Action Checklist

Run through this before you ship a new tool or change an old one:

* The name is verb-first, specific, snake_case and unique across all tools the model sees.
* The description says what the tool does, when to use it, when not to (naming the alternative), what it returns and its limits.
* Every parameter has a type and a description; formats, units and an example are stated.
* Closed sets are enums; interacting booleans are replaced by one enum.
* `required` lists everything the tool needs; optional parameters state their defaults.
* `additionalProperties` is `false`; strict mode is considered.
* Results are small, use stable identifiers and say when they are truncated or empty.
* Errors say what was wrong, what is valid and whether to retry, and are marked as errors.
* Tools that change things are separate from tools that read, idempotent and confirmed before irreversible actions.
* The lint passes in CI, and the selection test table runs on every change, with a case for every bug.

## Key Takeaways

* The definition is the whole contract. The model sees a name, a description and a schema, nothing else.
* Descriptions matter most. "When not to use this" is the cheapest fix for wrong-tool errors.
* Design schemas so invalid calls are hard to write: enums, units in names, required fields, closed objects.
* Errors and results are prompts. Make them short, specific and actionable.
* Merge tools that differ in data, split tools that differ in risk, and guard every side effect in code.
* Lint the definitions and test selection with a table of prompts. If it isn't tested, it doesn't work.

## Wrapping Up

Here is your challenge for this week. Take the agent you already have, export its tool definitions, and run the lint above. Then write ten prompts: five easy ones and five that sit between two tools. Run each three times and count the wrong calls. I would be surprised if you got zero on the first try; if you did, write five harder prompts. Fix the definitions, not the model, and run the table again.

If you are building tools for an MCP server, [Build Your First MCP Server in Python](/guides/build-your-first-mcp-server-in-python-give-an-ai-assistant-one-safe-tool-for) shows the server side; everything in this cheat sheet applies to the tools you put in it. For the exact field names and limits on your platform, keep the official references open: the [MCP tools specification (2026-07-28 revision)](https://modelcontextprotocol.io/specification/2026-07-28/server/tools), [OpenAI's function calling guide](https://developers.openai.com/api/docs/guides/function-calling) and [Anthropic's guide to defining tools](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools).
