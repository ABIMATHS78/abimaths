## Introduction to Agents You Build Yourself

Everyone is talking about AI agents. Most beginners meet them through a framework: a few imports, a class called `Agent`, and something happens that nobody can quite explain. When it breaks, they cannot tell whether the problem is the model, the tool or the framework.

So today we build one by hand. No framework, no magic. Just a travel helper that can look up the weather, in about 80 lines of Python.

Here is the whole idea in one sentence: **an agent is a loop around a chat model that lets the model ask your code to run tools, and feeds the results back until the model has an answer.** That is it. Once you have written that loop yourself, every agent framework becomes much easier to read.

Today's task: give your agent one tool, a weather lookup, and one rule: always say where the forecast came from. Ready?

### Who This Guide Is For

This guide is for beginners who can write a little Python: you know what a function, a list and a dictionary are, and you can run a script from a terminal. You do not need any machine learning background.

### What You Need

- Python 3.10 or newer, and a terminal.
- [Ollama](https://ollama.com), which runs open models on your own computer and serves them on `http://localhost:11434`.
- A model with tool support. This guide uses `qwen3:8b` (about 5.2 GB). On a laptop with less memory, `qwen3:4b` (about 2.5 GB) also works. Newer models appear all the time: the [Tools filter on the Ollama model search](https://ollama.com/search?c=tools) lists the ones that can call tools.
- An internet connection for the weather tool. It uses the free [Open-Meteo](https://open-meteo.com/en/docs) APIs, which need no key for non-commercial use. Check their terms before you use them in a product.
- About an hour.

### What You Will Have at the End

A working agent that answers travel questions, calls a real weather tool, names its sources, stops on its own, never loops forever, and chooses between two tools. You will also be able to read the message list at every turn, which is the skill that makes debugging agents easy.

## What an Agent Really Is

A chat model on its own can only produce text. It cannot look anything up. Tool calling changes one thing: when you send the model a list of tools, it can reply with a **tool call** instead of an answer. A tool call is a small structured request, such as "please run `get_weather` with `city = "Porto"`".

The model never runs anything. **Your code runs the tool**, then adds the result to the conversation and asks the model again. The model reads the result and either asks for another tool or writes the final answer.

The loop has five moves:

| Move | Who does it | What happens |
|---|---|---|
| 1. Ask | Your code | Send the message list and the tool list to the model |
| 2. Think | The model | Decide: answer now, or ask for a tool |
| 3. Call | Your code | If there is a tool call, run the matching Python function |
| 4. Feed back | Your code | Append the result to the message list as a `tool` message |
| 5. Repeat or stop | Your code | Go back to move 1, or stop when the model answers with no tool call |

Everything else (memory, planning, multi-agent teams) is built on top of these five moves.

## The Build at a Glance

1. Install Ollama, pull a model and install two Python packages.
2. Write one tool: a weather lookup.
3. Describe the tool to the model.
4. Write the loop.
5. Add the stop rule and the step limit.
6. Add the rule: always say where the answer came from.
7. Run it and read the message list.
8. Add a second tool and watch the agent choose.

## Step 1: Set Up Ollama and the Project

Install Ollama from [ollama.com/download](https://ollama.com/download). On Linux the site gives a one-line install script; on macOS and Windows you download the app. Then pull a model and try it once:

```bash
ollama pull qwen3:8b
ollama run qwen3:8b "Say hello in Portuguese."
```

If you see a reply, the model works. Type `/bye` if you end up in the interactive prompt.

Now make a project folder with a virtual environment and the two packages we need: the official `ollama` Python library and `requests` for the weather API.

```bash
mkdir tiny-agent && cd tiny-agent
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install ollama requests
```

Keep Ollama running in the background while you work. The Python library talks to it on port 11434.

## Step 2: Write One Tool

A tool is just a Python function. Ours turns a city name into coordinates with the Open-Meteo geocoding API, then asks the Open-Meteo forecast API for three days of highest and lowest temperatures and the chance of rain.

```python
import requests


def get_weather(city: str) -> dict:
    """Look up a 3-day forecast for a city with the free Open-Meteo APIs."""
    geo = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1}, timeout=10,
    ).json()
    if not geo.get("results"):
        return {"error": f"No place called {city} found."}
    place = geo["results"][0]
    forecast = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "timezone": "auto",
            "forecast_days": 3,
        },
        timeout=10,
    ).json()
    if forecast.get("error"):  # e.g. a busy or rate-limited API
        return {"error": f"Forecast unavailable: {forecast.get('reason')}"}
    return {
        "place": f"{place['name']}, {place.get('country', '')}",
        "daily": forecast.get("daily"),
        "source": "Open-Meteo",
    }
```

Three details matter more than they look:

- **It returns a dictionary, never prints.** The model can only read what you send back.
- **It returns errors as data.** "No place called Portoo found" is something the model can fix by trying again. A Python crash is not. The same goes for a busy service: when Open-Meteo refuses a request it sends back `"error": true` and a `"reason"`, and without that check the model would receive an empty forecast and might fill the gap with a guess.
- **It includes `"source": "Open-Meteo"`.** We will need that for our rule in Step 6.

Test the tool alone before any model touches it:

```python
print(get_weather("Porto"))
```

If this fails, the agent will fail too, and you will waste an hour blaming the model. Test tools first, always.

> No internet, or the API is busy? Replace the body with a fake that returns a fixed dictionary, such as `{"place": "Porto, Portugal", "daily": {"precipitation_probability_max": [80, 40, 10]}, "source": "fake data"}`. The loop does not care where the data comes from.

## Step 3: Describe the Tool to the Model

The model does not see your Python code. It sees a **tool definition**: a name, a description and a JSON Schema for the arguments. This is the only thing it knows about your tool, so write it for the model.

```python
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get a 3-day forecast for a city: highest and lowest "
                       "temperature (°C) and chance of rain (%) per day.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name, e.g. Porto"}},
            "required": ["city"],
        },
    },
}]
FUNCTIONS = {"get_weather": get_weather}
```

`TOOLS` goes to the model. `FUNCTIONS` maps each tool name to the real function, so your loop can find it.

The Ollama Python library can also build the definition for you if you pass the function itself (`tools=[get_weather]`), using its type hints and a Google-style docstring. That is handy later. For learning, write the schema by hand: you see exactly what the model sees.

Good descriptions say what the tool returns and in which units. If the model calls the wrong tool or passes odd arguments, the description is the first thing to fix.

## Step 4: Write the Loop

Here is the heart of the agent. Read it slowly; devagar se vai ao longe.

```python
import json
from ollama import chat

MODEL = "qwen3:8b"


def run_agent(question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    while True:
        response = chat(model=MODEL, messages=messages, tools=TOOLS)
        message = response.message
        messages.append(message)
        if not message.tool_calls:
            return message.content
        for call in message.tool_calls:
            name, args = call.function.name, call.function.arguments
            result = run_tool(name, args)
            messages.append({"role": "tool", "tool_name": name,
                             "content": json.dumps(result)})
```

Line by line:

1. `messages` is the **message list**: the whole conversation so far. The model has no memory between calls; this list is its memory.
2. `chat(...)` sends the list and the tools to the model.
3. We append the model's reply to the list, **including its tool calls**. Forget this and the next turn makes no sense to the model.
4. No tool calls means the model has answered. We return its text.
5. Otherwise we run each tool call (a model can ask for several at once), and append each result as a message with `"role": "tool"`, the tool's name and the result as a string.
6. Then the loop goes round again.

And the small helper that runs a tool safely:

```python
def run_tool(name: str, args: dict) -> dict:
    if name not in FUNCTIONS:
        return {"error": f"There is no tool called {name}."}
    try:
        return FUNCTIONS[name](**args)
    except Exception as exc:
        return {"error": f"{name} failed: {exc}"}
```

The model can ask for a tool that does not exist, or pass a bad argument. Instead of crashing, we send the error back so the model can correct itself.

## Step 5: Add the Stop Rule and the Step Limit

Our loop already has a **stop rule**: stop when the model answers without a tool call. But `while True` is dangerous. A confused model can call the same tool again and again, and your agent burns time (or money, on a paid API) forever.

So we add a **step limit**. Replace `while True` with a counted loop:

```python
MAX_STEPS = 6

for step in range(1, MAX_STEPS + 1):
    ...  # the same body as before
return f"Stopped after {MAX_STEPS} steps without a final answer."
```

Six steps is plenty for a weather question; one call and one answer is the normal case. Pick a limit that is a little above what a good run needs. If you hit it often, the problem is your tool descriptions or your prompt, not the limit.

## Step 6: Add One Rule: Always Say Where the Answer Came From

Rules for an agent go in the **system message**, the first message in the list. Ours is short:

```python
SYSTEM = (
    "You are a travel helper. Use a tool whenever you need a fact. "
    "Never invent tool results. "
    "Rule: always say where the answer came from: name the tool and its source."
)
```

Why this rule? A good answer now ends with something like "Source: get_weather (Open-Meteo)". If an answer gives a forecast with no source, you know at a glance that the model made it up instead of calling the tool. One sentence in the prompt becomes a built-in test.

That is also why the tool returns `"source": "Open-Meteo"`: the rule only works if the source is in the data.

## The Complete Agent

Here is everything together, with logging added, in `agent.py`. It is 80 lines without the blank ones.

```python
import json

import requests
from ollama import chat

MODEL = "qwen3:8b"   # any model with tool support
MAX_STEPS = 6        # the step limit: never loop forever

SYSTEM = (
    "You are a travel helper. Use a tool whenever you need a fact. "
    "Never invent tool results. "
    "Rule: always say where the answer came from: name the tool and its source."
)


def get_weather(city: str) -> dict:
    """Look up a 3-day forecast for a city with the free Open-Meteo APIs."""
    geo = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1}, timeout=10,
    ).json()
    if not geo.get("results"):
        return {"error": f"No place called {city} found."}
    place = geo["results"][0]
    forecast = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "timezone": "auto",
            "forecast_days": 3,
        },
        timeout=10,
    ).json()
    if forecast.get("error"):  # e.g. a busy or rate-limited API
        return {"error": f"Forecast unavailable: {forecast.get('reason')}"}
    return {
        "place": f"{place['name']}, {place.get('country', '')}",
        "daily": forecast.get("daily"),
        "source": "Open-Meteo",
    }


TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get a 3-day forecast for a city: highest and lowest "
                       "temperature (°C) and chance of rain (%) per day.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name, e.g. Porto"}},
            "required": ["city"],
        },
    },
}]
FUNCTIONS = {"get_weather": get_weather}


def run_tool(name: str, args: dict) -> dict:
    if name not in FUNCTIONS:
        return {"error": f"There is no tool called {name}."}
    try:
        return FUNCTIONS[name](**args)
    except Exception as exc:  # a tool error becomes a message, not a crash
        return {"error": f"{name} failed: {exc}"}


def run_agent(question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    for step in range(1, MAX_STEPS + 1):
        response = chat(model=MODEL, messages=messages, tools=TOOLS)
        message = response.message
        messages.append(message)
        if not message.tool_calls:          # the stop rule
            print(f"[step {step}] final answer")
            return message.content
        for call in message.tool_calls:
            name, args = call.function.name, call.function.arguments
            print(f"[step {step}] tool call: {name}({args})")
            result = run_tool(name, args)
            print(f"[step {step}] result: {json.dumps(result)[:100]}")
            messages.append({"role": "tool", "tool_name": name,
                             "content": json.dumps(result)})
    return f"Stopped after {MAX_STEPS} steps without a final answer."


if __name__ == "__main__":
    print(run_agent("I'm in Porto this weekend. Do I need an umbrella?"))
```

Run it:

```bash
python agent.py
```

A good run prints a log like this (your numbers and wording will differ):

```text
[step 1] tool call: get_weather({'city': 'Porto'})
[step 1] result: {"place": "Porto, Portugal", "daily": {"time": [...], "temperature_2m_max": [...
[step 2] final answer
Yes, pack an umbrella: Saturday shows a high chance of rain in Porto...
Source: get_weather (Open-Meteo).
```

Two steps: one tool call, one answer, with the source named. That is an agent.

## Step 7: Read the Message List at Each Turn

The best way to understand an agent is to watch its message list grow. Here it is for the run above, turn by turn.

**Before step 1**, two messages:

```text
system:    You are a travel helper. ... always say where the answer came from ...
user:      I'm in Porto this weekend. Do I need an umbrella?
```

**After step 1**, the model asked for a tool and we added the result:

```text
system:    You are a travel helper. ...
user:      I'm in Porto this weekend. Do I need an umbrella?
assistant: (no text) tool_calls: get_weather(city="Porto")
tool:      {"place": "Porto, Portugal", "daily": {...}, "source": "Open-Meteo"}
```

**After step 2**, the model read the tool result and answered:

```text
...
assistant: Yes, pack an umbrella ... Source: get_weather (Open-Meteo).
```

Notice three things. The model sees **the whole list every time**; nothing is remembered elsewhere. The tool result is **just another message**. And the final answer is only as good as what is in the list: if the tool result were wrong, the answer would be wrong too.

To print the list yourself, add this helper and call it after each step:

```python
def show(messages):
    for m in messages:
        role = m["role"] if isinstance(m, dict) else m.role
        text = m["content"] if isinstance(m, dict) else (m.content or f"tool_calls: {m.tool_calls}")
        print(f"{role:>9}: {text[:90]}")
```

## Step 8: Add a Second Tool and Watch the Agent Choose

Now the fun part. Our travel helper should suggest indoor plans when it rains. We add a second tool that reads from our own small notes, so it needs no API at all:

```python
IDEAS = {
    "porto": ["Livraria Lello bookshop", "Serralves Museum", "a port wine cellar tour in Gaia"],
    "lisbon": ["Gulbenkian Museum", "Oceanário de Lisboa", "Time Out Market"],
}


def indoor_ideas(city: str) -> dict:
    """Indoor things to do in a city, from our own travel notes."""
    ideas = IDEAS.get(city.strip().lower())
    if not ideas:
        return {"error": f"No notes for {city} yet."}
    return {"city": city, "ideas": ideas, "source": "our travel notes"}
```

Describe it, and register it:

```python
TOOLS.append({
    "type": "function",
    "function": {
        "name": "indoor_ideas",
        "description": "Suggest indoor things to do in a city. Use it when the "
                       "weather is bad or the user asks for indoor plans.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name, e.g. Lisbon"}},
            "required": ["city"],
        },
    },
})
FUNCTIONS["indoor_ideas"] = indoor_ideas
```

The loop does not change at all. That is the beauty of it. Now ask a question that needs both tools:

```python
print(run_agent("Porto on Saturday: will it rain, and if so, what can I do indoors?"))
```

A typical run:

```text
[step 1] tool call: get_weather({'city': 'Porto'})
[step 1] result: {"place": "Porto, Portugal", "daily": {...}, "source": "Open-Meteo"}
[step 2] tool call: indoor_ideas({'city': 'Porto'})
[step 2] result: {"city": "Porto", "ideas": ["Livraria Lello bookshop", ...], "source": "our travel notes"}
[step 3] final answer
```

The model chose the weather tool first, saw rain, then chose the ideas tool. Some models call both tools in one step instead; our `for call in message.tool_calls` loop handles that already. The answer should now name **two** sources: Open-Meteo for the forecast and our travel notes for the ideas.

Try these to see the choice change:

- "What's the weather in Lisbon tomorrow?" should use only `get_weather`.
- "Give me rainy-day ideas for Lisbon." should use only `indoor_ideas`.
- "What's the capital of Portugal?" should use no tool at all.

If the agent picks the wrong tool, sharpen the descriptions. The words "use it when..." do a lot of work.

## Debugging: Log Every Step

When an agent misbehaves, the answer is almost always in the message list. Our `print` lines already show each tool call and result. When you need more, save the full list to a file after each run:

```python
with open("last_run.json", "w") as f:
    json.dump([m if isinstance(m, dict) else m.model_dump() for m in messages],
              f, indent=2, default=str)
```

(Do this inside `run_agent`, before each `return`.) Then ask three questions:

1. **Did the model ask for the right tool with the right arguments?** If not, fix the tool description or the system message.
2. **Did the tool return what you expected?** If not, fix the tool. Test it alone, as in Step 2.
3. **Did the answer match the tool result?** If not, the model is ignoring or inventing data. Make the rule stricter, or try a stronger model.

## Common Mistakes and Failure Modes

### Looping

The model calls the same tool again and again, often because the result looks like an error or does not answer the question. The step limit stops the damage. The fix is a clearer tool result: say plainly what happened ("No place called Portoo found. Check the spelling.").

### Invented Tool Results

The model answers with a forecast without calling the tool, or "remembers" a result it never received. Your rule helps you catch this: no source, no trust. Keep "Never invent tool results" in the system message, and check the log for a real tool call before you believe an answer.

### Forgetting to Append the Assistant Message

If you append only the tool result and not the model's message with its tool call, the model sees a tool answer to a question it never asked. Results get strange or the API complains. Always append `response.message` first.

### A Model Without Tool Support

Not every model can call tools. If the model never returns `tool_calls`, or Ollama replies with an error saying the model does not support tools, switch to one with the Tools tag.

### Slow Answers

Small local models can be slow, especially "thinking" models like Qwen3, which reason before they answer. Try a smaller size first, keep the tool list short, and keep tool results small: send the numbers the model needs, not a whole API response.

## Using a Cloud Chat API Instead

Every major chat API with tool calling uses the same loop: send messages and tools, run any tool calls, send the results back, repeat. Only the field names change, so check your provider's tool-calling docs. Keep the step limit: on a paid API, a runaway loop costs real money.

## When to Reach for a Framework

Your 80 lines are a real agent, and for one or two tools they are often all you need. Reach for a framework when you need things that are tedious to write well yourself:

- Many tools, with tracing and dashboards to see every run.
- Long conversations that need memory beyond one message list.
- Several agents handing work to each other.
- Retries, streaming, human approval steps and deployment helpers.

Now you know what the framework does underneath: when it misbehaves, look for the message list, the tool definitions and the stop rule. They are always there.

## Action Checklist

- [ ] Ollama installed, a tool-capable model pulled and answering
- [ ] `get_weather` tested alone before the agent uses it
- [ ] Tool definition with a clear description, units and required fields
- [ ] Loop appends the assistant message, then one `tool` message per call
- [ ] Stop rule: no tool calls means a final answer
- [ ] Step limit set (`MAX_STEPS`)
- [ ] Tool errors returned as data, never crashes
- [ ] System message with the rule: always say where the answer came from
- [ ] Every tool returns a `source`
- [ ] Log of each step, and the message list saved when something looks wrong
- [ ] Second tool added and three test questions tried

## Key Takeaways

- An agent is a loop: ask the model, run any tool it asks for, feed the result back, repeat until it answers.
- The model never runs tools; your code does. The message list is the agent's only memory.
- A stop rule and a step limit together keep the loop safe.
- One rule, "always say where the answer came from", turns honesty into something you can check.
- Adding a tool means adding a function and a description. The loop stays the same.

## Wrapping Up and Next Steps

You built an agent with your own hands, and you can see every message it reads. Now make it yours. This week's challenge: add a third tool your trip really needs, such as a currency converter or a list of train times from a file, ask a question that needs all three, and check that the answer names every source.

Then try breaking it on purpose: misspell a city, remove the step limit, delete the rule. Watching an agent fail teaches you more than watching it succeed.

Devagar se vai ao longe: slowly, you go far.
