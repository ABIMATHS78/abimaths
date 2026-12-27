## Introduction to Clean Field Data

Most survey data is not ruined in the analysis. It is ruined on day one, in the field, by a form that let people type anything.

One enumerator writes "Kg", another writes "kilo", a third writes "2,5" with a comma. Dates arrive as 03/04/26, which could be March or April. The same potato variety appears as "Peruanita", "peruanita " and "Peruvianita". Weeks later, someone spends three days cleaning a spreadsheet that should have taken an hour to analyse, and an AI assistant asked to "summarise the data" quietly counts three varieties where there is one.

The fix is **clean-by-design data collection**: building the rules into the form, the codes and the daily routine, so that clean data is the easiest thing to record. This cheat sheet collects those rules in one place. Keep it open while you design your next questionnaire, and come back to it the evening after every day of fieldwork.

The running example is a small potato-variety survey: farmers in a few communities report which varieties they planted, the area, the harvest and the price they received. Swap in your own topic. The rules are the same for a market price survey, a household questionnaire or a crop disease count.

### Who This Cheat Sheet Is for

This is for anyone who collects data away from a desk: agricultural extension officers, students doing thesis fieldwork, NGO and cooperative staff, community researchers and small research teams. You do not need to code to use most of it. The pandas section at the end is for whoever does the cleaning afterwards.

### What You Need

- A form tool that works offline on a phone or tablet. KoboToolbox and ODK are common free choices, and both read forms written in the XLSForm spreadsheet format used in the examples below.
- A spreadsheet program for the data dictionary.
- An AI chat assistant for drafting and checking (any of the major ones will do).
- Python with pandas, if you will clean exports in code.

## Tidy-Data Rules: The Shape of a Good Table

Before choosing a single question, decide what one row of your final table means. Everything else follows from that.

### The Three Rules

1. **One row per observation.** In a variety survey, the observation is usually one variety on one farm in one season, not one farmer.
2. **One column per variable.** Area, harvest, unit and price each get their own column. Never "2 ha / 1,800 kg".
3. **One table per kind of thing.** Farmers (name, community, age group) live in one table; plots or varieties live in another, linked by an ID.

### Wide Versus Long

A form often produces a **wide** table: `variety_1`, `harvest_1`, `variety_2`, `harvest_2` and so on. Analysis and AI tools prefer **long** tables, with a `variety` column and a `harvest_kg` column and one row each. In form tools, use a **repeat group** ("add another variety") instead of numbered copies of the same question, and the export will give you a separate, long table for the repeats.

### Checklist

- [ ] I can say in one sentence what one row means.
- [ ] No cell holds two values.
- [ ] Repeated questions use a repeat group, not numbered copies.
- [ ] Every table has an ID column that links it to the others.

## Naming Columns and IDs

Column names are read by people, by code and by AI. Make them boring and predictable.

### Column Name Rules

- Lowercase letters, numbers and underscores only: `harvest_kg`, not `Harvest (Kg)`.
- Start with a letter, keep it short, and never reuse a name.
- Put the unit in the name when it is fixed: `area_ha`, `price_pen_per_kg`, `altitude_m`.
- Use the same prefix for related questions: `hh_size`, `hh_head_sex`, `hh_head_age`.
- Write the name once in the form and never rename it in the middle of fieldwork. Renaming breaks every export that came before.

### ID Rules

Every farmer, household, plot and sample needs an ID that never changes and never repeats.

- Build IDs from codes, not names: `CUS-014-02` (community code, farmer number, plot number).
- Keep a fixed width with leading zeros (`014`, not `14`), and store IDs as text so spreadsheets do not strip the zeros.
- Do not put personal data in an ID. A name or phone number in an ID spreads to every table and every file you share.
- Keep the list that links IDs to names in a separate, protected file.

An ID pattern can be checked in the form itself:

```text
constraint:          regex(., '^[A-Z]{3}-[0-9]{3}-[0-9]{2}$')
constraint_message:  Use the pattern CUS-014-02
```

## Question Types and When to Use Each

Pick the narrowest question type that fits the answer. Every free-text box you remove is a cleaning job you never have to do.

| Answer looks like | Question type | Example |
| --- | --- | --- |
| One option from a fixed list | `select_one` | Main variety planted |
| Several options from a list | `select_multiple` | Pests seen this season |
| A whole number | `integer` | Number of household members |
| A number with decimals | `decimal` | Harvest in kilograms |
| A date | `date` | Planting date |
| A location | `geopoint` | Plot location |
| A photo | `image` | Tuber sample |
| Words you cannot predict | `text` | Farmer's comment on taste |
| Nothing to ask, worked out | `calculate` | Yield = harvest / area |

### Rules of Thumb

- Use `select_one` whenever there are fewer than about thirty sensible answers you can list in advance.
- Use `integer` or `decimal`, never `text`, for anything you will add up, average or plot.
- Keep `text` for comments, names of new varieties and "please specify" answers.
- Let the device record metadata for you: the `start`, `end`, `today` and `deviceid` question types fill themselves in and help you spot rushed or duplicated interviews.

## Coded Answers and "Other, Please Specify"

Coded answers mean every choice has a short, fixed **name** stored in the data and a friendly **label** shown on screen.

### The Choices Sheet

```text
list_name   name          label
variety     peruanita     Peruanita
variety     yungay        Yungay
variety     canchan       Canchán
variety     huayro        Huayro
variety     other         Other (please specify)
variety     dont_know     Don't know
```

The data will always say `canchan`, however the label is written or translated. You can fix a typo in a label at any time without touching the data.

### Rules for Codes

- Codes are lowercase, short and never change meaning. If a choice is retired, keep its code and stop showing it; do not reuse it for something else.
- Always include "Don't know" and, where it applies, "Refused" or "Not applicable". They are answers, and blanks are not.
- Order choices the same way in every list (for example, low to high for scales).

### "Other, Please Specify"

Add an `other` choice and a follow-up text question that only appears when it is chosen:

```text
type                 name            label                       relevant
select_one variety   variety         Main variety planted
text                 variety_other   Which other variety?        ${variety} = 'other'
```

After each week, read the `variety_other` answers. If the same new variety appears several times, add it to the list as a proper code and recode the earlier answers.

## Units, Dates and GPS

These three cause more cleaning than anything else. Decide them before the first interview.

### Units

- Pick one unit per measure and say it in the question label: "Harvest (kilograms)".
- If farmers think in local units (sacks, cargas, arrobas), ask for the number and the unit in two questions, then convert with a `calculate` field using a factor you have weighed or confirmed locally and written in the data dictionary.
- Never let a unit appear inside a number field. A `decimal` question cannot hold "kg", which is exactly the point.

### Dates

- Store dates in **ISO 8601** format: `YYYY-MM-DD`, for example `2026-12-26`. It sorts correctly, and nobody can confuse day and month.
- Use the form's `date` question type, which stores ISO dates whatever the phone displays.
- For times, store the time zone or keep everything in one stated zone.
- If you only know the month, use a month-only date appearance rather than inventing a day.

### GPS

- Use a `geopoint` question and record it standing in the plot, not at the farmer's house.
- Keep the accuracy value the device records. A point with 60 m accuracy is not good enough to tell two neighbouring plots apart.
- Exports usually split a point into latitude, longitude, altitude and accuracy columns. Keep all four.
- Treat coordinates of homes as personal data: round or remove them before sharing.

## Validation Rules and Skip Logic

Form tools can stop impossible answers at the moment they are typed, while the farmer is still there to correct them. The syntax below is XLSForm, used by KoboToolbox and ODK; other tools have similar fields with different names.

### Constraints: Stop Impossible Values

```text
name           type      constraint                        constraint_message
area_ha        decimal   . > 0 and . <= 20                 Area must be between 0 and 20 hectares
harvest_kg     decimal   . >= 0 and . <= 60000             Check the harvest: over 60 tonnes?
planting_date  date      . <= today()                      Planting date cannot be in the future
hh_size        integer   . >= 1 and . <= 30                Household size must be 1 to 30
```

The dot (`.`) means "this answer". Set limits wide enough for real extremes and tight enough to catch slips like an extra zero.

### Required and Relevant: Skip Logic

- `required` set to `yes` stops an enumerator moving on without an answer. Use it for IDs and key measures, and give a "Don't know" option so nobody is forced to invent data.
- `relevant` shows a question only when it applies: `${sold_harvest} = 'yes'` before asking the price.
- For `select_multiple` questions, use `selected(${pests}, 'late_blight')`.

### Cross-Checks Between Questions

```text
name            constraint                                constraint_message
harvest_sold_kg . <= ${harvest_kg}                        Cannot sell more than was harvested
harvest_date    . > ${planting_date}                      Harvest must be after planting
```

### Soft Warnings

Some values are unusual but possible. Instead of blocking them, add a `note` that appears with `relevant` set to the unusual condition ("Yield is above 40 t/ha. Please confirm with the farmer.") and a yes/no confirmation question.

## The Data Dictionary Template

A **data dictionary** is a table that explains every column: what it means, its type, its unit and its allowed values. It is the single most useful file you can hand to a colleague, a future you or an AI assistant.

### Template

```text
column            label                          type      unit      allowed values              notes
farmer_id         Farmer ID                      text      -         CUS-000-00 pattern          Links to farmers table
community         Community                      code      -         see list "community"
variety           Main variety planted           code      -         see list "variety"          other -> variety_other
area_ha           Area planted                   decimal   hectares  > 0 and <= 20
harvest_kg        Harvest                        decimal   kilograms 0 to 60000
price_pen_per_kg  Price received                 decimal   PEN/kg    > 0                         Blank if not sold
planting_date     Planting date                  date      ISO 8601  <= interview date
gps_accuracy      GPS accuracy                   decimal   metres    keep if <= 15
```

### Tips

- Build it from the form: the survey sheet already has the names, labels and types.
- Add a "missing values" row that says what blank, `dont_know` and `refused` mean.
- Version it with the form (`variety_survey_v3`), and note every change with a date.

## Daily Quality Checks

Errors are cheap to fix the same day and expensive a month later. Spend twenty minutes each evening on these.

### The Evening Checklist

- [ ] Count submissions per enumerator and per community. Is anyone far above or below the plan?
- [ ] Look for duplicate IDs.
- [ ] Check interview length using `start` and `end`. Ten-minute interviews for a forty-minute form need a conversation.
- [ ] Sort each number column and read the top and bottom five values.
- [ ] Read every "other, please specify" answer.
- [ ] Count "Don't know" by enumerator. A sudden rise often means a confusing question.
- [ ] Check GPS accuracy and that points fall in the right community.
- [ ] Write down every correction in a log: ID, column, old value, new value, reason, who.

### Never Edit the Raw Export

Keep the raw export untouched in a `raw/` folder. Make all corrections in a script or a correction log, so anyone can see what changed and why.

## AI Prompts for Survey Work

An AI chat assistant is a fast drafting partner for forms and checks. It still needs you to check every rule against reality.

> **Warning:** Never paste names, phone numbers, ID numbers, home locations or anything else that identifies a person into a chat assistant. Remove those columns first, or share only the column names and a few made-up example rows.

### Draft a Questionnaire

```text
You are helping me design a short field questionnaire.
Topic: potato varieties planted by smallholder farmers this season.
Interviews last at most 25 minutes, on a phone, offline.
One row in the final data = one variety on one farm.
Draft the questions as an XLSForm survey sheet (type, name, label, required,
relevant, constraint, constraint_message) and a choices sheet.
Use select_one wherever an answer can be listed, include "Don't know",
put units in labels, and use a repeat group for varieties.
List any question you think is ambiguous and why.
```

### Write Validation Rules

```text
Here is my survey sheet (pasted below). For each numeric and date question,
suggest a constraint and a constraint_message in XLSForm syntax.
Explain the limit you chose and what real situation could break it.
Add cross-question checks (for example, sold <= harvested).
Do not change question names.
```

### Build the Data Dictionary

```text
From this XLSForm survey and choices sheet, build a data dictionary table with
columns: column, label, type, unit, allowed values, notes.
Mark any question with no unit or no allowed range as "TO CHECK".
```

### Spot Outliers and Inconsistent Spellings

Share a summary rather than the whole file. In pandas, `df.describe()` and `df["variety"].value_counts()` produce it.

```text
Below are value counts for the "variety" column and summary statistics for the
number columns of a potato survey (no personal data). 
1. Group spellings that probably mean the same variety and propose one code each.
2. List values that look like unit or typing errors (extra zeros, grams instead
   of kilograms, decimal commas) and say why.
3. Do not invent corrections: mark anything uncertain as "ask the enumerator".
Return a table: original value, proposed value, reason, confidence.
```

### Check the Answer

Treat the assistant's output as a draft. Test every constraint on a phone with a few deliberately wrong answers before fieldwork, and confirm every proposed recode against your notes or the enumerator.

## Pandas Snippets: The Ten Most Common Clean-Ups

These assume the export is in `raw/variety_survey.csv` and the cleaned file goes to `clean/`.

### Load Safely

```python
import pandas as pd

df = pd.read_csv("raw/variety_survey.csv", dtype={"farmer_id": str})
```

Reading IDs as text keeps leading zeros (write the ID column name exactly as it appears in the export). If the file opens as one long column, the export used semicolons: add `sep=";"`.

### 1. Tidy Column Names

```python
df.columns = (df.columns.str.strip().str.lower()
              .str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_"))
```

### 2. Trim Spaces and Fix Case in Text

```python
df["variety"] = df["variety"].str.strip().str.lower()
```

### 3. Map Spellings to One Code

```python
fix = {"peruvianita": "peruanita", "canchán": "canchan", "huayro rojo": "huayro"}
df["variety"] = df["variety"].replace(fix)
```

### 4. Decimal Commas to Numbers

```python
df["harvest"] = pd.to_numeric(
    df["harvest"].astype(str).str.replace(",", ".", regex=False),
    errors="coerce")
```

`errors="coerce"` turns anything that is not a number into a blank, so you can find it in the next step instead of crashing.

### 5. Find What Failed to Convert

```python
bad = df[df["harvest"].isna()]
print(bad[["farmer_id", "harvest"]])
```

### 6. Standardise Units

```python
df["unit"] = df["unit"].str.strip().str.lower().replace(
    {"kilo": "kg", "kgs": "kg", "ton": "t", "tonne": "t"})
to_kg = {"kg": 1, "g": 0.001, "t": 1000}
df["harvest_kg"] = df["harvest"] * df["unit"].map(to_kg)
```

Check `df["unit"].value_counts()` first. Any unit missing from `to_kg` becomes a blank, so nothing is converted by guesswork.

### 7. Parse Dates to ISO 8601

```python
df["planting_date"] = pd.to_datetime(df["planting_date"], format="%d/%m/%Y",
                                     errors="coerce")
```

Always give `format`, so 03/04 is read the way your form recorded it.

### 8. Find Duplicate IDs

```python
dupes = df[df.duplicated(subset=["farmer_id", "variety"], keep=False)]
```

### 9. Flag Values Outside the Allowed Range

```python
df["flag_area"] = ~df["area_ha"].between(0.01, 20)
```

Flag, then check. Do not delete a row just because it is unusual.

### 10. Save the Clean File and the Log

```python
df.to_csv("clean/variety_survey_clean.csv", index=False)
```

Save your correction log beside it, and keep the script: it is the record of every change.

## A Before-and-After Example: The Potato-Variety Survey

Here is what five rows of a free-text form looked like after the first week of a post-harvest survey about the 2025-26 season:

```text
Farmer       Variety        Harvest   Unit   Planted     Area
Rosa Q.      Peruanita      1800      Kg     12/10/25    0.5
14           peruanita      2,5       ton    10/12/2025  1
CUS-022      Peruvianita    950       kilo   Oct 3       0,25
CUS-022      Peruvianita    950       kilo   Oct 3       0,25
CUS-031      yungay         180000    kg     2025-10-08  0.8
```

Problems: names in the ID column, an ID that lost its community code, three spellings of one variety, three ways to write kilograms, a unit in tonnes, decimal commas, four date formats, a duplicated row and a harvest with an extra zero (180,000 kg from 0.8 ha would be 225 tonnes per hectare, which is not possible).

After the same survey was rebuilt with codes, constraints and ISO dates, and the first week's data was cleaned with the snippets above:

```text
farmer_id    variety     harvest_kg  area_ha  planting_date  flag
CUS-007-01   peruanita   1800        0.50     2025-10-12
CUS-014-01   peruanita   2500        1.00     2025-12-10     check date
CUS-022-01   peruanita   950         0.25     2025-10-03
CUS-031-01   yungay      18000       0.80     2025-10-08     confirmed with enumerator
```

Four rows instead of five, one spelling per variety, one unit, one date format and every correction written in the log. The second farmer's date is flagged because a December planting is unusual for that community: it stays in the data until someone confirms it.

## Common Mistakes

- **Free text for numbers.** It invites units, commas and words into columns you need to add up.
- **Names as IDs.** Two farmers share a name; one farmer spells it two ways; and every shared file now holds personal data.
- **No "Don't know" option.** People invent answers to get past a required question.
- **Renaming questions mid-survey.** Old and new exports no longer stack.
- **Limits that are too tight.** A real but large farm gets rejected and the enumerator types a smaller, false number.
- **Cleaning in the raw file.** Nobody can tell later what was changed or why.
- **Pasting the full export into a chat assistant.** It may contain personal data, and the assistant cannot ask the enumerator what a value meant.
- **Trusting AI recodes blindly.** "Huayro" and "Huayro rojo" may really be different varieties to the farmers who grow them.
- **Skipping the pilot.** Ten test interviews find most confusing questions before they reach hundreds of farmers.

## Key Takeaways

- Decide what one row means before writing any question.
- Use coded answers, number types, ISO 8601 dates and `geopoint` instead of free text.
- Build IDs from codes, keep them as text, and keep names in a separate protected file.
- Put constraints, required answers and skip logic in the form, so errors are caught while the farmer is still there.
- Keep a data dictionary and a correction log, and never edit the raw export.
- Run the evening checklist every day of fieldwork.
- Use AI to draft questionnaires, rules and dictionaries and to spot odd values, with no personal data, and check everything it suggests.

## Wrapping Up

Clean data is not luck, and it is not a cleaning marathon at the end. It is a handful of decisions made before the first interview: one row per observation, codes instead of free text, units and dates fixed in the form, rules that catch slips on the spot and twenty minutes of checks each evening.

Start small. Take the form you are using now, pick its three messiest questions and give them a code list, a number type or a constraint. Write the data dictionary for those columns. Then run one pilot interview and read the export the same evening. The farmers' time is precious; data that is ready to analyse from day one is how you respect it.
