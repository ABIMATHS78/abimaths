## Introduction to Spreadsheet Formulas with AI

A **formula prompt** is a short message to an AI chat assistant that describes your sheet so precisely that the formula it writes back works the first time you paste it. Most people type "how do I add up sales by region?" and get a generic answer built for a sheet that is not theirs: wrong columns, wrong app, wrong separators. Then they spend twenty minutes fixing a formula that should have taken twenty seconds.

The secret is not knowing more functions. It is describing your sheet the way you would describe it to a helpful colleague sitting next to you: which app you use, what is in each column, what a few rows look like and where the answer should go. Do that, and the assistant stops guessing.

This cheat sheet gives you a reusable "describe your sheet" block, copy-ready prompts for the fifteen jobs that teachers, nurses and shop owners ask me about most, a prompt that makes the assistant explain its formula line by line, and debugging prompts for the four error messages everyone meets sooner or later. You will also see the differences between Excel and Google Sheets that you must mention, how to test safely on a copy, when a pivot table is the better answer, and how to keep pupils' and patients' names out of public tools. My rule, as always: ask clearly, check carefully.

## Who This Cheat Sheet Is for and What You Need

This guide is for people who use spreadsheets at work but never trained in them: a teacher with a marks sheet, a ward nurse tracking training dates or supplies, a shop owner keeping stock and sales. If you have ever copied a formula from a forum and hoped for the best, this is for you.

### What You Need

- **Excel or Google Sheets.** Any recent version works, but the version matters for some functions, so you will learn how to find it below.
- **Any AI chat assistant.** Every prompt here is plain text. It also works with the assistants built into the apps, such as Copilot in Excel and Gemini in Google Sheets, if your account has them.
- **A copy of your sheet to practise on.** Never test a new formula on the only copy of something important.

### How to Find Your Version

In Excel, open **File > Account** and look under Product Information. If it says Microsoft 365, you have every function in this guide. If it says Excel 2021 or 2024, you have almost all of them. If it says 2019 or older, you will need the older alternatives I give for lookups and splitting text. Google Sheets has no versions: everyone uses the same current app in the browser.

## The "Describe Your Sheet" Block

This block is the most important habit in the whole guide. You paste it at the top of every formula prompt. It takes two minutes to fill in once, and you can reuse it for months.

### The Five Things to Include

| Field | What to write | Why it matters |
|---|---|---|
| App and version | "Excel for Microsoft 365" or "Google Sheets" | Functions and argument order differ |
| Sheet name | The tab name exactly, such as `Sales` | Formulas that use other tabs need it |
| Columns | Each column letter with its header and type | The assistant needs letters, not just names |
| Sample rows | Three made-up rows that look like your real data | Shows formats: dates, text, numbers |
| Where the result goes | The cell, and whether you will fill it down | Decides `$` signs and ranges |

### The Template

Copy this into a notes file and fill in the brackets:

```
MY SHEET
App: [Excel for Microsoft 365 / Excel 2021 / Excel 2019 / Google Sheets]
Separator: [comma or semicolon, whatever my formulas use]
Sheet name: [tab name]
Headers are in row 1. Data runs from row 2 to about row [number].
Columns:
A = [header] ([text / number / date dd/mm/yyyy / yes-no])
B = [header] ([type])
C = [header] ([type])
Sample rows (made up):
[row 2 values]
[row 3 values]
[row 4 values]
The result goes in: [cell], and I will fill it down to row [number].

TASK
[What you want, in one or two plain sentences, using column letters.]
Give me one formula, then explain each part in one line.
```

### A Filled-In Example

Here is the running example, a small shop's sales log:

```
MY SHEET
App: Google Sheets
Separator: comma
Sheet name: Sales
Headers are in row 1. Data runs from row 2 to about row 400.
Columns:
A = Date (date, dd/mm/yyyy)
B = Region (text: North, South, East, West)
C = Sales (number, manat, no currency symbol)
D = Product (text)
Sample rows (made up):
02/12/2026 | North | 45 | Tea set
02/12/2026 | South | 120 | Carpet runner
03/12/2026 | North | 30 | Honey jar
The result goes in: G2, one cell only.

TASK
Sum sales in column C where region is North.
Give me one formula, then explain each part in one line.
```

The answer you want back is `=SUMIFS(C:C, B:B, "North")`: `C:C` is the column to add up, `B:B` is the column to check and `"North"` is what to match. Notice that the prompt names the column letters, the app and the exact spelling of the region. That is why it works first time.

## Excel or Google Sheets: Say Which One

Most everyday formulas are identical in both apps. A few are not, and these are the ones that make a copied formula fail. Always name your app, and if you use Excel, your version.

### Functions That Differ

| Job | Excel | Google Sheets |
|---|---|---|
| Split text into cells | `TEXTSPLIT` (Microsoft 365, Excel 2024 and Excel for the web) | `SPLIT` |
| Lookups with `XLOOKUP` | Microsoft 365, Excel 2021 and 2024, not 2019 or older | Yes |
| `FILTER`, `SORT`, `UNIQUE` | Microsoft 365, Excel 2021 and 2024 | Yes |
| Sort order argument | `1` ascending, `-1` descending | `TRUE` ascending, `FALSE` descending |
| `FILTER` when nothing matches | Optional third argument, such as `"None"` | Wrap it: `IFERROR(FILTER(...), "None")` |
| Result blocked by other data | `#SPILL!` | `#REF!` with "Array result was not expanded" |
| Database-style questions | Not available | `QUERY` |

### Commas or Semicolons

In many countries, including Azerbaijan and much of Europe, formulas use semicolons between arguments, because the comma is the decimal mark: `=SUMIFS(C:C; B:B; "North")`. Excel follows your computer's regional settings. Google Sheets follows the spreadsheet's locale, under **File > Settings**. Look at any formula already in your sheet, see which one it uses, and put that in the "Separator" line of your block. Otherwise you will get a formula that looks perfect and refuses to work.

## Lookups: Find a Value in Another Table

Lookups answer "find this code over there and bring back its price, name or class". For these prompts, imagine an `Orders` tab with product codes in column B and a `Prices` tab with codes in column A, names in column B and prices in column C.

### Job 1: XLOOKUP

```
[MY SHEET block for the Orders tab, plus:]
Another tab called Prices has: A = Code, B = Product name, C = Price.
TASK
In D2 of Orders, look up the code in B2 on the Prices tab and return
the price. If the code is missing, show "Not found". I will fill down.
```

Expected answer: `=XLOOKUP(B2, Prices!A:A, Prices!C:C, "Not found")`. This works in Google Sheets and in Excel 2021, 2024 and Microsoft 365.

### Job 2: INDEX and MATCH for Older Excel

If you are on Excel 2019 or older, add "I do not have XLOOKUP" to the task. You should get:

```
=IFERROR(INDEX(Prices!C:C, MATCH(B2, Prices!A:A, 0)), "Not found")
```

The `0` in `MATCH` means "exact match only". Without it, Excel may return the wrong row without any warning, which is far worse than an error.

## Conditional Sums and Counts

These are the formulas that replace a calculator and a highlighter pen.

### Job 3: SUMIFS

For two conditions, such as North sales in December 2026, say both conditions and the date format:

```
[MY SHEET block for Sales]
TASK
In G3, sum column C where column B is "North" and the date in column A
is in December 2026. Put the region in a cell (G1) so I can change it.
```

A good answer:

```
=SUMIFS(C:C, B:B, G1, A:A, ">="&DATE(2026,12,1), A:A, "<="&DATE(2026,12,31))
```

Remember that `SUMIFS` puts the column to add up **first**, unlike the older `SUMIF`, which puts it last. This trips up almost everyone once.

### Job 4: COUNTIFS and AVERAGEIFS

A teacher's marks sheet with A = Pupil ID, B = Class, C = Score:

```
TASK
In F2, count how many pupils in class 7A scored 50 or more.
In F3, give the average score for class 7A.
```

Expected: `=COUNTIFS(B:B, "7A", C:C, ">=50")` and `=AVERAGEIFS(C:C, B:B, "7A")`.

## Pull Out, Sort and De-Duplicate Lists

These functions return a whole block of results from one formula. The block "spills" into the cells below and to the right, so those cells must be empty.

### Job 5: FILTER

```
TASK
On a new tab, show every row from Sales!A2:D400 where the region is
"North". If there are none, show "None". The result starts in A2.
```

Excel answer: `=FILTER(Sales!A2:D400, Sales!B2:B400="North", "None")`.
Google Sheets answer: `=IFERROR(FILTER(Sales!A2:D400, Sales!B2:B400="North"), "None")`.

This is exactly why you name your app: in Google Sheets, a third argument is read as another condition, not as the "if empty" text.

### Job 6: SORT and UNIQUE

```
TASK
In F2, list each region once, sorted A to Z.
In H2, show Sales!A2:D400 sorted by sales, biggest first.
```

`=SORT(UNIQUE(Sales!B2:B400))` works in both apps. If the data stops before row 400, the empty rows add one blank entry (Excel shows it as 0) to the list; wherever `FILTER` exists (Microsoft 365, Excel 2021 and 2024, Google Sheets) you can ask for a version that drops blanks, such as `=SORT(UNIQUE(FILTER(Sales!B2:B400, Sales!B2:B400<>"")))`. For the second, Excel uses `=SORT(Sales!A2:D400, 3, -1)` and Google Sheets uses `=SORT(Sales!A2:D400, 3, FALSE)`. The `3` means "the third column of the range", which is Sales.

## Cleaning Messy Text

Names typed by five different people, codes pasted from emails: cleaning comes before every lookup.

### Job 7: TRIM and PROPER

```
TASK
Column A has customer names with extra spaces and random capitals,
like "  aYSEL   mammadova ". In B2, give a clean version: single spaces,
no spaces at the ends, capital first letters. I will fill down.
```

Expected: `=PROPER(TRIM(A2))`. If spaces survive, the text probably came from a web page and contains non-breaking spaces. Ask for a version that swaps them first: `=PROPER(TRIM(SUBSTITUTE(A2, CHAR(160), " ")))`.

### Job 8: Splitting Names and Codes

Product codes such as `TEA-0142-RED` in column A, to be split into three cells:

- Google Sheets: `=SPLIT(A2, "-")`
- Excel for Microsoft 365 or 2024: `=TEXTSPLIT(A2, "-")`
- Older Excel: ask for **Data > Text to Columns**, or for `LEFT` and `FIND` formulas, for example `=LEFT(A2, FIND("-", A2)-1)` for the first part.

## Dates and Ages

Dates cause more confusion than any other column, because a date that looks right may really be text. Always state the format in your block.

### Job 9: Age from a Date of Birth

```
TASK
Column B has dates of birth (dd/mm/yyyy). In C2, show the age in
whole years today. I will fill down.
```

Expected: `=DATEDIF(B2, TODAY(), "Y")`. It works in both apps. `"Y"` means complete years; `"M"` gives complete months, handy for ages of babies on a clinic list.

### Job 10: Days Until a Due Date

A nurse's training tracker with C = Certificate expiry date:

```
TASK
In D2, show how many days until the date in C2. In E2, show
"Renew soon" if it is 30 days or fewer away, otherwise leave blank.
```

Expected: `=C2-TODAY()` in D2 (format the cell as a number, not a date) and `=IF(C2-TODAY()<=30, "Renew soon", "")` in E2. Two things to add to the prompt once you see the answer: a blank expiry cell counts as a date long ago, so ask for `=IF(C2="", "", IF(C2-TODAY()<=30, "Renew soon", ""))`, and certificates that have already expired also show "Renew soon", so ask for a separate "Expired" label when `C2<TODAY()` if your ward needs to see those first.

## Bands, Flags and Highlights

These jobs turn numbers into decisions you can see at a glance.

### Job 11: Grade Bands

Put your bands in a small table, so changing a boundary does not mean editing hundreds of formulas. Say F2:F5 holds 0, 50, 65, 80 and G2:G5 holds Not yet, Pass, Merit, Distinction:

```
TASK
In D2, return the grade for the score in C2 using the band table in
F2:G5 (lowest score of each band in F). I will fill down.
```

Expected: `=XLOOKUP(C2, $F$2:$F$5, $G$2:$G$5, "Check", -1)`. The `-1` means "exact match, or the next smaller value", so 72 becomes Merit. Without a table, the answer is `=IFS(C2>=80, "Distinction", C2>=65, "Merit", C2>=50, "Pass", TRUE, "Not yet")`. The `$` signs keep the band table fixed as you fill down.

### Job 12: Stock Reorder Flags

A stock sheet with A = Item, B = In stock, C = Reorder level:

```
TASK
In D2, show "Reorder" when the stock in B2 is at or below the
reorder level in C2, otherwise "OK". I will fill down.
```

Expected: `=IF(B2<=C2, "Reorder", "OK")`.

### Job 13: Conditional Formatting Rules

Conditional formatting colours cells automatically. Ask for the rule and the clicks:

```
TASK
Colour the whole row A:D pale red when B is at or below C.
Give me the custom formula and the menu steps for my app.
```

The formula is `=$B2<=$C2`, applied to A2:D400. The `$` before the letters locks the columns so the whole row is coloured. In Excel: **Home > Conditional Formatting > New Rule > Use a formula to determine which cells to format**. In Google Sheets: **Format > Conditional formatting**, then choose **Custom formula is** under Format rules.

### Job 14: Finding Duplicates

```
TASK
Column A has pupil IDs. Highlight any ID that appears more than once,
and in E2 show "Duplicate" next to repeated IDs. I will fill down.
```

Rule formula: `=COUNTIF($A$2:$A$500, A2)>1`. Helper column: `=IF(COUNTIF($A$2:$A$500, A2)>1, "Duplicate", "")`. Check the duplicates by eye before deleting anything. To remove them, Excel has **Data > Remove Duplicates** and Google Sheets has **Data > Data cleanup > Remove duplicates**.

## Dropdowns with Data Validation

### Job 15: A Dropdown List

Dropdowns stop "Paid", "paid" and "PAID " from becoming three different answers that break your `COUNTIFS`.

```
TASK
In column E (rows 2 to 400), make a dropdown with Paid, Unpaid and
Partly paid. Keep the list on a tab called Lists in A2:A4.
Give me the menu steps for my app.
```

In Excel: select E2:E400, then **Data > Data Validation**, choose **List** under Allow and set the source to `=Lists!$A$2:$A$4`. In Google Sheets: select E2:E400, then **Insert > Dropdown** (or **Data > Data validation**), choose **Dropdown (from a range)** and enter `Lists!A2:A4`.

## Ask for a Line-by-Line Explanation

Never paste a formula you cannot explain. You will need to fix it one day, and an explanation also helps you catch a misunderstanding before it costs you.

### The Explanation Prompt

```
Explain this formula for a beginner, one line per part, in the order
the spreadsheet works it out. Then tell me one situation where it
would give a wrong answer without showing an error.

=SUMIFS(C:C, B:B, G1, A:A, ">="&DATE(2026,12,1), A:A, "<="&DATE(2026,12,31))
```

The last sentence is the clever part. It makes the assistant think about silent failures, such as a region typed "North " with a trailing space, which `SUMIFS` would simply skip.

### Check It With a Hand Count

Pick three or four rows you can add up in your head and compare. If you can filter the sheet to North and December and the status bar total matches the formula, you can trust it.

## Debugging Prompts for Error Messages

When a formula fails, give the assistant three things: the exact formula, the exact error, and one example of a cell where it fails.

### The Fix-It Template

```
[MY SHEET block]
This formula is in D2: [paste formula]
It shows: [#N/A / #VALUE! / #REF! / #SPILL!]
In the failing row, the cells contain: [B2 = "TEA-0142", ...]
Tell me the most likely causes in order, how to check each one,
and the corrected formula.
```

### #N/A: Not Found

Usually a lookup cannot find the value. The usual causes are extra spaces, codes stored as text in one tab and as numbers in the other, or a range that misses the last rows. Try `=ISNUMBER(B2)` on both sides to see which is which.

### #VALUE!: Wrong Type

A formula expected a number or date and got text. Typical case: dates typed as text in a different format, such as 12/31/2026 on a sheet that expects dd/mm/yyyy. `=ISNUMBER(A2)` returns FALSE for a date that is really text.

### #REF!: Broken Reference

A cell the formula pointed to has been deleted, or a pasted formula now points off the edge of the sheet. In Google Sheets, `#REF!` can also mean a result was blocked by other data, or that a formula refers to itself.

### #SPILL!: No Room

Excel's `FILTER`, `SORT` or `UNIQUE` result needs empty cells and something is in the way, often a single space or a merged cell. Clear the cells below and to the right. Google Sheets shows the same problem as `#REF!` with "Array result was not expanded".

## Test on a Copy First

AI-written formulas are usually right when the prompt is clear, and occasionally wrong in a way that looks right. Testing on a copy costs two minutes.

### The Safe Testing Routine

1. Make a copy: **File > Save a Copy** or **File > Save As** (Excel) or **File > Make a copy** (Google Sheets).
2. Paste the formula into one cell and check it against a row you can work out yourself.
3. Fill it down and look at the first, the last and any blank rows.
4. Add one tricky test row: a blank cell, a misspelling, a zero.
5. Only then copy the formula into the real sheet.

### Checklist Before You Trust a Formula

- [ ] My prompt named the app, version and separator.
- [ ] I gave column letters and three sample rows.
- [ ] I can explain every part of the formula.
- [ ] I checked it against a hand count.
- [ ] I tested a blank and a misspelled row.
- [ ] The formula fills down without the ranges sliding.
- [ ] I tested on a copy before touching the real sheet.

## When to Ask for a Pivot Table Instead

If you find yourself writing the same `SUMIFS` twelve times, once for each month, or once for each region and product, stop. That is a summary table, and a pivot table builds it in a few clicks with no formulas to break.

### The Pivot Prompt

```
[MY SHEET block]
TASK
I want total sales per region (rows) and per month (columns).
Should I use a pivot table or formulas? If a pivot table, give me
the click-by-click steps for my app, including grouping dates by month.
```

In Excel, start from **Insert > PivotTable**; in Google Sheets, **Insert > Pivot table**. Use formulas when the result must sit inside a specific layout, such as a report card. Use a pivot table when you want to explore totals and change your mind about the grouping.

## Keep People's Data Safe

A formula never needs a real name. It only needs the shape of your data.

### The Dummy Data Rule

Make up your three sample rows. Replace names with IDs like `P-017`, change dates and amounts, and never paste pupil names, patient details, diagnoses, phone numbers or customer addresses into a public AI tool. A formula built on made-up rows works exactly the same on real ones.

### Built-In Assistants and Work Accounts

Assistants inside Excel or Google Sheets can read the open file, which is convenient and also means real data is shared with them. Before you use one with records about pupils, patients or customers, check your school, hospital or company policy, or ask your IT team which tools are approved.

## Common Mistakes

- **Leaving out the app.** You get Excel's `TEXTSPLIT` in Google Sheets, or `-1` where Sheets wants `FALSE`.
- **Describing columns by name only.** "The sales column" is a guess; "column C = Sales" is a fact.
- **Forgetting the separator.** A comma formula in a semicolon locale fails before it even calculates.
- **Skipping the `$` signs.** Ranges slide down as you fill, and the last rows quietly look at empty cells.
- **Trusting a result with no error.** Silent mistakes, like a skipped "North " with a space, are the dangerous ones.
- **Typing values that should be dropdowns.** Every spelling variant becomes a separate category.
- **Testing on the real sheet.** One wrong fill-down can overwrite a whole column.
- **Pasting real names into a public tool.** Dummy rows give exactly the same formula.

## Key Takeaways

- The "describe your sheet" block, with app, columns, sample rows and target cell, is what makes formulas work first time.
- Name your app and version, because `TEXTSPLIT`, `SORT`, `FILTER` and errors behave differently in Excel and Google Sheets.
- Fifteen jobs, from `XLOOKUP` and `SUMIFS` to grade bands, reorder flags and dropdowns, cover most everyday spreadsheet work.
- Ask for a line-by-line explanation and one silent failure, then check with a hand count.
- Debug with the exact formula, the exact error and the failing row.
- Test on a copy, reach for a pivot table when you repeat the same formula, and never share real people's data.

## Wrapping Up

You do not need to memorise a single function to get excellent formulas from AI. You need a clear description of your sheet and the habit of checking what comes back. Fill in your "describe your sheet" block today for the sheet you use most, pick one job from this cheat sheet that would save you time this week, and try it on a copy. Ask clearly, check carefully, and let the spreadsheet do the adding up.
