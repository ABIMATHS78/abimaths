## Introduction to Subtitling with Whisper

Your short film is locked. The colour is graded, the sound mix is done, and the festival deadline is in ten days. Then you read the submission form: English subtitles required. Typing every line by hand and timing it frame by frame can eat three or four evenings for a fifteen-minute film. Paying a subtitling service may not fit a budget that already went on the sound mix.

**Whisper** is a free, open-source speech recognition model that listens to your dialogue and writes it down with timecodes. Run it on your own computer and it gives you a first draft of your subtitle file in minutes, with no upload and no subscription. The draft will not be perfect. It will misspell your characters' names, invent words over music and split lines in odd places. That is fine. Action! Then we fix it in the edit.

### Who This Guide Is For

This guide is for directors, editors, producers and film students who need subtitles for a short film, a documentary, a music video or a festival screener. You should be comfortable typing a few commands into a terminal. You do not need to be a programmer: there is one short Python script to copy, and every other step uses ready-made tools.

### What You Need

- A computer with Python 3.9 or newer. A graphics card speeds things up but is not required for a short film.
- **ffmpeg**, the free command-line tool for audio and video.
- About 2 GB of free disk space for the Whisper models.
- A free subtitle editor: **Subtitle Edit** or **Aegisub**.
- An export of your locked cut, the exact version you will submit.

### What You Will Have at the End

By the end you will have a timed SRT file in the film's language, a translated SRT file with the same timings, a quality check that catches lines that are too long or too fast, and both a burned-in screener copy and a clean sidecar file ready for delivery.

## How Whisper Turns Dialogue into Subtitles

Whisper listens to the audio in windows of about 30 seconds and predicts the text spoken in each window, along with start and end times. Turn on **word timestamps** and it also estimates when each word starts and ends. Those word times are what let you rebuild the text into proper subtitle lines instead of accepting whatever chunks the model produced.

Two things follow from how it works:

1. **It guesses when there is no speech.** Over music, wind or a long silence, Whisper sometimes "hears" phrases that nobody said, or repeats the last line again and again. You will switch on voice activity detection to stop this.
2. **It does not know your world.** A character called Awa, a place like the Grand Marché or a word in Mooré is not in its everyday vocabulary. You will give it a short glossary so it spells them right more often.

### Which Whisper to Install

There are two popular ways to run the same models:

| Tool | What it is | Best for |
|---|---|---|
| **openai-whisper** | The original project, with a ready `whisper` command | Quick results from one command |
| **faster-whisper** | A faster re-implementation of the same models | Speed on a normal laptop, voice activity detection, scripting |

This guide uses faster-whisper for the main workflow because it runs well on a laptop processor and has voice activity detection built in. The openai-whisper command is shown as a one-line alternative.

### Choosing a Model Size

Bigger models are more accurate and slower. The original project lists these sizes:

| Model | Parameters | Graphics memory | Relative speed | Use it for |
|---|---|---|---|---|
| tiny | 39 M | about 1 GB | about 10x | Testing your setup |
| base | 74 M | about 1 GB | about 7x | Clear speech, quick drafts |
| small | 244 M | about 2 GB | about 4x | A good default on a laptop |
| medium | 769 M | about 5 GB | about 2x | Accents, noisy locations, translation |
| large | 1550 M | about 10 GB | 1x | The most accurate result |
| turbo | 809 M | about 6 GB | about 8x | Fast, accurate transcription |

Two rules of thumb. Start with **small** and only move up if the draft has too many errors to fix comfortably. And note that **turbo is not trained for translation**: if you ask it to translate, it returns the original language. For translation with Whisper itself, use medium or large.

### Check Your Language First

Whisper understands around a hundred languages, including French, Portuguese, Arabic, Hausa, Yoruba, Swahili and Lingala, but quality varies a lot from language to language. Many languages spoken on screen in West Africa, such as Mooré, Dioula and Fulfulde, are not in its list at all. If your film mixes French and Mooré, Whisper can draft the French lines, but you will type and time the Mooré lines yourself in the subtitle editor. Do not trust automatic language detection on a mixed film: set the language yourself.

## Step-by-Step: From Locked Cut to SRT File

Here is the whole workflow at a glance:

1. Extract the dialogue track with ffmpeg.
2. Transcribe it with faster-whisper into a timed SRT file.
3. Clean up names, line length and reading speed.
4. Translate the subtitles without touching the timecodes.
5. Review everything in a subtitle editor against the picture.
6. Burn in a screener copy or deliver a sidecar file.

### Step One: Install the Tools

Create a project folder, a virtual environment and install faster-whisper:

```bash
python3 -m venv whisper-env
source whisper-env/bin/activate      # on Windows: whisper-env\Scripts\activate
pip install faster-whisper
```

Install ffmpeg from your system's package manager: `brew install ffmpeg` on macOS, `sudo apt install ffmpeg` on Ubuntu, or `winget install Gyan.FFmpeg` on Windows. Check it with `ffmpeg -version`.

One known snag, seen in December 2026: a fresh install of faster-whisper 1.2.1 pulled in version 19 of its audio library, `av`, and transcription stopped with `TypeError: open() got an unexpected keyword argument 'metadata_errors'`. If you see that error, run `pip install "av<19"` and try again.

### Step Two: Extract the Dialogue Track

Always work from your **locked cut**. If you transcribe a rough cut and the editor trims two seconds later, every subtitle after that point is out of sync.

Whisper works at 16,000 samples per second in mono, so give it exactly that:

```bash
ffmpeg -i my_film_locked.mov -vn -ac 1 -ar 16000 -c:a pcm_s16le dialogue.wav
```

- `-vn` drops the picture.
- `-ac 1` mixes down to mono.
- `-ar 16000` resamples to 16 kHz.

If your sound mixer delivered **stems**, use the dialogue stem instead of the full mix. No music, no effects, and far fewer invented lines. It is the single biggest accuracy gain in this whole guide.

### Step Three: Transcribe to a Timed SRT File

Save this script as `make_subs.py` in the same folder. It transcribes with word timestamps, skips silence and music with voice activity detection, and then regroups the words into subtitles that follow common rules: no more than 42 characters per line, two lines at most, no longer than seven seconds on screen.

```python
"""make_subs.py: dialogue.wav -> film.srt, with subtitle-friendly line lengths."""
import sys
from faster_whisper import WhisperModel

AUDIO = sys.argv[1] if len(sys.argv) > 1 else "dialogue.wav"
OUT = sys.argv[2] if len(sys.argv) > 2 else "film.srt"
LANG = "fr"                 # the language spoken in the film; None = auto-detect
MODEL = "small"             # tiny, base, small, medium, large-v3, turbo
MAX_LINE = 42               # characters per line
MAX_CHARS = 2 * MAX_LINE    # two lines per subtitle
MAX_DUR = 7.0               # seconds on screen, at most
MIN_DUR = 0.83              # about 20 frames at 24 fps
GLOSSARY = "Awa, Ouagadougou, FESPACO, Moussa, the Grand Marché."

model = WhisperModel(MODEL, device="cpu", compute_type="int8")
segments, info = model.transcribe(
    AUDIO,
    language=LANG,
    beam_size=5,
    word_timestamps=True,
    vad_filter=True,
    vad_parameters=dict(min_silence_duration_ms=500),
    initial_prompt=GLOSSARY,
)
print(f"Language: {info.language} ({info.language_probability:.0%})")

# 1. Collect every word with its start and end time.
words = [w for seg in segments for w in seg.words]

# 2. Group words into subtitles: break on length, duration, a pause or a full stop.
cues, cur = [], []
for w in words:
    text = "".join(x.word for x in cur + [w]).strip()
    too_long = len(text) > MAX_CHARS or (cur and w.end - cur[0].start > MAX_DUR)
    pause = cur and w.start - cur[-1].end > 0.6
    if cur and (too_long or pause):
        cues.append(cur)
        cur = []
    cur.append(w)
    if w.word.strip().endswith((".", "?", "!")) and len("".join(x.word for x in cur)) > 15:
        cues.append(cur)
        cur = []
if cur:
    cues.append(cur)


def two_lines(text):
    """Split at the space nearest the middle, keeping each line <= MAX_LINE if possible."""
    if len(text) <= MAX_LINE:
        return text
    spaces = [i for i, c in enumerate(text) if c == " "]
    best = min(spaces, key=lambda i: abs(i - len(text) / 2))
    return text[:best] + "\n" + text[best + 1:]


def stamp(t):
    ms = round(t * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


# 3. Write the SRT file, stretching very short subtitles to the minimum duration.
with open(OUT, "w", encoding="utf-8") as f:
    for n, cue in enumerate(cues, 1):
        start, end = cue[0].start, cue[-1].end
        end = max(end, start + MIN_DUR)
        if n < len(cues):
            end = min(end, cues[n][0].start - 0.083)  # keep a 2-frame gap
        text = "".join(w.word for w in cue).strip()
        f.write(f"{n}\n{stamp(start)} --> {stamp(end)}\n{two_lines(text)}\n\n")
print(f"Wrote {len(cues)} subtitles to {OUT}")
```

Run it with `python make_subs.py dialogue.wav film.fr.srt`. The first run downloads the model, so it takes longer. On a laptop processor, the small model usually transcribes a short film in a few minutes. Open the result in any text editor and you will see the SRT format:

```text
12
00:01:12,400 --> 00:01:15,000
Je suis revenue à Ouagadougou
pour retrouver mon frère.
```

Each subtitle is a number, a timing line with commas before the milliseconds, one or two lines of text, and a blank line. Keep the file in UTF-8 so accents like é and è survive.

**The one-command alternative.** If you installed openai-whisper instead (`pip install -U openai-whisper`, which needs ffmpeg on your system), this gives a similar result:

```bash
whisper dialogue.wav --model small --language fr --output_format srt \
  --word_timestamps True --max_line_width 42 --max_line_count 2 \
  --initial_prompt "Awa, Ouagadougou, FESPACO, Moussa, the Grand Marché."
```

The line-width and line-count options only work together with `--word_timestamps True`. This command has no voice activity detection; if it invents lines over silence, add `--hallucination_silence_threshold 2`, which skips long silences when a line looks invented.

### Step Four: Get the Names Right

The `initial_prompt` is text Whisper treats as if it had just been said before the film starts. A short glossary of names and unusual words nudges the spelling of those words. Keep it short and natural: a comma-separated list of names and places is enough.

Be careful with it. A glossary makes those words more likely, and the model may sometimes put a name where a different word was spoken, especially with the smaller models. Treat the glossary as a help, then search the draft for each name and check it by ear.

If the film is long and a word keeps going wrong later on, faster-whisper also has a `hotwords` option for words to favour, and openai-whisper has `--carry_initial_prompt True` to repeat the prompt for every window. Try one change at a time and compare the drafts.

### Step Five: Clean Up Line Length and Reading Speed

A subtitle is not a transcript. People must read it while watching the picture, so it has to be short, steady and well split. These are widely used professional rules, taken from Netflix's public timed-text guidelines:

| Rule | Common value |
|---|---|
| Characters per line | 42 at most |
| Lines per subtitle | 2 at most |
| Reading speed | up to 20 characters per second for adult programmes, 17 for children's |
| Minimum time on screen | five-sixths of a second (20 frames at 24 fps) |
| Gap between subtitles | at least 2 frames |

Festivals do not all publish their own rules, so a slower target like 17 characters per second is a safe choice for an audience reading in a second language.

Save this checker as `check_srt.py`. It flags every subtitle that breaks a rule, so you know exactly where to work:

```python
"""check_srt.py: flag subtitles that are too long, too fast or too short."""
import re
import sys

MAX_LINE, MAX_LINES, MAX_CPS, MIN_DUR = 42, 2, 17, 0.83


def secs(t):
    h, m, s = t.replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


text = open(sys.argv[1], encoding="utf-8-sig").read().strip()
problems = 0
for block in re.split(r"\n\s*\n", text):
    lines = block.splitlines()
    num, timing, body = lines[0], lines[1], lines[2:]
    start, end = (secs(x.strip()) for x in timing.split("-->"))
    dur = end - start
    chars = sum(len(line) for line in body)
    issues = []
    if len(body) > MAX_LINES:
        issues.append(f"{len(body)} lines")
    if any(len(line) > MAX_LINE for line in body):
        issues.append(f"line over {MAX_LINE} characters")
    if dur < MIN_DUR - 0.005:  # small margin for rounding
        issues.append(f"only {dur:.2f} s on screen")
    if dur > 0 and chars / dur > MAX_CPS:
        issues.append(f"{chars / dur:.0f} characters per second")
    if issues:
        problems += 1
        print(f"#{num} {timing}: " + "; ".join(issues))
print(f"{problems} subtitle(s) to fix")
```

Run it with `python check_srt.py film.fr.srt`. How to fix what it finds:

- **Too fast:** cut words, not meaning. "Well, you know, I think that maybe we should go" becomes "Maybe we should go." Or extend the subtitle into a pause if there is one.
- **Line too long:** rebreak the line after punctuation or before a conjunction such as "and" or "but".
- **Bad splits:** never separate a first name from a last name, an article from its noun, or a verb from its subject pronoun. Aim for a shorter top line and a longer bottom line.
- **Too short:** merge a one-word subtitle with its neighbour, or hold it a little longer.

### Step Six: Translate the Subtitles

You have two free routes, and each fits a different job.

**Route one: Whisper's translate task, into English only.** Whisper can listen to French audio and write English text directly. In the script, add `task="translate"` to the `transcribe()` call and use the medium or large model, since turbo does not translate. It is quick, but you cannot edit the source text first, so every transcription mistake goes straight into the translation.

**Route two: translate your cleaned SRT file with an AI chat assistant.** This works for any target language the assistant handles well, and it starts from the text you have already corrected. The danger is that the assistant rewrites numbers or timecodes, merges subtitles or "improves" your dialogue. Use a prompt that forbids all of that:

```text
You are a professional film subtitler. Translate the SRT subtitle file below from
French into English.

Rules:
- Keep every subtitle number and every timecode line exactly as it is.
- Keep the same number of subtitles, in the same order. Never merge or split them.
- At most 2 lines per subtitle and at most 42 characters per line.
- Keep it short enough to read: shorten wordy lines rather than adding words.
- Keep these names exactly as written: Awa, Moussa, Ouagadougou, Grand Marché.
- Keep the characters' tone: casual stays casual, formal stays formal.
- Return only the SRT text, with no comments before or after it.

[paste the SRT file here]
```

Paste long films in parts of about 100 subtitles. Then check the result in three ways: the last subtitle number matches the source, `check_srt.py` passes on the translated file, and a fluent speaker reads it against the picture. A translation can be grammatical and still wrong for the scene: a joke, a proverb or an insult often needs a cultural equivalent, not a literal one. That decision is yours as the filmmaker, not the model's.

For example, subtitle 12 from the French file becomes:

```text
12
00:01:12,400 --> 00:01:15,000
I came back to Ouagadougou
to find my brother.
```

Name the files by language so nobody mixes them up: `my_film.fr.srt` and `my_film.en.srt`.

## Reviewing in a Subtitle Editor

A script can count characters. Only you can see whether a subtitle sits right on the picture. Open the video and the SRT file together in a free editor:

- **Subtitle Edit** is free and open source. It shows the audio waveform, lets you drag subtitle edges, and has built-in error checks. Recent versions can even run Whisper inside the editor.
- **Aegisub** is free and open source, with a waveform view and precise frame-by-frame timing. It is popular for styled subtitles.

Do one full pass watching the film, then a second pass only for timing:

- A subtitle should appear on the first frame of speech, or as close to it as possible.
- It should stay up about half a second after the line ends, unless the next subtitle needs the space.
- When dialogue starts just after a cut, start the subtitle on the cut, not a few frames before it.
- Remove anything Whisper heard in the music, crowd noise or end credits.
- Check every number, date and name by ear.

## Burned-In or Sidecar Subtitles

There are two ways to deliver subtitles, and festivals often ask for both at different stages.

| | Burned-in (open) | Sidecar (closed) |
|---|---|---|
| What it is | Text drawn into the picture | A separate SRT file or a track in the video file |
| Can be turned off | No | Yes |
| Typical use | Online screeners, social media clips | Festival projection, distributors, streaming |
| Fixing a typo | Re-export the whole video | Edit one text file |

**Burn subtitles into a screener copy.** This re-encodes the video, so keep your master untouched:

```bash
ffmpeg -i my_film_locked.mov \
  -vf "subtitles=my_film.en.srt:force_style='FontName=Arial,FontSize=22,Outline=2,MarginV=40'" \
  -c:v libx264 -crf 18 -c:a aac -b:a 192k my_film_screener_EN.mp4
```

`force_style` sets the font, size, outline and distance from the bottom edge. The sound is converted to AAC, which every phone and browser plays. The subtitles filter needs an ffmpeg build with libass, which the usual packages include.

**Add a subtitle track you can switch on and off**, without re-encoding the picture:

```bash
# MP4: one English track
ffmpeg -i my_film.mp4 -i my_film.en.srt -c copy -c:s mov_text \
  -metadata:s:s:0 language=eng my_film_subtitled.mp4

# MKV: French and English tracks together
ffmpeg -i my_film.mp4 -i my_film.fr.srt -i my_film.en.srt -map 0 -map 1 -map 2 \
  -c copy -c:s srt -metadata:s:s:0 language=fre -metadata:s:s:1 language=eng my_film_subtitled.mkv
```

Need WebVTT for a website player instead? `ffmpeg -i my_film.en.srt my_film.en.vtt` converts it.

## Common Mistakes and How to Avoid Them

- **Transcribing the rough cut.** Subtitles drift as soon as the edit changes. Wait for picture lock.
- **Feeding Whisper the full mix.** Music and effects cause invented lines. Use the dialogue stem.
- **Skipping voice activity detection.** That is how you get "Thank you for watching" over the opening titles.
- **Trusting the names.** Search the draft for every character and place name.
- **Translating with turbo.** It silently returns the original language.
- **Letting a chat assistant reformat the file.** Count the subtitles before and after translation.
- **Subtitling every "um" and false start.** Subtitles carry meaning, not every sound.
- **Forgetting the frame rate.** The scripts use 24 fps numbers: a 2-frame gap of 0.083 seconds. At 25 fps two frames are 0.08 seconds. Set the subtitle editor to the film's real frame rate so every subtitle snaps to a frame.
- **Saving in the wrong encoding.** Save as UTF-8, or accents turn into strange symbols on the festival's player.

## Festival Delivery Checklist

Every festival has its own technical requirements, so read their submission page first. Then run through this list before you upload:

- [ ] Subtitles made from the final locked cut, and checked from the first frame to the last.
- [ ] Language of each file set by hand, not by automatic detection.
- [ ] Every name, place, number and date checked by ear.
- [ ] `check_srt.py` passes: 42 characters per line, two lines, a reading speed your audience can follow.
- [ ] No subtitles over music, songs you have not chosen to subtitle, or end credits.
- [ ] Translation read by a fluent speaker against the picture.
- [ ] Subtitle numbers and count identical in every language version.
- [ ] Files saved as UTF-8 and named by language, for example `my_film.en.srt`.
- [ ] Burned-in screener played through once on a phone and once on a large screen.
- [ ] Sidecar SRT opened in a media player with the final video to confirm sync.
- [ ] Format, frame rate and burned-in or sidecar choice matching the festival's specifications.

## Key Takeaways

- **Whisper** gives you a free, private first draft of your subtitles on your own computer.
- Start from the locked cut and the dialogue stem for the cleanest results.
- Word timestamps let you rebuild the text into proper subtitles: 42 characters per line, two lines, readable speed.
- Voice activity detection keeps invented lines out of silence and music.
- A short glossary helps with names, but every name still needs checking by ear.
- Translate with Whisper's translate task into English, or with a strict prompt that leaves numbers and timecodes untouched.
- Burned-in subtitles suit screeners; sidecar files suit projection and distribution.

## Next Steps and Your Challenge

Your challenge: take a two-minute scene from your own film, run it through this workflow from extraction to SRT, and count how many subtitles you had to correct. Then watch the scene with the subtitles on and the sound off. If you can follow the story without hearing a word, your subtitles work. If you cannot, the problem is usually a line that is too long or too fast, so go back to `check_srt.py` and cut words until the picture can breathe again.

When that scene works, do the whole film, translate it, and ask a friend who speaks the target language to watch it with you. Their face during the jokes will tell you more than any checker. The AI wrote the draft; the voice on screen is still yours.
