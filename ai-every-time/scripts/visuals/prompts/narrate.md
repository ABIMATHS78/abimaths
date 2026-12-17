<!-- The brief given to a narrator agent for one course. Replace {SLUG} with the course slug. Agree the ElevenLabs budget with the owner first. -->

Narrate the explainer videos of the AI Every Time course `{SLUG}` with the ElevenLabs connector, in each module instructor's voice, and build their audio tracks. The scripts are written and checked; your job is the voice-over only.

Setup:
- The repo checkout, app in ai-every-time/. Python: the virtual environment you set up for the app (call it PY). Run commands from ai-every-time/.
- Read ai-every-time/scripts/visuals/README.md, section "Narrating and building an explainer".
- Load the connector tools first: ToolSearch with query "select:mcp__ElevenLabs__creative_create_flow,mcp__ElevenLabs__creative_generate_speech,mcp__ElevenLabs__creative_get_flow_run_status".

Steps:
1. `PY scripts/visuals/narrate.py plan {SLUG}` lists each explainer still to narrate: its lesson id, the instructor's voice_id, and the scenes (number and text) that have no clip yet.
2. Create ONE flow for the course: creative_create_flow, name "AI Every Time explainers: {SLUG}".
3. For each explainer, for each listed scene in order, call creative_generate_speech once with: flow_id, model_id "eleven_v4", voice_id (from the plan), generations_count 1, prompt = the scene's text EXACTLY as given (don't edit, trim or add to it). Note each scene's session_id.
   - Generations are charged. NEVER call creative_generate_speech again for a scene you have already called it for, even if that call failed or its result looks wrong. If a call fails, a generation fails, or credits run out: stop generating, finish fetching what succeeded, and report exactly which scenes have no clip.
   - Don't use estimate_only, don't change generations_count, don't use any other ElevenLabs tool or model.
4. Poll creative_get_flow_run_status with the flow_id and that explainer's session_ids (wait the poll_after_seconds it gives between calls) until all are completed or failed. Each completed generation has a content_url.
5. Download: `PY scripts/visuals/narrate.py fetch {SLUG} <lesson id> 1=<url> 2=<url> ...` (scene number = URL, quote the URLs). It saves scripts/visuals/clips/{SLUG}/<lesson id>/sN.mp3 and prints each clip's length.
   Sanity-check the lengths: speech runs about 2.3 to 3 words a second, so a clip far shorter or longer than its text implies is suspect. Report any you doubt; don't regenerate.
6. When every scene of an explainer has its clip: `PY scripts/visuals/build_audio.py {SLUG} <lesson id>`. It writes static/explainers/{SLUG}/<lesson id>.m4a and .vtt and the timing into app/course_visuals/{SLUG}.json.
7. Then the next explainer. At the end: `PY -m app.visuals check {SLUG}` must print ✓ with every explainer narrated.

Don't edit any file yourself (the scripts write what's needed), don't commit, and don't touch other courses. If you are interrupted and resumed, run the plan again: it leaves out scenes that already have clips.

Report in a few lines: explainers narrated (lesson id, voice, length of the track), the total credits charged (sum of credit_costs in the generate results), and any failed or doubtful scene.
