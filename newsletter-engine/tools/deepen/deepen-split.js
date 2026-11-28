export const meta = {
  name: 'deepen-learn-resource',
  description: 'Make one /learn page far more detailed, with many more original explanatory graphics and prompts, then verify it',
  phases: [
    { title: 'Expand', detail: 'rewrite the piece deeper with 12-16 original graphics and many prompt samples' },
    { title: 'Verify', detail: 'facts, originality, graphics, links and engine checks; fix in place' },
  ],
}
const R = '/home/user/abimaths'
const NE = R + '/newsletter-engine'
const S = R + '/newsletter-engine/tools/deepen'   // kit, fact bases, overlap check; src-topics/, plans/ and render/ stay local
const P = args
const FILE = `${NE}/content/${P.kind}s/${P.slug}.md`

const EXPAND = `You are improving one published page of Mojeed Abisiga's publication mojeedabisiga.com/learn/: ${FILE} (brief ${NE}/briefs/${P.slug}.json; existing graphics ${NE}/graphics/${P.slug}-*.json and ${NE}/content/media/${P.slug}/).

THE PROBLEM: the owner compared it with the best-known post on the same topic and found ours much less detailed, with far fewer explanatory graphics. The benchmark post has about ${P.orig_words} words, ${P.orig_imgs} images and ${P.orig_prompts} copyable prompt/code boxes. Ours has ${P.our_words} words, ${P.our_imgs} images and ${P.our_prompts} prompt boxes. The benchmark's images are: ${P.orig_kinds}.

YOUR JOB: rewrite and expand the page so it is clearly MORE useful and MORE visual than the benchmark, while staying 100% original:
- Length: about ${P.target_words} words of real substance (exact steps, menu paths, what you will see, examples of good output, mistakes and fixes, when to use what). No padding.
- Graphics: ${P.target_imgs} original, detailed, explanatory graphics in total (keep the good existing ones, improve weak ones). They must be dense with information, like a teacher's handouts: cheat sheets with many panels, step-by-step cards, comparisons, decision guides, tables, roadmaps, glossaries, prompt anatomies/ladders, and labelled app illustrations (template app_illustration, always stamped "Illustration, not a screenshot") for every place the reader has to find something on screen. Give each step of any multi-step process its own graphic where that helps, as the benchmark does. Every graphic needs alt text and a caption that teaches something.
- Prompts: at least ${P.target_prompts} copyable prompt boxes, each genuinely useful and specific, with a line saying when to use it, and where helpful a short example of the kind of answer to expect.
- Plan: ${P.plan}

SOURCES AND RULES:
- Read the compact kit ${S}/writer-kit.md (style guide, front matter, finished example, every graphic template's fields with example specs). Do not read the long manuals.
- Facts (features, menu paths, plans, prices, limits, model names, dates, benchmark numbers) only from the fact bases ${S}/research/*.json (filter them with a script; never print a whole file) and the brief; you may fetch official vendor pages (anthropic.com, claude.com, support.claude.com, docs/platform.claude.com) for a missing detail and add it to the brief with its URL. Never invent facts, numbers, stories, quotes, screenshots or test results. 'I' only for: Mojeed is a data and AI leader and educator who teaches people to use AI at work; Founder and CEO of AI Every Time is NOT to be mentioned on /learn (never mention AI Every Time or aieverytime.org); he co-founded DataGlobal Hub; he is a Forbes Technology Council member.
- ORIGINALITY: never look at, fetch or search for the benchmark creator's posts and never mention the creator or their sites. Own words, own titles, own headings, own graphics. Keep the house style: very short paragraphs, 'you', no em dashes, no banned words, title ending with a full stop.
- Graphics workflow: specs in ${NE}/graphics/${P.slug}-<name>.json with "theme": "learn"; render: cd ${R}/linkedin-engine && python3 -m lpe render <spec> --format png --out ${S}/render/${P.slug}-<name> --brief ${NE}/briefs/${P.slug}.json ; fix every renderer error/warning; check each render through a 540-px-wide Pillow preview (Read the preview, not the full PNG); fix crowded or clipped text; at most three renders per graphic. Convert with Pillow to ${NE}/content/media/${P.slug}/<name>.webp and <name>.jpg (quality 85). Templates that default to mp4/gif must be rendered with --format png.
- Keep status = "published", update the date to 2026-11-28 (issues: date; guides: updated), keep fact_checks current, run "cd ${NE} && python3 -m nle check ${FILE}" until it has no [error]. Do NOT run git, do NOT edit other pieces or shared files.
Return the schema fields.`

const VERIFY = `You are a strict reviewer of one rewritten page of mojeedabisiga.com/learn/: ${FILE} (brief ${NE}/briefs/${P.slug}.json, graphics ${NE}/graphics/${P.slug}-*.json, media ${NE}/content/media/${P.slug}/). FIX problems in place and report.
1. FACTS: every claim (features, menu paths, plans, prices, limits, model names, dates, numbers) must be supported by the brief or ${S}/research/*.json (filter with scripts). Re-fetch the 6 riskiest from their official source URLs. Fix or remove anything unsupported, including inside graphics (read the specs; view graphics through 540-px Pillow previews). Every app_illustration label must be a documented name and the image must show the 'Illustration, not a screenshot' stamp.
2. ORIGINALITY: run "python3 -I ${S}/overlap.py ${S}/src-topics/${P.orig}.json ${FILE}". Rewrite any shared run of 8+ words and any title/subtitle/heading flagged as too close. No mention of the benchmark creator or their sites; no mention of AI Every Time.
3. QUALITY: count graphics and prompt boxes; the page must have at least ${P.target_imgs} graphics and ${P.target_prompts} prompt boxes, each graphic readable (no clipped/overlapping text) and genuinely explanatory, each prompt useful. Fix weak ones.
4. LINKS: external links load (curl -sIL -o /dev/null -w '%{http_code}'); internal guide:/issue: links exist.
5. Run "cd ${NE} && python3 -m nle check ${FILE}" and make it error-free. Do not run git; do not edit other pieces.
Save effort: previews not full images, filtered facts, limited re-fetches.`

const W = { type: 'object', properties: { words: { type: 'integer' }, graphics: { type: 'integer' }, prompts: { type: 'integer' }, graphic_list: { type: 'array', items: { type: 'string' } }, notes: { type: 'string' }, check_tail: { type: 'string' } }, required: ['words', 'graphics', 'prompts', 'graphic_list', 'check_tail'] }
const V = { type: 'object', properties: { fixes: { type: 'array', items: { type: 'string' } }, longest_overlap: { type: 'integer' }, graphics: { type: 'integer' }, prompts: { type: 'integer' }, remaining_problems: { type: 'array', items: { type: 'string' } }, check_tail: { type: 'string' } }, required: ['fixes', 'longest_overlap', 'graphics', 'prompts', 'remaining_problems', 'check_tail'] }

phase('Expand')
const PLANF = `${S}/plans/${P.slug}-graphics.md`
let w
if (P.split) {
  const part1 = EXPAND + `

SPLIT WORK (this page needs many graphics, so two agents share it): you are PART 1. (a) Rewrite the full text now, to the final length and with every prompt box. (b) Plan ALL ${P.target_imgs} graphics and write the plan to ${PLANF}: one entry per graphic with its file name, template, the section it goes in, its alt text and caption, and the exact facts/content it must show (from the brief). (c) Put every image line in the markdown already (![alt](${P.slug}/<name>.webp "caption")) at the right place. (d) Make and convert the FIRST HALF of the planned graphics (in the order of the plan) and mark them done in the plan file. Leave the rest for part 2. nle check will report missing images for the second half; that is expected.`
  const w1 = await agent(part1, { label: 'expand 1/2: ' + P.slug, phase: 'Expand', schema: W, agentType: 'general-purpose' })
  const part2 = `You are PART 2 of an upgrade of ${FILE}. Part 1 rewrote the text and made the first half of the graphics. Read the plan ${PLANF} and make every graphic not yet marked done, exactly as planned (adjust only to fit the template), then make sure every image line in the markdown points to an existing file in ${NE}/content/media/${P.slug}/. Mark them done in the plan.
Rules: read ${S}/writer-kit.md for template fields; facts only from the brief ${NE}/briefs/${P.slug}.json and ${S}/research/*.json; theme "learn"; render with: cd ${R}/linkedin-engine && python3 -m lpe render <spec> --format png --out ${S}/render/${P.slug}-<name> --brief ${NE}/briefs/${P.slug}.json ; fix renderer errors; check each through a 540-px-wide Pillow preview; at most three renders per graphic; convert to .webp and .jpg (quality 85). app_illustration labels must be documented names (it always carries the Illustration stamp). Never mention AI Every Time or the benchmark creator. Then run "cd ${NE} && python3 -m nle check ${FILE}" until it has no [error]. Do not run git; do not edit other pieces. Report counts.`
  const w2 = await agent(part2, { label: 'expand 2/2: ' + P.slug, phase: 'Expand', schema: W, agentType: 'general-purpose' })
  w = { part1: w1, part2: w2 }
} else {
  w = await agent(EXPAND, { label: 'expand: ' + P.slug, phase: 'Expand', schema: W, agentType: 'general-purpose' })
}
phase('Verify')
const v = await agent(VERIFY, { label: 'verify: ' + P.slug, phase: 'Verify', schema: V, agentType: 'general-purpose', model: 'sonnet', effort: 'medium' })
return { w, v }