# Home page test: moving AI learning companions (hidden preview)

Open `/static/preview/home/index.html`. It redirects to `live/index.html`.

- **What it is:** the owner's test of a new, interactive home page. Amahle Ndlovu, Arjun Sharma and Hiroshi Yamada
  appear as moving 3D people, built only from the owner's own full-body pictures:
  - a photo head (face, hair and neck from the picture);
  - the picture projected onto a Microsoft Rocketbox body;
  - motion capture as in the GDAI City metaverse: idle, cursor-following, the `{m,f}_wave_01` wave, thumbs-up,
    cheer, talking hands and moving fingers;
  - a face that talks, smiles and blinks.
- **Status (23 Dec 2026): work in progress.** It is not the real home page. Still to do:
  - the neck/collar join (small white notches beside the neck, a break at bigger head turns);
  - round shoulders and elbows on raised arms;
  - a smaller web build (about 76 MB now, loading every companion);
  - the picker for all 100 companions.
- **Do not edit these files.** They are a built copy: `live/` is the page, and `body/` is the 3D runtime and data.
  The source, the photo pipelines and the build tools live in the companion work folder. The teammate handoff
  (`HANDOFF-companions.md`) explains how to get and continue it. Replace the whole folder with a new build.
- **Licence:** Rocketbox avatars and animations are MIT (`body/rb/LICENSE-Rocketbox.md`). Companions are AI
  personas, not real people.
