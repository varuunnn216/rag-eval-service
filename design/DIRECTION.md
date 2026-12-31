# Design direction

The product does three things: it **finds** passages, **cites** them sentence by sentence, and **refuses** when the passages are too weak. Each direction was built around that job, not around a generic AI look. All three mockups use real passages from the sample library and real rerank scores from an offline run (the refund question keeps Refund Policy at 0.98 and drops Staff Roles at 0.04; the Wi-Fi question's best passage is 0.11). The answers are labelled "Sample".

Source HTML: `design/directions/*.html`. Screenshots: `design/directions/<direction>-<home|ask>-<1440|390>.jpg`.

## A. Margin (chosen)
A reading page. The answer is set in a serif at a comfortable measure, and the passages sit in a margin beside it the way footnotes sit beside a text. Citation markers are small solid ink tabs. Pressing one highlights the exact sentence in its passage with a highlighter stroke. A refusal is a dashed, hatched empty box that says "Your documents don't say" and shows the best score against the floor.
Type: Newsreader (answers, passages, headings), Public Sans (interface), JetBrains Mono (IDs and scores). Colour: cool paper, ink, one highlighter yellow.

## B. Exhibit
A case file. Passages are tagged exhibits in a tray, passages that missed the cut are greyed out as "Not admitted", and a refusal is a rubber stamp reading "Insufficient evidence". Type: IBM Plex Serif, Sans and Mono. Colour: steel grey, navy, cobalt.

## C. Threshold
An instrument panel. Every passage is a bar on a 0–1 rerank scale with a dashed abstain floor drawn across all of them, and only bars past the line can be cited. Type: Space Grotesk and JetBrains Mono. Colour: blue slate on a grid, teal for passages that pass and amber for the floor.

## Why A
- **It puts the evidence next to the claim.** The brief's main interaction, "clicking a citation highlights its source passage", is the whole idea of A, not something added on top. The highlighter stroke is the one memorable thing, and everything around it stays quiet.
- **It reads well.** Answers and passages are prose. A serif at about 60 characters a line is easier to check sentence by sentence than UI-sans text on a dark panel. B and C both put the evidence inside small UI widgets.
- **It shows refusal on purpose without dramatising it.** B's stamp is memorable but jokey, and it turns a correct outcome into a "failure". A treats a refusal as a designed empty state with a reason, and takes C's best idea: a small meter showing the best score against the floor. So C's threshold lives on inside A's refusal and passage cards.
- **It avoids the usual AI looks.** No dark canvas with a neon accent (C sits closest to that), no glass, no gradients, no identical card grids (B's exhibit tray comes close). The palette is cool paper (`#F6F7F5`), not the warm cream that serif pages usually default to, and the only accent is a highlighter yellow with a meaning: "this is the evidence".
- **It's the fastest.** A flat palette, no canvas or WebGL, and three small self-hosted fonts.

Risk: hairline rules and a serif can drift into a broadsheet pastiche. The guardrails are no newspaper columns, no all-caps labels, real radii on interactive controls, and rules used only where they separate the answer from its sources.

## Fonts and licences
All fonts are self-hosted from the Fontsource npm packages and released under the SIL Open Font License 1.1. The licence texts are in `app/static/fonts/`.
- Newsreader, by Production Type: OFL-1.1
- Public Sans, by USWDS: OFL-1.1
- JetBrains Mono, by JetBrains: OFL-1.1 (already in the repo)
- Space Grotesk and Space Mono are removed. `tests/test_visitor_sandbox.py` checked for the Space Grotesk file by name, so it now checks the new font files. The test still checks what it was written for: fonts are self-hosted and nothing loads from Google Fonts.
