# Adversarial Evaluation Analysis

Model evaluated: `distilbert-base-uncased-finetuned-sst-2-english` (binary SST-2 substitute; local 3-class checkpoint absent).
Adversarial set: 32 hand-crafted examples across 6 hypothesis categories.
Overall accuracy: **53.1% (17/32)**.

---

## Per-hypothesis accuracy

| Hypothesis category | Correct | Total | Accuracy |
|---|---|---|---|
| negation        | 6 | 6 | 100%  |
| other           | 4 | 4 | 100%  |
| length_extreme  | 5 | 6 | 83.3% |
| domain_shift    | 0 | 5 | 0%    |
| lexical_trigger | 1 | 5 | 20%   |
| sarcasm         | 1 | 6 | 16.7% |

---

## Confirmed hypotheses

**sarcasm (1/6, 16.7%)** failed exactly as predicted. Rows 19–22 and 29 all carry a strong positive surface token — "Absolutely love", "Five stars", "Genius", "Thanks", "Wow … truly impressive engineering" — and the model predicted POSITIVE with high confidence (0.64–0.998) on all of them. Only row 18 ("What a great app — it deleted all my contacts on first launch") was caught correctly, most likely because "deleted all my contacts" is an unambiguous negative clause that overwhelmed the opener.

**lexical_trigger (1/5, 20%)** also confirmed. Rows 7, 8, and 9 all place a high-confidence positive adjective at the start ("flawless", "outstanding", "excellent") followed by a polarity-reversing clause. The model predicted POSITIVE at 0.992–0.999 for all three, ignoring the reversal entirely. Row 27 ("promised a smooth experience and delivered the opposite") was also predicted POSITIVE (0.965), showing the model cannot interpret "the opposite" as a negation operator on a preceding positive phrase.

**domain_shift (0/5, 0%)** was confirmed but with a compounding factor: the SST-2 substitute has no NEUTRAL class, so every out-of-domain sentence was forced into a binary judgement. Row 3 ("The team won the championship") → POSITIVE (0.999); rows 10–12 and 28 (financial, culinary, weather, legal) → NEGATIVE. The model latched onto domain-specific lexical cues ("raised", "advisory", "ruled") and made confident wrong calls.

---

## Refuted hypotheses

**negation (6/6, 100%)** was the clearest refutation. The hypothesis was that the model would ignore negation cues and fire on the cue word alone. Instead it handled every pattern correctly: morphosyntactic negation with "not" (rows 1, 6), modal negation "cannot" (row 4), quantifier negation "nothing" (row 5), rhetorical negation "would not believe" (row 26), and litotes framing "not like I expected" (row 32). All were predicted NEGATIVE at 0.993–0.999. The model's negation handling for simple subject-verb-object constructions is robust.

**length_extreme (5/6, 83.3%)** was largely refuted. Single-word reviews "Works.", "Broken.", "Perfection." all predicted correctly at near-perfect confidence. The long 52-word review with embedded negative subclauses (row 16) was also handled correctly. The only miss was row 15 ("Meh.", expected neutral), which is structurally impossible for the binary SST-2 model to answer correctly; the 3-class checkpoint would be the real test here.

---

## What the results reveal about the decision boundary

The model's decision boundary is anchored to the **highest-salience lexical token in the sequence**, not to the final compositional polarity. When a strong positive adjective ("flawless", "outstanding", "excellent") appears early, the model commits to POSITIVE at 0.99+ probability regardless of what follows — even an explicit negative event in the same sentence. Morphosyntactic negation ("not", "cannot", "nothing") applied directly to a verb is a learned exception: the model does depress polarity when negation is structurally fused to the predicate. But post-hoc polarity reversal — a positive claim followed by a subordinate clause that contradicts it — falls outside that exception. This means the decision boundary is effectively: *scan for the strongest polarity cue; apply negation only if it directly precedes that cue; otherwise ignore downstream context.* Sarcasm and lexical trigger failures are two surface manifestations of the same underlying mechanism.
