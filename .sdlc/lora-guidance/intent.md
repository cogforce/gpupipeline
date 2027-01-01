# Intent: Show LoRA trigger words, sample prompts and stacking guidance
Author: allengeer. Status: accepted.

## Problem
The local catalog exposes only one saved trigger across 223 adapters. Creators cannot easily tell which words to use, whether multiple phrases are alternatives or which layers have been tried together.

## Proposed outcome
Show version-specific trigger words and sources, sample prompts and co-stacking guidance in the picker and active stack. Let users choose phrases, fill template slots, copy examples and preview the combined prompt before applying it. Label required, suggested, explicitly unnecessary and unknown triggers separately. Show tested combinations with order, strengths and checkpoint. Distinguish experimental suggestions from successful local runs. Flag conflicts including 4B versus 4B-base before proposing pairings.

## Affected users and systems
GPU Pipeline Image Editor users and connected Python and Swift clients using the local LoRA catalog.

## Constraints
Match exact adapter versions by content digest. Preserve user overrides and existing recipes. No automatic prompt changes, weight downloads, new inference path or exposure of private prompts. Keep older clients compatible. Missing metadata does not prove a trigger is unnecessary.

## Open questions
Both the picker and active stack offer explicit copy and apply controls.
