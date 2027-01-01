# Spec: LoRA guidance (from intent.md 2027-01-01)
Status: accepted

## Source intent
[Show trigger words, sample prompts and stacking guidance](intent.md).

## Requirements
1. Show trigger phrases, sources and sample prompts in the picker and active stack. Distinguish required, suggested, explicitly unnecessary and unknown triggers.
2. Let users choose phrases, fill template slots and copy examples. Preview the exact prompt for each stage before applying changes. Preserve existing text and warn about duplicate phrases.
3. Show stack order, strengths and checkpoint. Label a combination tested only when a successful run matches those settings and adapter versions. Label experiments separately.
4. Explain compatibility conflicts and withhold pairing suggestions until resolved.

## Non-goals
No automatic prompt edits, downloads, private prompt sharing or changes to inference scheduling.

## Design
Match local evidence by SHA-256. Keep user overrides separate and give them precedence. Update the preview as layers move, change strength or switch off. Applying guidance never starts generation.

## Data and interfaces
Add optional guidance to existing catalog responses. Preserve legacy trigger fields, recipes and Python and Swift clients. Follow AGENTS.md, CLAUDE.md, REVIEW.md and the Swift branding guide. Treat imported text as untrusted.

## Flagged concerns
- 58 adapters lack confirmed wording. Show Unknown and allow manual entry. Non-blocking.
- 12 adapters have conflicting 4B and 4B-base labels. Flag them without rewriting the catalog. Non-blocking.
- A successful run confirms execution only. Label sample prompts independently from tested combinations. Non-blocking.

## Verification strategy
Use offline fixtures for missing or conflicting metadata, templates, overrides, disabled layers and older recipes. Compare previews with the service prompt. Check both editor views, run Python tests and build Swift in release mode.
