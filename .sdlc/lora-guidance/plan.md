# Plan: LoRA guidance (from spec.md 2027-01-01)
Status: accepted

## Files that change
- gpu_pipeline/guidance.py (new), gpu_pipeline/loras.py, gpu_pipeline/image_jobs.py
- SwiftClient/Sources/GPUPipelineClient/InferenceClient.swift
- SwiftClient/Sources/GPUPipelineMonitor/ImageEditor.swift
- tests/test_guidance.py (new), tests/test_chains.py, tests/InferenceControlTests.swift
- docs/app-adoption.md

## Order of work
1. Import bounded local metadata and reviewed evidence offline with python -m gpu_pipeline.guidance. Match full SHA-256, preserve source and wording, classify required, suggested, unnecessary or unknown, and label original sample prompts. Keep the private index separate from manual overrides, which take priority. Import the audited records locally without bundling the library.
2. Add optional guidance to catalog cards for Python and Swift. Suppress recommendations for missing, stale or conflicting family evidence, including 4B-base versus 4B and Illustrious or Pony versus generic SDXL. Filter compatible_models in the service. Use that list for Swift aliases, Add and preset controls, falling back to family only for legacy responses without the field. Warn on conflicting saved layers. Keep existing runtime guards. Record successful validated stacks locally by checkpoint digest, ordered adapter digests and strengths only. Label other compatible suggestions experimental.
3. Share controls in the picker and active stack. Show conflicts, sources, checkpoint, order and strengths. Let users select phrases, fill slots, copy examples and preview before explicitly applying. Retain existing text, warn on duplicates and never auto-submit. Recompute each stage’s prompt and tested status on edits, respecting enabled layers, zero strengths and legacy trigger flags.
4. Document the import, compatibility fields and examples for consuming apps. Verify both editor views.

## Risks
Limit and validate untrusted metadata. Keep prompts and images out of run evidence. Preserve existing requests, overrides and recipes without migration. Older clients ignore new advice. Revert the change and remove only the new private index and run records to roll back.

## Proof
Use offline fixtures to test all trigger states, malformed and mismatched sources, overrides, stale files, 4B and SDXL lineage conflicts and withheld pairings. Assert service and Swift compatibility lists agree and both views hide conflicting suggestions. Check the displayed checkpoint changes and the tested label clears on switching. Check failed runs and changes to checkpoint, order, strength or adapter invalidate tested status. Compare preview and captured service prompts across stages, including duplicates, templates, disabled layers and old recipes. Check copy and apply in both views without submitting. Run Python discovery with the Swift harness, client regressions and Swift release build. Compare local import coverage with the audit.
