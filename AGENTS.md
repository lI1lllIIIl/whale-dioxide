## Avoid unwanted actions
- Do not guess or speculate my requirements without checking with me first.
- Do not implement anything I didn't ask for without checking with me first.
- Always try to reuse existing code. Do not repeatedly implement something that is already implemented.

## Avoid speculative defenses
- Do not add sanitization, redaction, validation, or fallback logic for hypothetical problems. State the concrete failure it fixes.
- When extending an existing command, preserve its output behavior. Do not introduce a new sanitization policy for names, paths, or status messages.
- Keep existing protections for credential access, storage, and configuration, unsafe paths, and scan integrity. Do not extend them to unrelated values without a demonstrated need.
- Do not invent a restriction and then add tests whose only purpose is to enforce that restriction.

## Rollout concurrency
- Use at most 4 concurrent rollout worlds per GPU on both the AMD server and NVIDIA L4.
