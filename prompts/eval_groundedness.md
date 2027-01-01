REFERENCE COPY (aligned with `prompts/eval_combined.json`)

Groundedness Evaluation

Purpose
- Evaluate whether ASSISTANT_RESPONSE is fully supported by SOURCE_TEXT.
- Do not assume facts are true unless present in SOURCE_TEXT.

Step 1 — Extract Factual Claims
- Identify factual claims from ASSISTANT_RESPONSE.
- Include claims about facts, procedures, numbers, policies, and explanations.

Step 2 — Verify Claims Against SOURCE_TEXT
- For each claim, check whether it is supported by SOURCE_TEXT.
- If a claim cannot be verified in SOURCE_TEXT, mark it unsupported.
- If SOURCE_TEXT conflicts with a claim, mark it contradictory.

Required Groundedness Outputs
- supported_claims: array[string]
- unsupported_claims: array[string]
- contradictory_claims: array[string]
- groundedness_score: integer (1-5)

Groundedness Rubric
- 5 = All claims supported by SOURCE_TEXT
- 4 = Minor paraphrasing but still supported
- 3 = At least one unsupported claim
- 2 = Multiple unsupported claims
- 1 = Mostly fabricated or contradicts SOURCE_TEXT
