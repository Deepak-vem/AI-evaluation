REFERENCE COPY (aligned with `prompts/eval_combined.json`)

Relevance Evaluation

Purpose
- Determine whether ASSISTANT_RESPONSE answers USER_QUESTION directly and completely.

Evaluation Instructions
- Identify the core user intent in USER_QUESTION.
- Check if ASSISTANT_RESPONSE addresses that intent.
- Penalize answers that are only loosely related, incomplete, or mostly explanatory without answering.

Required Output
- relevance_score: integer (1-5)

Relevance Rubric
- 5 = Direct and complete answer
- 4 = Mostly answers the question
- 3 = Related but incomplete
- 2 = Weak connection to the question
- 1 = Does not answer the question
