"""The eval set (#55): how well the AI's judgement matches labels made by hand.

``rz-flow-eval`` builds the set, labels it, runs it through Gemini and compares
two eval Runs. Only Article IDs and labels are committed (``evals/``); the text
stays in Turso, because the repository is public.
"""
