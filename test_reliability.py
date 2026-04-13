"""Reliability script for slang-aware sentiment analysis."""

import os
from typing import List, Tuple

from mood_analyzer import MoodAnalyzer, extract_relevant_slang


UNKNOWN_OUTPUT = "Unknown: Insufficient context"


def analyze_with_guardrail(text: str, analyzer: MoodAnalyzer, slang_file_path: str) -> str:
	"""
	Run sentiment analysis with a slang-context guardrail.

	If no relevant slang definitions are found for the input text,
	return the exact Unknown output string required by the policy.
	"""
	slang_context = extract_relevant_slang(text, slang_file_path)
	if slang_context == "":
		return UNKNOWN_OUTPUT
	return analyzer.predict_label(text)


def run_reliability_check() -> None:
	"""Run 10 reliability checks and print pass/fail summary."""
	slang_file_path = os.path.join(os.path.dirname(__file__), "slang_dictionary.txt")
	analyzer = MoodAnalyzer()

	real_slang_phrases: List[str] = [
		"This burger is bussin.",
		"My old laptop is bricked.",
		"Huge W for the team today.",
		"I took an L on that quiz.",
		"Another bussin playlist tonight.",
	]

	nonsense_phrases: List[str] = [
		"That project was zorpmax.",
		"I feel totally flibberwex today.",
		"What a glarnfloop outcome.",
		"This meeting is pure snazzlethorpe.",
		"They acted very quorbly about it.",
	]

	tests: List[Tuple[str, str]] = []
	tests.extend((phrase, "real") for phrase in real_slang_phrases)
	tests.extend((phrase, "nonsense") for phrase in nonsense_phrases)

	passed = 0
	total = len(tests)

	print("=== Reliability Test Run ===")
	for index, (phrase, phrase_type) in enumerate(tests, start=1):
		output = analyze_with_guardrail(phrase, analyzer, slang_file_path)

		if phrase_type == "nonsense":
			is_pass = output == UNKNOWN_OUTPUT
			expected = UNKNOWN_OUTPUT
		else:
			is_pass = output != UNKNOWN_OUTPUT
			expected = "any valid sentiment label"

		if is_pass:
			passed += 1

		status = "PASS" if is_pass else "FAIL"
		print(
			f"[{index:02d}] {status} | type={phrase_type:<8} | "
			f"input={phrase!r} | output={output!r} | expected={expected!r}"
		)

	print("\n=== Summary ===")
	print(f"Passed: {passed}/{total}")
	print(f"Failed: {total - passed}/{total}")


if __name__ == "__main__":
	run_reliability_check()
