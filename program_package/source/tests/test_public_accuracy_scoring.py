from scripts.run_public_longbench import (
    extract_gsm8k_answer,
    extract_mmlu_choice,
    gsm8k_pass_at_1_score,
    longbench_score,
    mmlu_accuracy_score,
)


def test_extract_mmlu_choice_prefers_explicit_final_answer():
    assert extract_mmlu_choice("A seems plausible, but the final answer is C.") == "C"
    assert extract_mmlu_choice("(B)") == "B"
    assert extract_mmlu_choice("There is no selected option") is None


def test_mmlu_accuracy_score():
    assert mmlu_accuracy_score("Answer: D", "D") == 1.0
    assert mmlu_accuracy_score("Answer: A", "D") == 0.0
    score = longbench_score("The answer is B.", {"answers": ["B"]}, "mmlu")
    assert score == {"longbench_metric": "mmlu_accuracy", "longbench_score": 1.0}


def test_extract_gsm8k_answer_uses_final_number():
    assert extract_gsm8k_answer("12 + 8 = 20. Final answer: 20") == "20"
    assert extract_gsm8k_answer("Work... #### 1,024") == "1024"
    assert extract_gsm8k_answer("The result is 3.500") == "3.5"


def test_gsm8k_pass_at_1_score():
    assert gsm8k_pass_at_1_score("Final answer: $1,200", "1200") == 1.0
    assert gsm8k_pass_at_1_score("Final answer: 1199", "1200") == 0.0
    score = longbench_score("#### 42", {"answers": ["42"]}, "gsm8k")
    assert score == {"longbench_metric": "gsm8k_pass_at_1", "longbench_score": 1.0}
