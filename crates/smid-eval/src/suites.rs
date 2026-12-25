//! Standard evaluation suites.
//!
//! Phase 1: MMLU with built-in questions and scoring.
//! HellaSwag and GSM8K are stubs pending Phase 2.

use anyhow::Result;
use serde::{Deserialize, Serialize};

/// A single MMLU multiple-choice question.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MmluQuestion {
    /// Subject area (e.g. "abstract_algebra", "world_history").
    pub subject: String,
    /// The question text.
    pub question: String,
    /// Answer choices A–D.
    pub choices: [String; 4],
    /// The correct answer: 0=A, 1=B, 2=C, 3=D.
    pub answer: u8,
}

/// A scored MMLU result for a single question.
#[derive(Debug, Clone)]
pub struct MmluResult {
    /// Subject area for the evaluated question.
    pub subject: String,
    /// Whether the extracted answer matched the reference.
    pub correct: bool,
    /// Raw model response.
    pub predicted: String,
    /// Expected answer letter.
    pub expected: char,
}

/// Format an MMLU question as a prompt.
///
/// Uses the standard format with an explicit "letter only" hint:
/// ```text
/// The following is a multiple-choice question about {subject}.
/// {question}
/// A. {choice_a}
/// B. {choice_b}
/// C. {choice_c}
/// D. {choice_d}
/// Answer: (give just the letter — A, B, C, or D)
/// ```
///
/// The "letter only" hint is a smid-harness-specific add on top of the
/// standard MMLU format. Without it, instruction-tuned models (Qwen2.5,
/// Llama-3, Mistral) commonly answer with the value the question is
/// asking for ("5", "Joule", "1945") rather than the choice letter,
/// and the A-D-only scorer then misses every answer — L4 run #16
/// (ccc9dc0e, 2026-06-29) reported `mmlu=0.00` on Qwen2.5-7B-Instruct
/// even though the model was reasoning through the questions correctly,
/// just not in the scorer's expected shape. The score_mmlu +
/// extract_answer pipeline only matches A-D, so the prompt must coerce
/// the model into emitting a letter.
pub fn format_mmlu_prompt(q: &MmluQuestion) -> String {
    format!(
        "The following is a multiple-choice question about {}.\n{}\nA. {}\nB. {}\nC. {}\nD. {}\nAnswer: (give just the letter — A, B, C, or D)",
        q.subject, q.question, q.choices[0], q.choices[1], q.choices[2], q.choices[3]
    )
}

/// Extract the predicted answer letter from model output.
///
/// Looks for standalone A/B/C/D using common MMLU response patterns:
/// "Answer: A", "answer is B", or a leading/trailing letter.
pub fn extract_answer(output: &str) -> Option<char> {
    let s = output.trim();

    // 1. "Answer:" or "answer:" followed by letter
    for prefix in &["Answer:", "answer:", "ANSWER:"] {
        if let Some(idx) = s.find(prefix) {
            let after = s[idx + prefix.len()..].trim();
            if let Some(ch) = after.chars().next() {
                if matches!(ch, 'A'..='D' | 'a'..='d') {
                    return Some(ch.to_ascii_uppercase());
                }
            }
        }
    }

    // 2. "answer is" / "answer is: " followed by letter
    for phrase in &["answer is", "Answer is", "ANSWER IS"] {
        if let Some(idx) = s.find(phrase) {
            let after = s[idx + phrase.len()..].trim();
            let after = after.strip_prefix(':').unwrap_or(after).trim();
            if let Some(ch) = after.chars().next() {
                if matches!(ch, 'A'..='D' | 'a'..='d') {
                    return Some(ch.to_ascii_uppercase());
                }
            }
        }
    }

    // 3. Require uppercase in prose so the article "a" cannot hide a later choice.
    let bytes = s.as_bytes();
    for i in 0..bytes.len() {
        let ch = bytes[i] as char;
        if !matches!(ch, 'A'..='D') {
            continue;
        }
        let is_standalone = (i == 0 || bytes[i - 1].is_ascii_whitespace() || bytes[i - 1] == b'.')
            && (i + 1 >= bytes.len()
                || bytes[i + 1].is_ascii_whitespace()
                || bytes[i + 1] == b'.'
                || bytes[i + 1] == b','
                || bytes[i + 1] == b')');
        if is_standalone {
            return Some(ch);
        }
    }

    // 4. Keep leading labels like "B: ..." without reading the first letter of a word.
    if let [choice @ b'A'..=b'D', next, ..] = bytes {
        if next.is_ascii_punctuation() {
            return Some(*choice as char);
        }
    }

    // A direct answer like "a" or "d." is unambiguous even in lowercase.
    let mut answer = s.trim_matches(|c: char| c.is_ascii_punctuation()).chars();
    let ch = answer.next()?.to_ascii_uppercase();
    (matches!(ch, 'A'..='D') && answer.next().is_none()).then_some(ch)
}

/// Score a single MMLU question result.
pub fn score_mmlu(predicted: &str, expected: u8) -> MmluResult {
    let expected_char = match expected {
        0 => 'A',
        1 => 'B',
        2 => 'C',
        3 => 'D',
        _ => 'A',
    };
    let pred = extract_answer(predicted).unwrap_or('X');
    MmluResult {
        subject: String::new(),
        correct: pred == expected_char,
        predicted: pred.to_string(),
        expected: expected_char,
    }
}

/// Built-in MMLU smoke test questions (10 questions across 4 subjects).
pub fn builtin_questions() -> Vec<MmluQuestion> {
    vec![
        MmluQuestion {
            subject: "high_school_mathematics".into(),
            question: "If 3x + 7 = 22, what is the value of x?".into(),
            choices: ["3".into(), "5".into(), "7".into(), "15".into()],
            answer: 1,
        },
        MmluQuestion {
            subject: "high_school_mathematics".into(),
            question: "What is the area of a circle with radius r = 3?".into(),
            choices: ["6π".into(), "9π".into(), "12π".into(), "18π".into()],
            answer: 1,
        },
        MmluQuestion {
            subject: "high_school_physics".into(),
            question: "What is the SI unit of force?".into(),
            choices: ["Joule".into(), "Watt".into(), "Newton".into(), "Pascal".into()],
            answer: 2,
        },
        MmluQuestion {
            subject: "high_school_physics".into(),
            question: "An object at rest will remain at rest unless acted upon by an external force. This is:".into(),
            choices: [
                "Newton's First Law".into(),
                "Newton's Second Law".into(),
                "Newton's Third Law".into(),
                "Law of Gravitation".into(),
            ],
            answer: 0,
        },
        MmluQuestion {
            subject: "world_history".into(),
            question: "In what year did World War II end?".into(),
            choices: ["1943".into(), "1944".into(), "1945".into(), "1946".into()],
            answer: 2,
        },
        MmluQuestion {
            subject: "world_history".into(),
            question: "Who was the first President of the United States?".into(),
            choices: [
                "Thomas Jefferson".into(),
                "John Adams".into(),
                "George Washington".into(),
                "Benjamin Franklin".into(),
            ],
            answer: 2,
        },
        MmluQuestion {
            subject: "computer_science".into(),
            question: "What does CPU stand for?".into(),
            choices: [
                "Central Processing Unit".into(),
                "Computer Personal Unit".into(),
                "Central Program Utility".into(),
                "Core Processing Unit".into(),
            ],
            answer: 0,
        },
        MmluQuestion {
            subject: "computer_science".into(),
            question: "Which data structure uses LIFO (Last In, First Out)?".into(),
            choices: ["Queue".into(), "Stack".into(), "Array".into(), "Tree".into()],
            answer: 1,
        },
        MmluQuestion {
            subject: "high_school_biology".into(),
            question: "What is the powerhouse of the cell?".into(),
            choices: [
                "Nucleus".into(),
                "Ribosome".into(),
                "Mitochondria".into(),
                "Endoplasmic Reticulum".into(),
            ],
            answer: 2,
        },
        MmluQuestion {
            subject: "high_school_biology".into(),
            question: "DNA is composed of units called:".into(),
            choices: [
                "Amino acids".into(),
                "Nucleotides".into(),
                "Fatty acids".into(),
                "Monosaccharides".into(),
            ],
            answer: 1,
        },
    ]
}

/// Run the MMLU evaluation suite.
///
/// Phase 1: runs built-in smoke test questions.
/// `model_fn` is a callback that takes a prompt string and returns the model output.
/// Returns the accuracy score (0.0 to 1.0).
pub fn run_mmlu(
    model_fn: &dyn Fn(&str) -> String,
    subset_size: usize,
) -> Result<(f64, Vec<MmluResult>)> {
    let questions = builtin_questions();
    let n = subset_size.min(questions.len());
    let mut results = Vec::with_capacity(n);
    let mut correct = 0usize;

    for q in questions.iter().take(n) {
        let prompt = format_mmlu_prompt(q);
        let output = model_fn(&prompt);
        let result = score_mmlu(&output, q.answer);
        if result.correct {
            correct += 1;
        }
        results.push(result);
    }

    let accuracy = correct as f64 / n as f64;
    Ok((accuracy, results))
}

/// Run MMLU with a default built-in model (heuristic baseline).
///
/// This does NOT use a real model — it returns random answers.
/// Used for testing the eval infrastructure before runtime integration.
pub fn run_mmlu_builtin(subset_size: usize) -> Result<(f64, Vec<MmluResult>)> {
    let model = |prompt: &str| -> String {
        // Use prompt hash as a deterministic-but-diverse answer selector.
        let hash = prompt
            .bytes()
            .fold(0u64, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u64));
        match (hash % 4) as u8 {
            0 => "A".into(),
            1 => "B".into(),
            2 => "C".into(),
            _ => "D".into(),
        }
    };
    run_mmlu(&model, subset_size)
}

/// Run HellaSwag.
pub fn run_hellaswag() -> Result<f64> {
    // Phase 2: HellaSwag implementation.
    // todo!("HellaSwag eval")
    Ok(0.0)
}

/// Run GSM8K.
pub fn run_gsm8k() -> Result<f64> {
    // Phase 2: GSM8K implementation.
    // todo!("GSM8K eval")
    Ok(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_mmlu_prompt_contains_subject() {
        let q = builtin_questions()[0].clone();
        let prompt = format_mmlu_prompt(&q);
        assert!(prompt.contains("high_school_mathematics"));
        assert!(prompt.contains("A."));
        assert!(prompt.contains("D."));
        // Standard MMLU tail "Answer:" is preserved; the smid-specific
        // "letter" hint is appended after it to coerce the model into
        // emitting A/B/C/D instead of the answer value (which would
        // miss the A-D-only scorer). L4 run #16 hit 0/10 on
        // Qwen2.5-7B-Instruct without the suffix; the suffix is the
        // only difference from the standard MMLU format.
        assert!(prompt.contains("Answer:"));
        assert!(prompt.contains("just the letter"));
    }

    #[test]
    fn extract_answer_finds_letter() {
        assert_eq!(extract_answer("The answer is B."), Some('B'));
        assert_eq!(extract_answer("A"), Some('A'));
        assert_eq!(extract_answer("B: oxygen"), Some('B'));
        assert_eq!(extract_answer("  C is correct"), Some('C'));
        assert_eq!(extract_answer("Let me think...\nD"), Some('D'));
    }

    #[test]
    fn extract_answer_skips_articles_before_a_choice() {
        assert_eq!(extract_answer("This is a tricky one, but B"), Some('B'));
        assert_eq!(extract_answer("I'd pick a different option: C"), Some('C'));
    }

    #[test]
    fn extract_answer_accepts_unambiguous_lowercase_choices() {
        // A lone "a" answers the letter-only prompt directly.
        assert_eq!(extract_answer(" a\n"), Some('A'));
        assert_eq!(extract_answer("Answer: b"), Some('B'));
        assert_eq!(extract_answer("The answer is c."), Some('C'));
        assert_eq!(extract_answer("d."), Some('D'));
    }

    #[test]
    fn extract_answer_no_letter() {
        assert_eq!(extract_answer("I don't know"), None);
        assert_eq!(extract_answer("a tricky one"), None);
        assert_eq!(extract_answer("This is a tricky one"), None);
        assert_eq!(extract_answer("bad"), None);
        assert_eq!(extract_answer("red"), None);
    }

    #[test]
    fn score_correct_answer() {
        let result = score_mmlu("B", 1);
        assert!(result.correct);
        assert_eq!(result.expected, 'B');
    }

    #[test]
    fn score_incorrect_answer() {
        let result = score_mmlu("C", 0);
        assert!(!result.correct);
        assert_eq!(result.expected, 'A');
    }

    #[test]
    fn run_mmlu_returns_accuracy() {
        let model = |_prompt: &str| -> String { "A".into() };
        let (accuracy, results) = run_mmlu(&model, 10).unwrap();
        assert!((0.0..=1.0).contains(&accuracy));
        assert_eq!(results.len(), 10);
    }

    #[test]
    fn run_mmlu_perfect_model() {
        // A model that always answers correctly by looking at the question.
        let model = |prompt: &str| -> String {
            let questions = builtin_questions();
            for q in &questions {
                if prompt.contains(&q.question) {
                    return match q.answer {
                        0 => "A".into(),
                        1 => "B".into(),
                        2 => "C".into(),
                        _ => "D".into(),
                    };
                }
            }
            "A".into()
        };
        let (accuracy, _) = run_mmlu(&model, 10).unwrap();
        assert!(
            (accuracy - 1.0).abs() < 0.01,
            "perfect model should get 100%"
        );
    }

    #[test]
    fn run_mmlu_builtin_smoke() {
        let (accuracy, results) = run_mmlu_builtin(5).unwrap();
        assert!(accuracy >= 0.0);
        assert_eq!(results.len(), 5);
    }

    #[test]
    fn hellaswag_gsm8k_stubs() {
        assert!(run_hellaswag().is_ok());
        assert!(run_gsm8k().is_ok());
    }
}
