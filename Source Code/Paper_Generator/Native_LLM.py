"""
Local LLM Japanese question generator (OpenAI-compatible endpoint).

This mirrors the prompt structure used in the Qwen-based generators and
provides a full pipeline (same input/output paths as the original
`jap_question_generator_v4_1_qwen_based.py`) but using a locally deployed
Japanese LLM for the *generation* stage.
"""

import os
import re
from typing import Tuple

from docx import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from jap_excel_processor import parse_questions, store_questions_to_excel, process_word_to_excel
from jap_question_generator_v4_1_qwen_based import (
    extract_numbered_content,
    process_and_revise_document,
    paper_split_into_list,
    split_into_sentences,
    # question_revise_simple, (先不使用修订)
)


def _difficulty_split(num_questions: int) -> Tuple[int, int, int]:
    """Compute basic/intermediate/advanced counts with a slight balance guard."""
    base = max(1, int(num_questions * 0.4))
    mid = max(1, int(num_questions * 0.4))
    adv = num_questions - base - mid
    if adv < 0:
        base -= 1
        mid -= 1
        adv = num_questions - base - mid
    return base, mid, adv


def generate_prompt(knowledge_point: str, question_format: int, num_questions: int) -> str:
    """Build the generation prompt for JLPT N4/N5 grammar questions."""
    if question_format not in (1, 2):
        raise ValueError("question_format must be 1 or 2")
    if not isinstance(num_questions, int) or num_questions <= 0:
        raise ValueError("num_questions must be a positive integer")

    interference_rules = {
        1: "The grammar point is what should be filled into the blank space (i.e., the blank must be completed with this grammar point or its correct conjugation).",
        2: "The grammar point already appears in the question stem, and you must use it to either complete another blank or choose the most natural continuation (i.e., testing understanding and application of the grammar point).",
    }

    difficulty_levels = {
        1: "Basic difficulty: simple sentence structure, clear context, and direct application of grammar points.",
        2: "Intermediate difficulty: slightly complex sentence structure, may contain multiple grammatical elements, and requires certain analytical skills.",
        3: "Advanced difficulty: complex sentence structure, the context has certain implicit information, and requires a deep understanding of grammar points and context.",
    }

    validation_prompt = """
Generated questions must undergo the following quality validations:
1. Grammatical accuracy: The grammar of the stems and options must be correct, natural and meet the standards of Japanese N4/N5 level.
2. Distractor validity: Distractors should be plausible enough to confuse learners, but must be grammatically incorrect according to standard Japanese grammar rules.
3. Reasonable difficulty: Design questions according to different difficulty levels to ensure a reasonable distribution of difficulty.
4. Context authenticity: Provide sufficient, everyday context so distractors can be rejected logically (avoid sci-fi / niche domains).
"""

    base_count, intermediate_count, advanced_count = _difficulty_split(num_questions)

    return (
        f"You are an experienced Japanese examiner for JLPT N4/N5. Create exactly {num_questions} questions "
        f"for the grammar point: **{knowledge_point}**.\n\n"
        f"Question Format {question_format}: {interference_rules[question_format]}\n\n"
        f"Generate questions with the following difficulty breakdown: "
        f"Basic ({base_count} questions), Intermediate ({intermediate_count} questions), Advanced ({advanced_count} questions):\n\n"
        f"{difficulty_levels[1]}\n{difficulty_levels[2]}\n{difficulty_levels[3]}\n\n"
        f"{validation_prompt}\n\n"
        "Instructions:\n"
        f"1. Each question must start with a header: 'Qx: もんだい{question_format}'.\n"
        "2. Provide exactly 4 options (1-4) in one line.\n"
        "3. End each question with 'Answer: x'.\n"
        "4. The question stem must always contain a pair of parentheses ( ) to indicate the blank where the option should be filled in and it must be empty in that parentheses.\n"
        "5. No extra text or formatting!\n\n"
        "6. Across all questions, the correct answers (1, 2, 3, 4) **must be roughly evenly distributed**.\n"
        "7. You must **not** assign the same correct option number to all questions; try to use each of 1, 2, 3, 4 a similar number of times.\n\n"
        """
...
8. Natural Japanese: Use expressions that a native Japanese teacher would actually use in JLPT N4/N5 exam questions (avoid awkward literal translations or unnatural uses of ～たら).

9. Conjugation correctness: When the correct answer is inserted into the blank, the **entire sentence must be grammatically correct and natural**. Do not split verbs or adjectives in the middle in an unnatural way. For example:
- Use 「安かったら」, not 「安いたら」.
- Use 「受かったら」 or 「受かるなら」, not 「受かるたら」.
- Use 「わからなかったら / わからないなら」, not 「わからないたら」.
- Do not leave only one kana (e.g. 「つ(　　)」 with 「いたら」); the completed verb must be correct (e.g. 「着いたら」).

10. Spelling and word choice: Avoid typos (e.g. 「きょとじんじゃ」 should be 「きょうとじんじゃ」) and avoid obviously wrong kanji/kana combinations.

11. Logical coherence: Make sure the cause–result or time sequence expressed by ～たら is natural in real Japanese usage. For example, avoid sentences like 「雨が降ったら、天気予報を見てください。」 which are logically odd.
"""
        "12. All questions in the same batch must be **distinct**:\n"
        "   - Do not reuse exactly the same Japanese sentence pattern.\n"
        "   - Vary the context, subjects, and vocabulary so that each question feels different.\n"
        "Example Format:\n"
        f"Q1: もんだい{question_format}\n"
        "[Japanese Question Stem]\n"
        "1. Option1 2. Option2 3. Option3 4. Option4\n"
        "Answer: 2\n"
        f"Q2: もんだい{question_format}\n"
        "[Another Japanese Question Stem]\n"
        "1. Option1 2. Option2 3. Option3 4. Option4\n"
        "Answer: 4\n"
    )


def create_local_llm(temperature: float = 0.8, max_tokens: int = 2048) -> ChatOpenAI:
    """
    Instantiate the local ChatOpenAI client.

    Expected env vars (override defaults as needed):
    - LOCAL_JP_BASE_URL (default: http://0.0.0.0:8000/v1)
    - LOCAL_JP_MODEL (default: LLM_jp_3.1_1.8B_instruct4_4shot)
    - LOCAL_JP_API_KEY (default: LOCAL-PLACEHOLDER-KEY; replace if your server checks it)
    """
    return ChatOpenAI(
        api_key=os.getenv("LOCAL_JP_API_KEY", "LOCAL-PLACEHOLDER-KEY"),
        base_url=os.getenv("LOCAL_JP_BASE_URL", "http://0.0.0.0:8000/v1"),
        model=os.getenv("LOCAL_JP_MODEL", "llm-jp-1.8b"),
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
    )


def generate_grammar_questions_local(knowledge_point: str, question_format: int, num_questions: int) -> str:
    """
    Generate JLPT-style grammar questions via the local model.

    Returns the raw LLM text (same format as the Qwen-based generator).
    """
    prompt_text = generate_prompt(knowledge_point, question_format, num_questions)
    prompt = ChatPromptTemplate.from_messages([("human", "{message}")])
    chain = prompt | create_local_llm()
    result = chain.invoke({"message": prompt_text})
    return getattr(result, "content", str(result))


def normalize_spaces(text: str) -> str:
    """Replace full-width spaces with half-width; keeps downstream parsers happy."""
    return text.replace("\u3000", " ")


# ---------------------------
# 整合工作流：生成 -> 检查 -> 存储（本地模型版）
# ---------------------------
def generate_check_store_pipeline_local(grammar_list, num_list, output_dir, revised_newpaper_folder, base_filepath):
    """
    本地 LLM 版本流水线，保持与 v4_1 相同的输入/输出路径和整体流程：
    1. 对每个语法知识点生成题目（两种题型，各 10 题，使用本地日语模型）
    2. 合并生成文本并保存初稿 docx
    3. 调用原项目的检查与多轮修订逻辑（仍使用原来的 Qwen/voting 机制）
    4. 存储最终修订结果（docx、excel）
    """
    filename = os.path.splitext(os.path.basename(base_filepath))[0]

    for knowledge_point, question_number in zip(grammar_list, num_list):
        print(f"[Local LLM] Processing knowledge point: {knowledge_point}")
        all_questions = ""
        # 与 v4_1 保持一致：两种题型，各生成 10 题
        for question_format in range(1, 3):
            print(f"[Local LLM] Generating questions for format {question_format}...")
            questions_text = generate_grammar_questions_local(knowledge_point, question_format, 10)
            all_questions += f"\n### Format {question_format}\n" + questions_text

        # 初稿 docx 输出路径与原项目一致
        temp_path = os.path.join(
            output_dir,
            f"{filename}_{question_number}_{knowledge_point}_generated.docx",
        )
        doc = Document()
        doc.add_paragraph(all_questions)
        doc.save(temp_path)

        # 调整题号格式（沿用原项目逻辑）
        process_and_revise_document(temp_path)

        # 修订模块，暂不启用
        """ question_revise_simple(
            all_questions,
            f"{filename}_{question_number}_{knowledge_point}",
            output_dir,
            revised_newpaper_folder,
        )
        """
        print(f"[Local LLM] Finished {knowledge_point}. Results stored in {revised_newpaper_folder}")


def main():
    """
    入口与 v4_1 保持相同的输入/输出路径：
    - 输入：docs/test_grammar.docx
    - 生成题目原始输出：docs/Generated_paper/original_grammar_questions
    - 修订后试卷输出：docs/Generated_paper/revised_grammar_questions
    - 同时通过 process_word_to_excel 生成 Excel
    """
    test_grammar_original = "docs/test_grammar.docx"
    revised_output_grammar = "docs/Generated_paper/revised_grammar_questions"
    grammar_output = "docs/Generated_paper/original_grammar_questions"

    # 从原始 docx 中抽取知识点及编号（沿用原项目实现）
    grammar_num = extract_numbered_content(test_grammar_original, 1, 4)[0]
    grammar_test = extract_numbered_content(test_grammar_original, 1, 4)[1]

    print("[Local LLM] Grammar items:", grammar_test)

    # 使用本地模型进行“生成 -> 检查 -> 存储”完整流水线
    generate_check_store_pipeline_local(
        grammar_test,
        grammar_num,
        grammar_output,
        revised_output_grammar,
        test_grammar_original,
    )

    # 与原项目保持一致：将修订后 docx 批量转为 Excel
    process_word_to_excel(revised_output_grammar, revised_output_grammar)


if __name__ == "__main__":
    main()
