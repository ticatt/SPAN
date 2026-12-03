import argparse
import json
import re

from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def clean_sentence(s: str):
    """Strip list markers and normalize whitespace in a generated caption."""
    s = s.strip().strip('"').strip("'")

    s = re.sub(r"^\s*[\[\(\{]?\s*\d+[\]\)\}:.\-、)]*\s*", "", s)
    s = re.sub(r"^[\-\•\*]\s*", "", s)

    s = re.sub(r"^\[?(.*)\]?$", r"\1", s)

    s = re.sub(r"\s+", " ", s).strip()

    return s


def qwen_correct_caption(caption, tokenizer, model):
    prompt = f"""
    You are normalizing action descriptions for a video understanding dataset.

    Task:
    Given a raw caption describing an action, rewrite it into a clear, natural, and commonly used English sentence.

    Requirements:
    1. Preserve the original meaning exactly.
    2. The rewritten sentence must explicitly include the human subject and MUST start with “a person”.
    3. Do NOT remove the subject.
    4. Use concise and standard action wording commonly used in video datasets.
    5. Avoid rare or unusual phrasing.
    6. Avoid unnatural synonyms or verbose expressions.
    7. Use direct and literal action descriptions (e.g., “a person takes clothes out of a dryer”, “a person opens a door”).
    8. Do not add, remove, or infer extra actions.

    Raw caption: {caption}

    Return only the rewritten sentences in one line.
    """

    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=1024
    )

    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

    try:
        # Skip reasoning through the last Qwen </think> token (151668).
        index = len(output_ids) - output_ids[::-1].index(151668)
    except ValueError:
        index = 0

    content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip()

    corrected = clean_sentence(content)

    return corrected


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="Qwen/Qwen3-8B",
                        help="Local model directory or Hugging Face model ID")
    parser.add_argument(
        "--input-json",
        default="data_video_generator/generated/captions.json",
        help="Path to the input captions JSON file"
    )
    parser.add_argument(
        "--output-json-base",
        default="data_video_generator/generated/normalized_captions",
        help="Output path without the .json extension"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    input_json = args.input_json
    output_json = f"{args.output_json_base}.json"
    with open(input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype="auto", device_map="auto")
    new_data = []

    for item in tqdm(data):
        corrected = qwen_correct_caption(item[3], tokenizer, model)
        item.append(corrected)
        new_data.append(item)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(new_data, f, indent=4, ensure_ascii=False)

    print(f"Saved normalized captions to {output_json}")


if __name__ == "__main__":
    main()
