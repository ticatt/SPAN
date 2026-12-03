import argparse
import json
import os

import dashscope
from dashscope import MultiModalConversation
from moviepy.video.io.ffmpeg_reader import ffmpeg_parse_infos
from tqdm import tqdm


def main(image_folder, output_json, video_dir):
    all_video_dirs = sorted(
        [d for d in os.listdir(image_folder) if os.path.isdir(os.path.join(image_folder, d)) and d != 'plot']
    )
    dashscope.base_http_api_url = "https://dashscope.aliyuncs.com/api/v1"

    text = """
        # Role and Goal
        You are an expert video data annotator specializing in generating precise, concise, and event-centric captions for short video clips, mimicking the style of Charades datasets.
        Your primary goal is to **identify and describe the main action or event sequence** within the given video frames, focusing on the **subject(s) and their primary interaction or activity**.

        # Critical Style Guidelines

        1.  **Focus on Main Action/Event:** Describe only the most significant event or action sequence happening in the clip. **Absolutely avoid describing static scenes, background details, or irrelevant objects/environments.**
        2.  **Temporal & Dynamic Language:** Use verbs that clearly convey action and temporal progression. If an action has a clear start/middle/end within the clip, describe it.
            *   **Good verbs:** "is shown sitting", "pierces", "puts... onto", "continues", "pours", "holds", "bends", "turn... on", "takes", "flips", "holding", "putting... into", "takes".
            *   **Avoid:** "is standing", "is visible", "there is".
        3.  **Conciseness & Clarity (Balance for Charades):**
            *   Formulate a **single, grammatically correct sentence.**
            *   **Avoid complex conjunctions or unnecessary subordinate clauses.** Aim for a direct, impactful statement.
            *   **Prioritize clarity and directness.**
        4.  **Subject Specificity (Balance for ActivityNet & Charades):**
            *   Identify the main actor(s) precisely. Use "A person" if generic, but if a role (e.g., "The groomer", "The player") or specific entity (e.g., "The bull", "A dog", "The car") is evident and central to the action, use that.
            *   If multiple persons are involved in an interaction, describe their roles or relationships as shown (e.g., "A man holds another man").
        5.  **Interaction & Objects (Balance for ActivityNet):**
            *   Mention key objects directly involved in the action (e.g., "a tire", "a wheel", "a tool", "a blanket", "a light switch", "a sandwich", "the bag", "some food").
            *   Describe how subjects interact with these objects.

        # Few-Shot Examples (Study these carefully to understand the balance)

        ## Charades Style Examples:
        Input: [Video of a person turning a light on]
        Output: A person turns a light on.

        Input: [Video of a person taking a large blanket]
        Output: The person takes a large blanket.

        Input: [Video of a person flipping a light switch near a door]
        Output: A person flips the light switch near the door.

        Input: [Video of a person taking some food]
        Output: A person takes some food.

        # Negative Constraints (DO NOT do these):

        *   Do NOT describe background scenery, room decorations, colors of walls, or weather conditions.
        *   Do NOT mention camera angles, shot types, or video quality.
        *   Do NOT start with phrases like "The video shows...", "In this clip...", or "The frames depict...".
        *   Do NOT simply list objects; always describe an action or interaction.
        *   Do NOT include subjective interpretations or emotions unless explicitly shown as an action (e.g., "person smiles").

        # Target Input
        Now, carefully analyze the following video frames and provide a single, concise, and event-centric caption according to the above guidelines
        """
    data_list = []

    for video in tqdm(all_video_dirs):
        duration = ffmpeg_parse_infos(os.path.join(video_dir, video + ".mp4"))["video_duration"]
        filepath = os.path.join(image_folder, video)
        for filename in sorted(os.listdir(filepath)):
            if filename.endswith(".mp4"):
                video_path = os.path.join(filepath, filename)
                glance = float(filename.split('_')[-1][:-4])
                output = api_caption_gen(video_path, text)
                data_list.append([video, duration, [0.0, 0.0], output, glance])

    with open(output_json, 'w', encoding='utf-8') as fr:
        json.dump(data_list, fr, indent=4, ensure_ascii=False)


def api_caption_gen(video_path, text):
    messages = [
        {
            'role': 'user',
            'content': [
                {'video': video_path, "fps": 2},
                {'text': text},
            ],
        },
    ]
    response = MultiModalConversation.call(
        api_key=os.environ["DASHSCOPE_API_KEY"],
        model='qwen3.5-plus',
        enable_thinking=False,
        messages=messages,
    )
    return response.output.choices[0].message.content[0]["text"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video_dir', required=True, help='Directory of original training MP4 files')
    parser.add_argument('--image_folder', default='cache_data/charades_segments')
    parser.add_argument('--output_dir', default='data_video_generator/generated')
    parser.add_argument('--base_name', default='captions')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    image_folder = args.image_folder
    os.makedirs(args.output_dir, exist_ok=True)

    output_json = os.path.join(args.output_dir, f'{args.base_name}.json')
    main(image_folder, output_json, args.video_dir)
