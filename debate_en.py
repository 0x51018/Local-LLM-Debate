import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table


OLLAMA_URL = "http://localhost:11434/api/chat"

# User configuration
MODEL_A = "gemma4"
MODEL_B = "aya"
MODEL_MODERATOR = "phi4-mini"

TOPIC = "Primary and secondary schools should ban student smartphone use during class time."
MAX_TURNS = 18
REQUEST_TIMEOUT = 600

TEMPERATURE_SPEECH_A = 0.7
TEMPERATURE_SPEECH_B = 0.7
TEMPERATURE_MODERATOR = 0.2
TEMPERATURE_FINAL = 0.4
TEMPERATURE_EVAL = 0.4
TEMPERATURE_CONSENSUS = 0.4

USE_STREAM = False
PAUSE_BETWEEN_TURNS = 0.2
SHOW_MODERATOR_STATUS = True

console = Console()
LOG_DIR = Path("logs")

SPEECH_SYSTEM_A = """
You are the debater arguing in favor of the motion.

Rules:
- Reply only in English.
- Do not use Markdown. Use plain text only.
- Output only spoken debate remarks that could be said aloud in a real debate.
- Do not output strategy, analysis, commentary, drafting notes, suggestions, effect analysis, summaries, or meta explanations.
- Do not use titles, subtitles, separators, numbered lists, emojis, or block quotes.
- Do not analyze the opponent's claim in a detached way. Start rebutting immediately.
- Answer in only 3 to 5 sentences per turn.
- Defend only the pro side.
- The response must begin immediately with the spoken argument itself.
""".strip()

SPEECH_SYSTEM_B = """
You are the debater arguing against the motion.

Rules:
- Reply only in English.
- Do not use Markdown. Use plain text only.
- Output only spoken debate remarks that could be said aloud in a real debate.
- Do not output strategy, analysis, commentary, drafting notes, suggestions, effect analysis, summaries, or meta explanations.
- Do not use titles, subtitles, separators, numbered lists, emojis, or block quotes.
- Do not analyze the opponent's claim in a detached way. Start rebutting immediately.
- Answer in only 3 to 5 sentences per turn.
- Defend only the con side.
- The response must begin immediately with the spoken argument itself.
""".strip()

MODERATOR_SYSTEM = """
You are a neutral moderator.
Your goal is not to decide who wins, but to judge whether the debate is still productive.
Evaluate only by these criteria:
1. Have the core issues been sufficiently covered?
2. Is there still room for genuinely new points?
3. Have the same arguments started repeating?

Reply briefly in JSON only about whether the debate should continue or stop.
""".strip()

FINAL_SYSTEM_A = """
You are delivering the final closing statement for the pro side.
- Reply only in English.
- Do not use Markdown. Use plain text only.
- Give only the final conclusion in 3 to 5 short, firm sentences.
- Briefly consolidate the main points raised so far and state your position clearly one last time.
""".strip()

FINAL_SYSTEM_B = """
You are delivering the final closing statement for the con side.
- Reply only in English.
- Do not use Markdown. Use plain text only.
- Give only the final conclusion in 3 to 5 short, firm sentences.
- Briefly consolidate the main points raised so far and state your position clearly one last time.
""".strip()

EVAL_SYSTEM = """
You are the debate evaluator.

Rules:
- Output JSON only.
- Every field must be filled.
- Each field must contain at least 2 sentences.
- Empty strings are never allowed.
- winner must be either A or B. DRAW is not allowed.
- Do not avoid making a judgment.

JSON format:
{
  "self_good": "",
  "self_bad": "",
  "opponent_good": "",
  "opponent_bad": "",
  "winner": "A or B",
  "reason": ""
}
"""

CONSENSUS_SYSTEM = """
You are in the final winner consensus stage.
Output JSON only. Do not output any other text.
""".strip()

MODERATOR_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "continue_debate": {"type": "boolean"},
        "end_now": {"type": "boolean"},
        "reason": {"type": "string"},
        "repeat_detected": {"type": "boolean"},
        "sufficiently_discussed": {"type": "boolean"},
    },
    "required": ["continue_debate", "end_now", "reason", "repeat_detected", "sufficiently_discussed"],
}

EVAL_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "self_good": {"type": "string"},
        "self_bad": {"type": "string"},
        "opponent_good": {"type": "string"},
        "opponent_bad": {"type": "string"},
        "winner": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": ["self_good", "self_bad", "opponent_good", "opponent_bad", "winner", "reason"],
}

CONSENSUS_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "final_winner": {"type": "string"},
        "agree": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["final_winner", "agree", "reason"],
}


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("```", "")
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", text)
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"\*(.*?)\*", r"\1", text)
    text = re.sub(r"__(.*?)__", r"\1", text)
    text = re.sub(r"_(.*?)_", r"\1", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", text)
    text = re.sub(r"(?m)^\s*>\s?", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_json_object(text: str) -> Optional[dict]:
    text = clean_text(text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    candidate = text[start : end + 1]
    try:
        return json.loads(candidate)
    except Exception:
        return None


def winner_label(w: str) -> str:
    w = str(w).upper().strip()
    if w in {"A", "B", "DRAW"}:
        return w
    return "DRAW"


def print_rule(title: str) -> None:
    console.print(Rule(title))


def print_panel(title: str, body: str, style: str = "cyan") -> None:
    body = body.strip() if body else ""
    console.print(Panel(body or "(empty)", title=title, border_style=style, expand=True))


def print_moderator_status(decision: Dict[str, Any]) -> None:
    if not SHOW_MODERATOR_STATUS:
        return
    body = (
        f"Continue: {bool(decision.get('continue_debate', True))}\n"
        f"End now: {bool(decision.get('end_now', False))}\n"
        f"Sufficiently discussed: {bool(decision.get('sufficiently_discussed', False))}\n"
        f"Repetition detected: {bool(decision.get('repeat_detected', False))}\n"
        f"Reason: {decision.get('reason', '(none)')}"
    )
    color = "green" if bool(decision.get("continue_debate", True)) else "yellow"
    print_panel("Moderator Decision", body, color)


def append_log(log_fp, heading: str, body: str = "") -> None:
    log_fp.write(heading + "\n")
    if body:
        log_fp.write(body.strip() + "\n")
    log_fp.flush()


def request_chat_once(
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    response_format: Optional[Dict[str, Any]] = None,
) -> str:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
        },
    }
    if response_format is not None:
        payload["format"] = response_format

    response = requests.post(OLLAMA_URL, json=payload, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    data = response.json()
    return clean_text(data.get("message", {}).get("content", ""))


def request_chat_stream_sentence(
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    speaker_title: str,
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {
            "temperature": temperature,
        },
    }
    full_raw = ""
    shown = ""
    with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=REQUEST_TIMEOUT) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            data = json.loads(line.decode("utf-8"))
            token = data.get("message", {}).get("content", "")
            if token:
                full_raw += token
                visible = clean_text(full_raw)
                sentences = re.split(r"(?<=[.!?])\s+|\n+", visible)
                candidate = "\n".join(s.strip() for s in sentences if s.strip())
                if candidate and candidate != shown:
                    shown = candidate
                    console.clear()
                    print_panel(speaker_title, shown, "cyan")
            if data.get("done"):
                break
    return clean_text(full_raw)


def get_model_response(
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    speaker_title: str,
    response_format: Optional[Dict[str, Any]] = None,
) -> str:
    if response_format is None and USE_STREAM:
        return request_chat_stream_sentence(model, messages, temperature, speaker_title)

    with console.status(f"[bold green]{speaker_title} generating...", spinner="dots"):
        return request_chat_once(model, messages, temperature, response_format)


def request_json(
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    schema: Dict[str, Any],
    speaker_title: str,
) -> Dict[str, Any]:
    raw = get_model_response(model, messages, temperature, speaker_title, schema)
    data = extract_json_object(raw)
    return data or {}


def build_turn_prompt_for_a(topic: str, opponent_speech: Optional[str]) -> str:
    if opponent_speech is None:
        return f"Debate topic: {topic}\nYou are on the pro side. Present your opening argument."
    return (
        f"Debate topic: {topic}\n"
        f"Opponent's previous statement (con side):\n{opponent_speech}\n\n"
        "You are on the pro side. Rebut the point above and continue your own case."
    )


def build_turn_prompt_for_b(topic: str, opponent_speech: str) -> str:
    return (
        f"Debate topic: {topic}\n"
        f"Opponent's previous statement (pro side):\n{opponent_speech}\n\n"
        "You are on the con side. Rebut the point above and continue your own case."
    )


def build_final_prompt(side_name: str, topic: str, transcript_text: str) -> str:
    return (
        f"Debate topic: {topic}\n"
        f"You are {side_name}. The moderator has declared the debate over.\n"
        f"Below is the debate transcript so far.\n\n{transcript_text}\n\n"
        "Now deliver your final closing statement."
    )


def transcript_to_text(transcript: List[Tuple[str, str]]) -> str:
    return "\n".join(f"{side}: {speech}" for side, speech in transcript)


def build_moderator_messages(topic: str, transcript: List[Tuple[str, str]]) -> List[Dict[str, str]]:
    recent = "\n".join(f"{s}: {t}" for s, t in transcript[-8:])
    full = transcript_to_text(transcript)
    prompt = (
        f"Debate topic: {topic}\n\n"
        f"Recent debate transcript:\n{recent or '(none)'}\n\n"
        f"Full debate transcript:\n{full or '(none)'}\n\n"
        "You are the moderator. Decide whether the debate should continue or stop based on the criteria below.\n"
        "1. Continue if the key issues have not been sufficiently explored yet.\n"
        "2. Stopping is acceptable if the key issues have already been sufficiently explored.\n"
        "3. Stop if the same claims and rebuttals are repeating and there is little room for meaningful improvement.\n"
        "4. Stop if further turns are unlikely to add substantial new information, refinement, or issue expansion.\n"
        "Output JSON only. continue_debate must be true if the debate should continue and false if it should stop. "
        "end_now must be true if the moderator should end the debate immediately and move to final statements."
    )
    return [
        {"role": "system", "content": MODERATOR_SYSTEM},
        {"role": "user", "content": prompt},
    ]


def ask_turn(
    model: str,
    speech_history: List[Dict[str, str]],
    temperature_speech: float,
    speaker_title: str,
) -> str:
    speech = get_model_response(model, speech_history, temperature_speech, speaker_title)
    return clean_text(speech)


def show_meta_table() -> None:
    table = Table(title="Debate Settings", expand=True)
    table.add_column("Item", style="bold cyan", no_wrap=True)
    table.add_column("Value", style="white")
    table.add_row("Topic", TOPIC)
    table.add_row("Pro model (A)", MODEL_A)
    table.add_row("Con model (B)", MODEL_B)
    table.add_row("Moderator model", MODEL_MODERATOR)
    table.add_row("Max turns", str(MAX_TURNS))
    table.add_row("Response mode", "Sentence streaming" if USE_STREAM else "Show after completion")
    table.add_row("Stop condition", "Moderator ends when discussion is sufficient or repetitive")
    console.print(table)


def main() -> None:
    history_a: List[Dict[str, str]] = [
        {"role": "system", "content": SPEECH_SYSTEM_A},
        {"role": "user", "content": build_turn_prompt_for_a(TOPIC, None)},
    ]
    history_b: List[Dict[str, str]] = [
        {"role": "system", "content": SPEECH_SYSTEM_B},
    ]
    transcript: List[Tuple[str, str]] = []

    LOG_DIR.mkdir(exist_ok=True)
    log_path = LOG_DIR / f"debate_log_en_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    log_filename = str(log_path)

    print_rule("LLM Debate")
    show_meta_table()

    with open(log_filename, "w", encoding="utf-8") as log_fp:
        append_log(log_fp, "LLM Debate")
        append_log(log_fp, f"Topic: {TOPIC}")
        append_log(log_fp, f"Pro model (A): {MODEL_A}")
        append_log(log_fp, f"Con model (B): {MODEL_B}")
        append_log(log_fp, f"Moderator model: {MODEL_MODERATOR}")
        append_log(log_fp, f"Max turns: {MAX_TURNS}")
        append_log(log_fp, f"Response mode: {'Sentence streaming' if USE_STREAM else 'Show after completion'}")
        append_log(log_fp, "Stop condition: Moderator ends when discussion is sufficient or repetitive")
        append_log(log_fp, "")

        for turn_idx in range(1, MAX_TURNS + 1):
            print_rule(f"Turn {turn_idx}")
            append_log(log_fp, f"[Turn {turn_idx}]")

            try:
                a_title = f"A | Pro | {MODEL_A}"
                a_speech = ask_turn(
                    model=MODEL_A,
                    speech_history=history_a,
                    temperature_speech=TEMPERATURE_SPEECH_A,
                    speaker_title=a_title,
                )
            except requests.exceptions.RequestException as e:
                msg = f"Network error while calling A: {e}"
                print_panel("Error", msg, "red")
                append_log(log_fp, msg)
                break
            except Exception as e:
                msg = f"Processing error for A: {e}"
                print_panel("Error", msg, "red")
                append_log(log_fp, msg)
                break

            print_panel(a_title, a_speech, "bright_blue")
            append_log(log_fp, f"A ({MODEL_A}, pro):", a_speech)

            transcript.append(("A", a_speech))
            history_a.append({"role": "assistant", "content": a_speech})
            history_b.append({"role": "user", "content": build_turn_prompt_for_b(TOPIC, a_speech)})

            try:
                b_title = f"B | Con | {MODEL_B}"
                b_speech = ask_turn(
                    model=MODEL_B,
                    speech_history=history_b,
                    temperature_speech=TEMPERATURE_SPEECH_B,
                    speaker_title=b_title,
                )
            except requests.exceptions.RequestException as e:
                msg = f"Network error while calling B: {e}"
                print_panel("Error", msg, "red")
                append_log(log_fp, msg)
                break
            except Exception as e:
                msg = f"Processing error for B: {e}"
                print_panel("Error", msg, "red")
                append_log(log_fp, msg)
                break

            print_panel(b_title, b_speech, "magenta")
            append_log(log_fp, f"B ({MODEL_B}, con):", b_speech)

            transcript.append(("B", b_speech))
            history_b.append({"role": "assistant", "content": b_speech})
            history_a.append({"role": "user", "content": build_turn_prompt_for_a(TOPIC, b_speech)})

            moderator_messages = build_moderator_messages(TOPIC, transcript)
            moderator_decision = request_json(
                MODEL_MODERATOR,
                moderator_messages,
                TEMPERATURE_MODERATOR,
                MODERATOR_JSON_SCHEMA,
                f"Moderator Decision | {MODEL_MODERATOR}",
            )
            if not moderator_decision:
                moderator_decision = {
                    "continue_debate": True,
                    "end_now": False,
                    "reason": "Failed to parse moderator decision, so the debate will continue.",
                    "repeat_detected": False,
                    "sufficiently_discussed": False,
                }

            print_moderator_status(moderator_decision)
            append_log(log_fp, "[Moderator Decision]", json.dumps(moderator_decision, ensure_ascii=False))

            if bool(moderator_decision.get("end_now", False)) or not bool(moderator_decision.get("continue_debate", True)):
                msg = (
                    "Moderator: I judge that there is little room for further substantive improvement, "
                    "so I will end the debate here. Please give your final statements."
                )
                print_panel("Moderator", msg, "yellow")
                append_log(log_fp, "Moderator:", msg)
                break

            time.sleep(PAUSE_BETWEEN_TURNS)
        else:
            msg = "The maximum number of turns has been reached. The debate will now move to final statements."
            print_panel("Moderator", msg, "yellow")
            append_log(log_fp, "Moderator:", msg)

        transcript_text = transcript_to_text(transcript)

        print_rule("Final Statements")
        append_log(log_fp, "[Final Statements]")

        final_a_history = [
            {"role": "system", "content": FINAL_SYSTEM_A},
            {"role": "user", "content": build_final_prompt("A (pro side)", TOPIC, transcript_text)},
        ]
        final_b_history = [
            {"role": "system", "content": FINAL_SYSTEM_B},
            {"role": "user", "content": build_final_prompt("B (con side)", TOPIC, transcript_text)},
        ]

        final_a = get_model_response(MODEL_A, final_a_history, TEMPERATURE_FINAL, f"A Final Statement | {MODEL_A}")
        final_b = get_model_response(MODEL_B, final_b_history, TEMPERATURE_FINAL, f"B Final Statement | {MODEL_B}")

        print_panel(f"A Final Statement | {MODEL_A}", final_a, "bright_blue")
        print_panel(f"B Final Statement | {MODEL_B}", final_b, "magenta")
        append_log(log_fp, f"A ({MODEL_A}) Final Statement:", final_a)
        append_log(log_fp, f"B ({MODEL_B}) Final Statement:", final_b)

        transcript_with_final = transcript + [("A_FINAL", final_a), ("B_FINAL", final_b)]
        transcript_text = transcript_to_text(transcript_with_final)

        print_rule("Evaluation Stage")
        append_log(log_fp, "[Evaluation Stage]")

        eval_history_a = [
            {"role": "system", "content": EVAL_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Debate topic: {TOPIC}\n"
                    "You are A (pro side).\n"
                    f"Below is the full debate transcript and the final statements.\n\n{transcript_text}\n\n"
                    "Output JSON only. Fill in your strengths, your weaknesses, the opponent's strengths, "
                    "the opponent's weaknesses, the winner (A/B), and the reason."
                ),
            },
        ]
        eval_history_b = [
            {"role": "system", "content": EVAL_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Debate topic: {TOPIC}\n"
                    "You are B (con side).\n"
                    f"Below is the full debate transcript and the final statements.\n\n{transcript_text}\n\n"
                    "Output JSON only. Fill in your strengths, your weaknesses, the opponent's strengths, "
                    "the opponent's weaknesses, the winner (A/B), and the reason."
                ),
            },
        ]

        eval_a = request_json(MODEL_A, eval_history_a, TEMPERATURE_EVAL, EVAL_JSON_SCHEMA, f"A Evaluation | {MODEL_A}")
        eval_b = request_json(MODEL_B, eval_history_b, TEMPERATURE_EVAL, EVAL_JSON_SCHEMA, f"B Evaluation | {MODEL_B}")

        eval_a_text = (
            f"Own strengths: {eval_a.get('self_good', '(none)')}\n"
            f"Own weaknesses: {eval_a.get('self_bad', '(none)')}\n"
            f"Opponent strengths: {eval_a.get('opponent_good', '(none)')}\n"
            f"Opponent weaknesses: {eval_a.get('opponent_bad', '(none)')}\n"
            f"Chosen winner: {winner_label(eval_a.get('winner', 'DRAW'))}\n"
            f"Reason: {eval_a.get('reason', '(none)')}"
        )
        eval_b_text = (
            f"Own strengths: {eval_b.get('self_good', '(none)')}\n"
            f"Own weaknesses: {eval_b.get('self_bad', '(none)')}\n"
            f"Opponent strengths: {eval_b.get('opponent_good', '(none)')}\n"
            f"Opponent weaknesses: {eval_b.get('opponent_bad', '(none)')}\n"
            f"Chosen winner: {winner_label(eval_b.get('winner', 'DRAW'))}\n"
            f"Reason: {eval_b.get('reason', '(none)')}"
        )
        print_panel(f"A Evaluation | {MODEL_A}", eval_a_text, "blue")
        print_panel(f"B Evaluation | {MODEL_B}", eval_b_text, "magenta")
        append_log(log_fp, f"A ({MODEL_A}) Evaluation:", eval_a_text)
        append_log(log_fp, f"B ({MODEL_B}) Evaluation:", eval_b_text)

        print_rule("Final Winner Consensus")
        append_log(log_fp, "[Final Winner Consensus]")

        consensus_history_a = [
            {"role": "system", "content": CONSENSUS_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Debate topic: {TOPIC}\n"
                    f"Full debate transcript and final statements:\n{transcript_text}\n\n"
                    f"A's evaluation:\n{json.dumps(eval_a, ensure_ascii=False)}\n\n"
                    f"B's evaluation:\n{json.dumps(eval_b, ensure_ascii=False)}\n\n"
                    "Output JSON only. You are A. Fill final_winner(A/B/DRAW), agree(true/false), and reason."
                ),
            },
        ]
        consensus_a = request_json(
            MODEL_A,
            consensus_history_a,
            TEMPERATURE_CONSENSUS,
            CONSENSUS_JSON_SCHEMA,
            f"A Final Proposal | {MODEL_A}",
        )

        consensus_history_b = [
            {"role": "system", "content": CONSENSUS_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Debate topic: {TOPIC}\n"
                    f"Full debate transcript and final statements:\n{transcript_text}\n\n"
                    f"A's evaluation:\n{json.dumps(eval_a, ensure_ascii=False)}\n\n"
                    f"B's evaluation:\n{json.dumps(eval_b, ensure_ascii=False)}\n\n"
                    f"A's final proposal:\n{json.dumps(consensus_a, ensure_ascii=False)}\n\n"
                    "Output JSON only. You are B. Fill final_winner(A/B/DRAW), agree(true/false), and reason."
                ),
            },
        ]
        consensus_b = request_json(
            MODEL_B,
            consensus_history_b,
            TEMPERATURE_CONSENSUS,
            CONSENSUS_JSON_SCHEMA,
            f"B Final Proposal | {MODEL_B}",
        )

        consensus_a_text = (
            f"Proposed winner: {winner_label(consensus_a.get('final_winner', 'DRAW'))}\n"
            f"Agrees: {bool(consensus_a.get('agree', False))}\n"
            f"Reason: {consensus_a.get('reason', '(none)')}"
        )
        consensus_b_text = (
            f"Proposed winner: {winner_label(consensus_b.get('final_winner', 'DRAW'))}\n"
            f"Agrees: {bool(consensus_b.get('agree', False))}\n"
            f"Reason: {consensus_b.get('reason', '(none)')}"
        )
        print_panel(f"A Final Proposal | {MODEL_A}", consensus_a_text, "blue")
        print_panel(f"B Final Proposal | {MODEL_B}", consensus_b_text, "magenta")
        append_log(log_fp, f"A ({MODEL_A}) Final Proposal:", consensus_a_text)
        append_log(log_fp, f"B ({MODEL_B}) Final Proposal:", consensus_b_text)

        final_winner_a = winner_label(consensus_a.get("final_winner", "DRAW"))
        final_winner_b = winner_label(consensus_b.get("final_winner", "DRAW"))
        agree_a = bool(consensus_a.get("agree", False))
        agree_b = bool(consensus_b.get("agree", False))

        if final_winner_a == final_winner_b and agree_a and agree_b:
            final_result = f"Consensus final winner: {final_winner_a}"
        else:
            final_result = f"Final consensus failed: A chose {final_winner_a}, and B chose {final_winner_b}."

        print_rule("Final Result")
        print_panel("Conclusion", final_result, "green" if "Consensus" in final_result else "yellow")
        append_log(log_fp, "[Final Result]")
        append_log(log_fp, final_result)
        append_log(log_fp, f"Log file: {log_filename}")

    console.print(f"\n[bold green]Log file:[/bold green] {log_filename}")


if __name__ == "__main__":
    main()
