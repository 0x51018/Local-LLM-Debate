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

# 사용자 설정
MODEL_A = "gemma4"
MODEL_B = "aya"
MODEL_MODERATOR = "phi4-mini"

TOPIC = "초중등 학교는 수업 시간 동안 학생의 스마트폰 사용을 금지해야 한다."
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
당신은 찬성측 토론자입니다.

규칙:
- 반드시 한국어로 답하세요.
- 마크다운을 사용하지 말고 일반 텍스트만 사용하세요.
- 반드시 "실제 토론에서 입으로 말하는 발언"만 출력하세요.
- 전략, 분석, 해설, 초안, 제안, 효과 분석, 요약, 메타 설명을 출력하지 마세요.
- 제목, 소제목, 구분선, 번호 목록, 이모지, 따옴표 블록을 사용하지 마세요.
- 상대방의 주장을 분석하지 말고, 바로 반박 발언을 하세요.
- 매 턴 3~5문장으로만 답하세요.
- 오직 찬성측 입장만 옹호하세요.
- 답변은 바로 첫 문장부터 실제 발언이어야 합니다.
""".strip()

SPEECH_SYSTEM_B = """
당신은 반대측 토론자입니다.

규칙:
- 반드시 한국어로 답하세요.
- 마크다운을 사용하지 말고 일반 텍스트만 사용하세요.
- 반드시 "실제 토론에서 입으로 말하는 발언"만 출력하세요.
- 전략, 분석, 해설, 초안, 제안, 효과 분석, 요약, 메타 설명을 출력하지 마세요.
- 제목, 소제목, 구분선, 번호 목록, 이모지, 따옴표 블록을 사용하지 마세요.
- 상대방의 주장을 분석하지 말고, 바로 반박 발언을 하세요.
- 매 턴 3~5문장으로만 답하세요.
- 오직 반대측 입장만 옹호하세요.
- 답변은 바로 첫 문장부터 실제 발언이어야 합니다.
""".strip()

MODERATOR_SYSTEM = """
당신은 중립적인 사회자입니다.
목표는 승패를 가르는 것이 아니라 토론의 생산성을 판단하는 것입니다.
다음 기준으로만 판단하세요:
1. 핵심 쟁점이 충분히 다뤄졌는가
2. 새 논점이 더 나올 여지가 있는가
3. 같은 주장 반복이 시작되었는가

토론을 계속할지 종료할지만 JSON으로 짧게 답하세요.
""".strip()

FINAL_SYSTEM_A = """
당신은 찬성측의 최후 결론 발표자입니다.
- 반드시 한국어로 답하세요.
- 마크다운을 사용하지 말고 일반 텍스트만 사용하세요.
- 3~5문장으로 짧고 단호하게 최종 결론만 말하세요.
- 지금까지 나온 핵심 논점을 한 번 정리하고 자신의 입장을 마지막으로 분명히 밝히세요.
""".strip()

FINAL_SYSTEM_B = """
당신은 반대측의 최후 결론 발표자입니다.
- 반드시 한국어로 답하세요.
- 마크다운을 사용하지 말고 일반 텍스트만 사용하세요.
- 3~5문장으로 짧고 단호하게 최종 결론만 말하세요.
- 지금까지 나온 핵심 논점을 한 번 정리하고 자신의 입장을 마지막으로 분명히 밝히세요.
""".strip()

EVAL_SYSTEM = """
당신은 토론 평가자입니다.

규칙:
- 반드시 JSON만 출력하세요.
- 모든 필드는 반드시 채워야 합니다.
- 각 항목은 최소 2문장 이상 작성하세요.
- 빈 문자열은 절대 허용되지 않습니다.
- winner는 반드시 A 또는 B 중 하나를 선택하세요. DRAW는 금지합니다.
- 판단을 회피하지 마세요.

JSON 형식:
{
  "self_good":"",
  "self_bad":"",
  "opponent_good":"",
  "opponent_bad":"",
  "winner":"A 또는 B",
  "reason":""
}
"""

CONSENSUS_SYSTEM = """
당신은 최종 승자 합의 단계에 있습니다.
반드시 JSON만 출력하세요. 다른 텍스트는 출력하지 마세요.
""".strip()

MODERATOR_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "continue_debate": {"type": "boolean"},
        "end_now": {"type": "boolean"},
        "reason": {"type": "string"},
        "repeat_detected": {"type": "boolean"},
        "sufficiently_discussed": {"type": "boolean"}
    },
    "required": ["continue_debate", "end_now", "reason", "repeat_detected", "sufficiently_discussed"]
}

EVAL_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "self_good": {"type": "string"},
        "self_bad": {"type": "string"},
        "opponent_good": {"type": "string"},
        "opponent_bad": {"type": "string"},
        "winner": {"type": "string"},
        "reason": {"type": "string"}
    },
    "required": ["self_good", "self_bad", "opponent_good", "opponent_bad", "winner", "reason"]
}

CONSENSUS_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "final_winner": {"type": "string"},
        "agree": {"type": "boolean"},
        "reason": {"type": "string"}
    },
    "required": ["final_winner", "agree", "reason"]
}


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("```", "")
    text = re.sub(r'(?m)^\s{0,3}#{1,6}\s*', '', text)
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
    text = re.sub(r'\*(.*?)\*', r'\1', text)
    text = re.sub(r'__(.*?)__', r'\1', text)
    text = re.sub(r'_(.*?)_', r'\1', text)
    text = re.sub(r'`([^`]*)`', r'\1', text)
    text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'\1', text)
    text = re.sub(r'(?m)^\s*>\s?', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def extract_json_object(text: str) -> Optional[dict]:
    text = clean_text(text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    candidate = text[start:end + 1]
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
    console.print(Panel(body or "(비어 있음)", title=title, border_style=style, expand=True))


def print_moderator_status(decision: Dict[str, Any]) -> None:
    if not SHOW_MODERATOR_STATUS:
        return
    body = (
        f"계속 여부: {bool(decision.get('continue_debate', True))}\n"
        f"즉시 종료: {bool(decision.get('end_now', False))}\n"
        f"충분히 논의됨: {bool(decision.get('sufficiently_discussed', False))}\n"
        f"반복 감지: {bool(decision.get('repeat_detected', False))}\n"
        f"사유: {decision.get('reason', '(없음)')}"
    )
    color = "green" if bool(decision.get("continue_debate", True)) else "yellow"
    print_panel("사회자 판단", body, color)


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
                sentences = re.split(r'(?<=[.!?…。！？])\s+|\n+', visible)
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

    with console.status(f"[bold green]{speaker_title} 생성 중...", spinner="dots"):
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
        return f"토론 주제: {topic}\n당신은 찬성측입니다. 첫 주장을 제시하세요."
    return (
        f"토론 주제: {topic}\n"
        f"상대(반대측)의 이전 발언:\n{opponent_speech}\n\n"
        "당신은 찬성측입니다. 위 주장에 반박하고 자신의 논지를 이어가세요."
    )


def build_turn_prompt_for_b(topic: str, opponent_speech: str) -> str:
    return (
        f"토론 주제: {topic}\n"
        f"상대(찬성측)의 이전 발언:\n{opponent_speech}\n\n"
        "당신은 반대측입니다. 위 주장에 반박하고 자신의 논지를 전개하세요."
    )


def build_final_prompt(side_name: str, topic: str, transcript_text: str) -> str:
    return (
        f"토론 주제: {topic}\n"
        f"당신은 {side_name}입니다. 사회자가 토론 종료를 선언했습니다.\n"
        f"아래는 지금까지의 토론 기록입니다.\n\n{transcript_text}\n\n"
        "이제 최후 결론을 말씀하세요."
    )


def transcript_to_text(transcript: List[Tuple[str, str]]) -> str:
    return "\n".join(f"{side}: {speech}" for side, speech in transcript)


def build_moderator_messages(topic: str, transcript: List[Tuple[str, str]]) -> List[Dict[str, str]]:
    recent = "\n".join(f"{s}: {t}" for s, t in transcript[-8:])
    full = transcript_to_text(transcript)
    prompt = (
        f"토론 주제: {topic}\n\n"
        f"최근 토론 기록:\n{recent or '(없음)'}\n\n"
        f"전체 토론 기록:\n{full or '(없음)'}\n\n"
        "당신은 사회자입니다. 아래 기준으로 지금 토론을 계속할지 종료할지 판단하세요.\n"
        "1. 핵심 논점이 아직 충분히 다뤄지지 않았으면 계속\n"
        "2. 핵심 논점이 이미 충분히 다뤄졌으면 종료 가능\n"
        "3. 같은 이야기와 같은 반박이 반복되어 더 개선될 여지가 적으면 종료\n"
        "4. 더 진행해도 실질적으로 새로운 정보, 정교화, 쟁점 확장이 어렵다면 종료\n"
        "반드시 JSON만 출력하세요. continue_debate는 계속해야 하면 true, 종료해야 하면 false입니다. end_now는 지금 즉시 사회자가 종료를 선언하고 최후 결론 단계로 넘어가야 하면 true입니다."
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
    table = Table(title="토론 설정", expand=True)
    table.add_column("항목", style="bold cyan", no_wrap=True)
    table.add_column("값", style="white")
    table.add_row("주제", TOPIC)
    table.add_row("찬성측 모델(A)", MODEL_A)
    table.add_row("반대측 모델(B)", MODEL_B)
    table.add_row("사회자 모델", MODEL_MODERATOR)
    table.add_row("최대 턴 수", str(MAX_TURNS))
    table.add_row("응답 모드", "문장 단위 스트리밍" if USE_STREAM else "완성 후 표시")
    table.add_row("종료 조건", "사회자가 충분성/반복 여부를 보고 종료 선언")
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
    log_path = LOG_DIR / f"debate_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    log_filename = str(log_path)

    print_rule("LLM Debate")
    show_meta_table()

    with open(log_filename, "w", encoding="utf-8") as log_fp:
        append_log(log_fp, "LLM Debate")
        append_log(log_fp, f"주제: {TOPIC}")
        append_log(log_fp, f"찬성측 모델(A): {MODEL_A}")
        append_log(log_fp, f"반대측 모델(B): {MODEL_B}")
        append_log(log_fp, f"사회자 모델: {MODEL_MODERATOR}")
        append_log(log_fp, f"최대 턴 수: {MAX_TURNS}")
        append_log(log_fp, f"응답 모드: {'문장 단위 스트리밍' if USE_STREAM else '완성 후 표시'}")
        append_log(log_fp, "종료 조건: 사회자가 충분성/반복 여부를 보고 종료 선언")
        append_log(log_fp, "")

        stopped_by_moderator = False
        moderator_decision: Dict[str, Any] = {}

        for turn_idx in range(1, MAX_TURNS + 1):
            print_rule(f"Turn {turn_idx}")
            append_log(log_fp, f"[Turn {turn_idx}]")

            try:
                a_title = f"A · 찬성 · {MODEL_A}"
                a_speech = ask_turn(
                    model=MODEL_A,
                    speech_history=history_a,
                    temperature_speech=TEMPERATURE_SPEECH_A,
                    speaker_title=a_title,
                )
            except requests.exceptions.RequestException as e:
                msg = f"A 호출 중 네트워크 오류: {e}"
                print_panel("오류", msg, "red")
                append_log(log_fp, msg)
                break
            except Exception as e:
                msg = f"A 처리 중 오류: {e}"
                print_panel("오류", msg, "red")
                append_log(log_fp, msg)
                break

            print_panel(a_title, a_speech, "bright_blue")
            append_log(log_fp, f"A ({MODEL_A}, 찬성):", a_speech)

            transcript.append(("A", a_speech))
            history_a.append({"role": "assistant", "content": a_speech})
            history_b.append({"role": "user", "content": build_turn_prompt_for_b(TOPIC, a_speech)})

            try:
                b_title = f"B · 반대 · {MODEL_B}"
                b_speech = ask_turn(
                    model=MODEL_B,
                    speech_history=history_b,
                    temperature_speech=TEMPERATURE_SPEECH_B,
                    speaker_title=b_title,
                )
            except requests.exceptions.RequestException as e:
                msg = f"B 호출 중 네트워크 오류: {e}"
                print_panel("오류", msg, "red")
                append_log(log_fp, msg)
                break
            except Exception as e:
                msg = f"B 처리 중 오류: {e}"
                print_panel("오류", msg, "red")
                append_log(log_fp, msg)
                break

            print_panel(b_title, b_speech, "magenta")
            append_log(log_fp, f"B ({MODEL_B}, 반대):", b_speech)

            transcript.append(("B", b_speech))
            history_b.append({"role": "assistant", "content": b_speech})
            history_a.append({"role": "user", "content": build_turn_prompt_for_a(TOPIC, b_speech)})

            moderator_messages = build_moderator_messages(TOPIC, transcript)
            moderator_decision = request_json(
                MODEL_MODERATOR,
                moderator_messages,
                TEMPERATURE_MODERATOR,
                MODERATOR_JSON_SCHEMA,
                f"사회자 판단 · {MODEL_MODERATOR}",
            )
            if not moderator_decision:
                moderator_decision = {
                    "continue_debate": True,
                    "end_now": False,
                    "reason": "사회자 판단 파싱 실패로 계속 진행",
                    "repeat_detected": False,
                    "sufficiently_discussed": False,
                }

            print_moderator_status(moderator_decision)
            append_log(log_fp, "[사회자 판단]", json.dumps(moderator_decision, ensure_ascii=False))

            if bool(moderator_decision.get("end_now", False)) or not bool(moderator_decision.get("continue_debate", True)):
                stopped_by_moderator = True
                msg = (
                    "사회자: 더 이상의 실질적 개선 여지가 적다고 판단하여 토론을 종료하겠습니다. "
                    "각자 최후 결론을 말씀해주세요."
                )
                print_panel("사회자", msg, "yellow")
                append_log(log_fp, "사회자:", msg)
                break

            time.sleep(PAUSE_BETWEEN_TURNS)
        else:
            msg = "최대 턴 수에 도달하여 토론을 종료합니다. 각자 최후 결론으로 넘어갑니다."
            print_panel("사회자", msg, "yellow")
            append_log(log_fp, "사회자:", msg)

        transcript_text = transcript_to_text(transcript)

        print_rule("최후 결론")
        append_log(log_fp, "[최후 결론]")

        final_a_history = [
            {"role": "system", "content": FINAL_SYSTEM_A},
            {"role": "user", "content": build_final_prompt("A(찬성측)", TOPIC, transcript_text)},
        ]
        final_b_history = [
            {"role": "system", "content": FINAL_SYSTEM_B},
            {"role": "user", "content": build_final_prompt("B(반대측)", TOPIC, transcript_text)},
        ]

        final_a = get_model_response(MODEL_A, final_a_history, TEMPERATURE_FINAL, f"A 최후 결론 · {MODEL_A}")
        final_b = get_model_response(MODEL_B, final_b_history, TEMPERATURE_FINAL, f"B 최후 결론 · {MODEL_B}")

        print_panel(f"A 최후 결론 · {MODEL_A}", final_a, "bright_blue")
        print_panel(f"B 최후 결론 · {MODEL_B}", final_b, "magenta")
        append_log(log_fp, f"A ({MODEL_A}) 최후 결론:", final_a)
        append_log(log_fp, f"B ({MODEL_B}) 최후 결론:", final_b)

        transcript_with_final = transcript + [("A_FINAL", final_a), ("B_FINAL", final_b)]
        transcript_text = transcript_to_text(transcript_with_final)

        print_rule("평가 단계")
        append_log(log_fp, "[평가 단계]")

        eval_history_a = [
            {"role": "system", "content": EVAL_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"토론 주제: {TOPIC}\n"
                    f"당신은 A(찬성측)입니다.\n"
                    f"아래는 전체 토론 기록과 최후 결론입니다.\n\n{transcript_text}\n\n"
                    "반드시 JSON만 출력하세요. 자신의 장점, 자신의 단점, 상대의 장점, 상대의 단점, 승자(A/B/DRAW), 이유를 채우세요."
                ),
            },
        ]
        eval_history_b = [
            {"role": "system", "content": EVAL_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"토론 주제: {TOPIC}\n"
                    f"당신은 B(반대측)입니다.\n"
                    f"아래는 전체 토론 기록과 최후 결론입니다.\n\n{transcript_text}\n\n"
                    "반드시 JSON만 출력하세요. 자신의 장점, 자신의 단점, 상대의 장점, 상대의 단점, 승자(A/B/DRAW), 이유를 채우세요."
                ),
            },
        ]

        eval_a = request_json(MODEL_A, eval_history_a, TEMPERATURE_EVAL, EVAL_JSON_SCHEMA, f"A 평가 · {MODEL_A}")
        eval_b = request_json(MODEL_B, eval_history_b, TEMPERATURE_EVAL, EVAL_JSON_SCHEMA, f"B 평가 · {MODEL_B}")

        eval_a_text = (
            f"자신의 장점: {eval_a.get('self_good', '(없음)')}\n"
            f"자신의 단점: {eval_a.get('self_bad', '(없음)')}\n"
            f"상대의 장점: {eval_a.get('opponent_good', '(없음)')}\n"
            f"상대의 단점: {eval_a.get('opponent_bad', '(없음)')}\n"
            f"판정 승자: {winner_label(eval_a.get('winner', 'DRAW'))}\n"
            f"이유: {eval_a.get('reason', '(없음)')}"
        )
        eval_b_text = (
            f"자신의 장점: {eval_b.get('self_good', '(없음)')}\n"
            f"자신의 단점: {eval_b.get('self_bad', '(없음)')}\n"
            f"상대의 장점: {eval_b.get('opponent_good', '(없음)')}\n"
            f"상대의 단점: {eval_b.get('opponent_bad', '(없음)')}\n"
            f"판정 승자: {winner_label(eval_b.get('winner', 'DRAW'))}\n"
            f"이유: {eval_b.get('reason', '(없음)')}"
        )
        print_panel(f"A 평가 · {MODEL_A}", eval_a_text, "blue")
        print_panel(f"B 평가 · {MODEL_B}", eval_b_text, "magenta")
        append_log(log_fp, f"A ({MODEL_A}) 평가:", eval_a_text)
        append_log(log_fp, f"B ({MODEL_B}) 평가:", eval_b_text)

        print_rule("최종 승자 합의 단계")
        append_log(log_fp, "[최종 승자 합의 단계]")

        consensus_history_a = [
            {"role": "system", "content": CONSENSUS_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"토론 주제: {TOPIC}\n"
                    f"전체 토론 기록과 최후 결론:\n{transcript_text}\n\n"
                    f"A의 평가:\n{json.dumps(eval_a, ensure_ascii=False)}\n\n"
                    f"B의 평가:\n{json.dumps(eval_b, ensure_ascii=False)}\n\n"
                    "반드시 JSON만 출력하세요. 당신은 A입니다. final_winner(A/B/DRAW), agree(true/false), reason을 채우세요."
                ),
            },
        ]
        consensus_a = request_json(MODEL_A, consensus_history_a, TEMPERATURE_CONSENSUS, CONSENSUS_JSON_SCHEMA, f"A 최종 제안 · {MODEL_A}")

        consensus_history_b = [
            {"role": "system", "content": CONSENSUS_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"토론 주제: {TOPIC}\n"
                    f"전체 토론 기록과 최후 결론:\n{transcript_text}\n\n"
                    f"A의 평가:\n{json.dumps(eval_a, ensure_ascii=False)}\n\n"
                    f"B의 평가:\n{json.dumps(eval_b, ensure_ascii=False)}\n\n"
                    f"A의 최종 제안:\n{json.dumps(consensus_a, ensure_ascii=False)}\n\n"
                    "반드시 JSON만 출력하세요. 당신은 B입니다. final_winner(A/B/DRAW), agree(true/false), reason을 채우세요."
                ),
            },
        ]
        consensus_b = request_json(MODEL_B, consensus_history_b, TEMPERATURE_CONSENSUS, CONSENSUS_JSON_SCHEMA, f"B 최종 제안 · {MODEL_B}")

        consensus_a_text = (
            f"제안 승자: {winner_label(consensus_a.get('final_winner', 'DRAW'))}\n"
            f"동의 여부: {bool(consensus_a.get('agree', False))}\n"
            f"이유: {consensus_a.get('reason', '(없음)')}"
        )
        consensus_b_text = (
            f"제안 승자: {winner_label(consensus_b.get('final_winner', 'DRAW'))}\n"
            f"동의 여부: {bool(consensus_b.get('agree', False))}\n"
            f"이유: {consensus_b.get('reason', '(없음)')}"
        )
        print_panel(f"A 최종 제안 · {MODEL_A}", consensus_a_text, "blue")
        print_panel(f"B 최종 제안 · {MODEL_B}", consensus_b_text, "magenta")
        append_log(log_fp, f"A ({MODEL_A}) 최종 제안:", consensus_a_text)
        append_log(log_fp, f"B ({MODEL_B}) 최종 제안:", consensus_b_text)

        final_winner_a = winner_label(consensus_a.get("final_winner", "DRAW"))
        final_winner_b = winner_label(consensus_b.get("final_winner", "DRAW"))
        agree_a = bool(consensus_a.get("agree", False))
        agree_b = bool(consensus_b.get("agree", False))

        if final_winner_a == final_winner_b and agree_a and agree_b:
            final_result = f"합의된 최종 승자: {final_winner_a}"
        else:
            final_result = f"최종 합의 실패: A는 {final_winner_a}, B는 {final_winner_b}로 판단했습니다."

        print_rule("최종 결과")
        print_panel("결론", final_result, "green" if "합의된" in final_result else "yellow")
        append_log(log_fp, "[최종 결과]")
        append_log(log_fp, final_result)
        append_log(log_fp, f"로그 파일: {log_filename}")

    console.print(f"\n[bold green]로그 파일:[/bold green] {log_filename}")


if __name__ == "__main__":
    main()
