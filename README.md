# Local LLM Debate Pipeline

This local Python experiment uses Ollama to run a debate between two model roles and a moderator. It produces a timestamped transcript and supports Korean and English. Run it from a terminal with the models installed locally.

- `debate.py`: Korean version
- `debate_en.py`: English version

Both scripts run the same debate flow:

1. Pro side argument generation
2. Con side rebuttal generation
3. Moderator decision on whether to continue
4. Final closing statements
5. Self and opponent evaluation
6. Final winner consensus

The example below is from a one-round run with a single local model playing all three roles.

![Terminal output from a local Ollama debate, showing the model settings and opening argument](docs/images/local-debate.png)

## Requirements

- Python 3.10 or newer is recommended
- [Ollama](https://ollama.com/) installed locally
- The required models pulled in advance
- A local machine with enough CPU/GPU resources for the models you choose

This project calls models through a local Ollama server, so the models must already exist on your machine before you run the scripts.

Generation speed depends heavily on your local hardware, especially your GPU, VRAM, model size, and whether Ollama falls back to CPU execution. On weaker local GPUs, large models can respond much more slowly.

## Python dependencies

Install the Python packages used by the scripts:

```bash
pip install requests rich
```

## Ollama setup

Start Ollama if it is not already running:

```bash
ollama serve
```

Pull the default models used in the scripts:

```bash
ollama pull gemma4
ollama pull aya
ollama pull phi4-mini
```

If you change the model names in the script, you must also pull those models locally first.

You can verify your local models with:

```bash
ollama list
```

## Files

- `debate.py` uses Korean prompts, Korean interface text, and a Korean default topic.
- `debate_en.py` uses English prompts, English interface text, and an English default topic.

Both scripts write a timestamped log file into the `logs/` directory.

- Korean script log format: `logs/debate_log_YYYYMMDD_HHMMSS.txt`
- English script log format: `logs/debate_log_en_YYYYMMDD_HHMMSS.txt`

## Configuration

Open either script and edit the configuration block near the top:

```python
MODEL_A = "gemma4"
MODEL_B = "aya"
MODEL_MODERATOR = "phi4-mini"

TOPIC = "..."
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
```

Meaning of the main options:

- `MODEL_A`: model used for side A
- `MODEL_B`: model used for side B
- `MODEL_MODERATOR`: model used for moderation decisions
- `TOPIC`: debate topic
- `MAX_TURNS`: maximum number of debate rounds before forced termination
- `REQUEST_TIMEOUT`: Ollama request timeout in seconds
- `USE_STREAM`: stream sentence-by-sentence output when `True`
- `SHOW_MODERATOR_STATUS`: show the moderator JSON summary in the terminal

## How to run

Run the Korean version:

```bash
python debate.py
```

Run the English version:

```bash
python debate_en.py
```

## Runtime behavior

During execution, the script:

- prints debate settings in the terminal
- alternates between side A and side B
- asks the moderator whether to continue after each full round
- stops when the moderator decides discussion is sufficient or repetitive
- falls back to the maximum turn limit if needed
- asks both sides for final statements
- asks both sides to evaluate the debate
- asks both sides to propose and agree on a final winner
- writes the full session to a log file

## Notes

- The scripts call `http://localhost:11434/api/chat`, so Ollama must be running locally.
- If a model has not been pulled yet, the request will fail.
- If your GPU is slow, has limited VRAM, or the selected model is large, response generation can take noticeably longer.
- If Ollama uses CPU instead of GPU, the debate can become very slow.
- Model output quality and JSON reliability vary by model.

## Common issues

`Connection refused` or similar network errors:

- Ollama is probably not running.
- Start it with `ollama serve`.

Model not found:

- Pull the missing model with `ollama pull <model-name>`.
- Make sure the script uses the exact same model name shown by `ollama list`.

Very slow responses:

- Use smaller models.
- Reduce `MAX_TURNS`.
- Confirm Ollama is using your GPU properly.
- Expect local hardware performance to be the main bottleneck.

## Suggested workflow

1. Install Ollama.
2. Pull the models you want to use.
3. Install Python dependencies.
4. Edit the topic and model names if needed.
5. Run either `debate.py` or `debate_en.py`.
6. Review the generated log file in `logs/` after the run finishes.
