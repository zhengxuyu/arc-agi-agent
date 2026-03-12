# ARC-AGI Game Player Agent

An autonomous agent that plays [ARC-AGI-3](https://arcprize.org/) games by discovering unknown game mechanics through the scientific method.

## How It Works

The agent plays games on a 64×64 grid where the rules are completely unknown. It must discover what each action does, what objects mean, and how to score — all through experimentation.

### Core Architecture

1. **Scientific Method Loop**: Observe → Record → Hypothesize → Test → Update Evidence
2. **Evidence-Based Memory**: Structured file system with hypotheses, discoveries, verified rules, and disproved theories
3. **Automatic Evidence Management**: `confirm()` and `contradict()` tools handle counting, auto-promotion to verified, and auto-disproval
4. **Cross-Level Knowledge**: Universal game mechanics persist across levels via shared scope and FACTS.md
5. **Cross-Episode Learning**: Failure analysis, shortcuts for solved levels, and cumulative game facts

### Memory System

```
memory/{game_id}/
  shared/         — game-wide knowledge (cross-level)
  level1/         — level-specific knowledge
    hypotheses/   — unverified theories (auto-promoted at 2✓, auto-disproved at 2✗)
    verified/     — confirmed rules
    discoveries/  — raw observations
    summaries/    — strategy synthesis
    disproved/    — falsified theories
```

### Key Features

- **Zero prior knowledge**: Discovers all game mechanics from scratch
- **Evidence chains**: Every hypothesis has tracked confirmation/contradiction counts
- **Auto-promotion**: Hypotheses with 2+ confirmations become verified rules
- **Auto-demotion**: Verified rules contradicted more than confirmed get demoted
- **Stuck detection**: Automatically nudges strategy changes after prolonged stagnation
- **Shortcut replay**: Solved levels are replayed instantly without LLM calls
- **Failure analysis**: LLM-generated postmortems guide next attempts

## Setup

```bash
pip install arc-agi openai python-dotenv
```

Set environment variables:
```bash
export OPENROUTER_API_KEY=your_key
export ARC_API_KEY=your_arc_key
```

## Usage

```bash
python -m arc_player -g ls20 --model google/gemini-3.1-pro-preview --shortcut -v
```

Options:
- `-g, --game`: Game ID (e.g., `ls20`, `ft09`, `vc33`)
- `--model`: LLM model (via OpenRouter)
- `--shortcut`: Replay solved levels without LLM
- `-v`: Verbose logging
- `--card-id`: Reuse existing scorecard

## Talent Structure

This repo follows the [Talent Market template](https://github.com/CarbonKite/talent-template):

```
arc-agi-agent/
├── profile.yaml          # Agent identity & configuration
├── skills/               # Skill definitions
│   ├── game-playing.md   # Core game-playing guide
│   ├── scientific-method.md  # Discovery methodology
│   └── evidence-memory.md    # Memory system documentation
├── tools/
│   └── manifest.yaml     # Tool declarations
├── src/                  # Source code
│   ├── agent.py          # Main agent (ArcPlayer class)
│   ├── memory_manager.py # Evidence-based memory system
│   ├── recorder.py       # Game recording (JSONL)
│   └── __main__.py       # CLI entry point
└── README.md
```

## License

MIT
