"""ARC Game Player Agent with structured file-based memory.

Lean agent: 1 LLM call per game action, memory tools processed inline.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from openai import OpenAI as OpenAIClient
import openai

from arcengine import GameAction, GameState

from .memory_manager import MemoryManager

logger = logging.getLogger(__name__)

GAME_ACTIONS = {f"ACTION{i}" for i in range(1, 7)}
API_RETRIES = 3
MESSAGE_WINDOW = 30
MAX_TOOL_ROUNDS = 4  # Max LLM calls per step before forcing action
MAX_CONSECUTIVE_FAILURES = 3  # After this many step-level failures, force a random action
STUCK_THRESHOLD = 20  # Steps without score change before hypothesis nudge
HYPOTHESIS_INTERVAL = 10  # Re-nudge every N steps while stuck


def _compact_grid(grid: list[list[int]]) -> str:
    """Compress a 2D grid into sparse representation."""
    if not grid or not grid[0]:
        return "(empty)"
    rows, cols = len(grid), len(grid[0])
    counter: Counter[int] = Counter()
    for row in grid:
        counter.update(row)
    bg = counter.most_common(1)[0][0]

    color_cells: dict[int, list[tuple[int, int]]] = {}
    for r, row in enumerate(grid):
        for c, val in enumerate(row):
            if val != bg:
                color_cells.setdefault(val, []).append((r, c))

    lines = [f"{rows}x{cols}, bg=color {bg}"]
    if not color_cells:
        return lines[0] + " (all background)"
    for color in sorted(color_cells):
        cells = color_cells[color]
        if len(cells) > 50:
            rs = [r for r, c in cells]
            cs = [c for r, c in cells]
            lines.append(f"c{color}: {len(cells)} cells, rows {min(rs)}-{max(rs)}, cols {min(cs)}-{max(cs)}")
        else:
            coords = ", ".join(f"({r},{c})" for r, c in cells)
            lines.append(f"c{color}: {coords}")
    return "\n".join(lines)


def _grid_diff(prev: list[list[int]], curr: list[list[int]], exclude_border: int = 4) -> str:
    """Show cells that changed between two grids, excluding border/timer rows."""
    changes = []
    rows, cols = len(prev), len(prev[0]) if prev else 0
    r_lo, r_hi = exclude_border, rows - exclude_border
    c_lo, c_hi = exclude_border, cols - exclude_border
    for r in range(r_lo, r_hi):
        for c in range(c_lo, c_hi):
            pv, cv = prev[r][c], curr[r][c]
            if pv != cv:
                changes.append(f"({r},{c}):{pv}→{cv}")
    if not changes:
        return "No change (only border/timer changed)."
    if len(changes) > 60:
        return f"{len(changes)} cells changed. First 30: " + ", ".join(changes[:30])
    return f"{len(changes)} changed: " + ", ".join(changes)


class ArcPlayer:
    """ARC game agent with structured file memory."""

    def __init__(
        self,
        game_id: str,
        arc_env: Any,
        arcade: Any,
        model: str = "",
        scorecard_id: str = "",
        shortcut: bool = False,
    ):
        self.game_id = game_id
        self.arc_env = arc_env
        self.arcade = arcade
        self.model = model or os.getenv("ARC_AGI_MODEL", "google/gemini-3.1-pro-preview")
        self.scorecard_id = scorecard_id

        # Memory (level-aware)
        self.memory = MemoryManager(game_id, base_dir=Path(__file__).parent / "memory", level=1)

        # Game state
        self.frames: list[Any] = []
        self.messages: list[dict[str, Any]] = []
        self.step_count = 0
        self.retry_count = 0
        self.current_steps: list[dict[str, Any]] = []
        self.current_level = 1  # Track current level for shortcuts
        self._last_score_step = 0  # Step when score last changed (for stuck detection)

        # Periodic meta-summary
        self._last_meta_summary_step = 0

        # Score review gate (enables promote_to_shared tool)
        self._in_score_review = False

        # Load skills (universal + per-game per-level)
        self._skill_base_dir = Path(__file__).parent / "skills" / "arc-game-playing"
        self._load_skill()

        # LLM client
        api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY", "")
        base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        self._client = OpenAIClient(api_key=api_key, base_url=base_url, timeout=120)

        # Shortcuts: replay solved levels without LLM
        self._shortcut_enabled = shortcut
        self._shortcut_file = Path(__file__).parent / "memory" / game_id / "shortcuts.json"
        self._shortcuts: dict[str, list[str]] = self._load_shortcuts()

        # Recording
        from arc.recorder import Recorder
        self.recorder = Recorder(prefix=f"{game_id}.arc-player.{self.model.replace('/', '-')}")
        logger.info("Recording to %s", self.recorder.filename)

        # Stats
        self.total_tokens = 0
        self.llm_calls = 0

    # ── Shortcuts ─────────────────────────────────────────────────────

    def _load_shortcuts(self) -> dict[str, list[str]]:
        """Load saved winning action sequences per level."""
        try:
            if self._shortcut_file.is_file():
                data = json.loads(self._shortcut_file.read_text(encoding="utf-8"))
                logger.info("Shortcuts loaded: %d levels solved", len(data))
                return data
        except Exception as e:
            logger.warning("Failed to load shortcuts: %s", e)
        return {}

    def _save_shortcut(self, level: int, actions: list[str]) -> None:
        """Save winning action sequence (only if shorter than existing)."""
        existing = self._shortcuts.get(str(level))
        if existing and len(existing) <= len(actions):
            return
        self._shortcuts[str(level)] = actions
        try:
            self._shortcut_file.parent.mkdir(parents=True, exist_ok=True)
            self._shortcut_file.write_text(
                json.dumps(self._shortcuts, indent=2), encoding="utf-8",
            )
            logger.info("Shortcut saved: level %d → %d actions", level, len(actions))
        except Exception as e:
            logger.warning("Failed to save shortcut: %s", e)

    def _replay_shortcut(self, level: int) -> bool:
        """Replay saved winning path. Returns True if level completed."""
        actions = self._shortcuts.get(str(level))
        if not actions:
            return False
        logger.info("SHORTCUT: replaying %d actions for level %d", len(actions), level)
        for i, action_name in enumerate(actions):
            frame = self.frames[-1]
            if frame.state is GameState.WIN:
                return True
            if frame.state is GameState.GAME_OVER:
                logger.warning("SHORTCUT: game_over during replay at step %d", i)
                return False
            self._execute_game_action(action_name, record=True)
            curr_score = self.frames[-1].levels_completed if self.frames else 0
            if curr_score > level - 1:
                logger.info("SHORTCUT: level %d completed at step %d/%d", level, i + 1, len(actions))
                return True
        logger.warning("SHORTCUT: replay failed for level %d after %d actions", level, len(actions))
        return False

    # ── Main Loop ─────────────────────────────────────────────────────

    def main(self) -> None:
        max_retries = int(os.getenv("ARC_MAX_RETRIES", "5"))
        logger.info("Starting ARC player for game %s (model: %s)", self.game_id, self.model)

        for attempt in range(max_retries):
            self.retry_count = attempt
            result = self._play_episode()

            if result == "win":
                logger.info("Game won after %d attempts!", attempt + 1)
                self._generate_live_video()
                break
            elif result in ("game_over", "max_actions"):
                logger.info("Episode ended: %s (attempt %d/%d)", result, attempt + 1, max_retries)
                self._generate_live_video()
                self._save_postmortem(result)
                self._force_failure_analysis(result)
                self._update_game_facts()
                self._reset_state()
            else:
                logger.info("Episode ended: %s", result)
                break

        self._log_stats()

    def _play_episode(self) -> str:
        """Play one full episode."""
        # Reset game
        frame = self._do_reset()
        if not frame:
            return "error"

        self.frames = [frame]
        self.current_steps = []
        self.step_count = 0
        score_at_start = frame.levels_completed
        self.current_level = score_at_start + 1
        level_start_step = 0  # Track where current level started (for shortcut saving)

        # Replay shortcuts for already-solved levels
        if self._shortcut_enabled:
            level = score_at_start + 1
            while str(level) in self._shortcuts:
                if not self._replay_shortcut(level):
                    logger.warning("Shortcut replay failed at level %d, switching to LLM", level)
                    break
                level += 1
                self.current_level = level
                self.memory.set_level(level)
                self._load_skill()  # Reload skill for new level
                self._last_score_step = self.step_count  # Reset stuck counter after shortcut
                level_start_step = self.step_count

            latest = self.frames[-1] if self.frames else None
            if latest and latest.state is GameState.WIN:
                return "win"

        # Seed conversation — the first observation will be delivered by _llm_step

        max_actions = int(os.getenv("ARC_MAX_ACTIONS", "300"))
        consecutive_failures = 0

        while True:
            latest = self.frames[-1]

            # Terminal checks
            if latest.state is GameState.WIN:
                return "win"
            if latest.state is GameState.GAME_OVER:
                return "game_over"
            if max_actions and self.step_count >= max_actions:
                return "max_actions"

            prev_score = latest.levels_completed

            # After too many consecutive failures, force a random game action
            if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                import random
                forced = random.choice(["ACTION1", "ACTION2", "ACTION3", "ACTION4"])
                logger.warning("Forcing random action %s after %d consecutive LLM failures", forced, consecutive_failures)
                self._execute_game_action(forced)
                # Add complete assistant→tool pair to message history
                forced_tc_id = f"forced_{self.step_count}"
                self.messages.append({
                    "role": "assistant",
                    "tool_calls": [{
                        "id": forced_tc_id,
                        "type": "function",
                        "function": {"name": forced, "arguments": "{}"},
                    }],
                })
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": forced_tc_id,
                    "content": "Forced action executed.",
                })
                consecutive_failures = 0
                continue

            # Build observation and get LLM decision
            obs = self._build_observation()
            took_action = self._llm_step(obs)

            # Turn off score review gate after the step that had the review message
            if self._in_score_review:
                self._in_score_review = False

            if took_action:
                consecutive_failures = 0
            else:
                consecutive_failures += 1
                logger.warning("LLM failed to produce game action (%d consecutive)", consecutive_failures)

            # Generate video every 5 steps
            if self.step_count > 0 and self.step_count % 5 == 0:
                self._generate_live_video()

            # Check for level completion → save shortcut + review + update memory level
            curr_score = self.frames[-1].levels_completed if self.frames else 0
            if curr_score > prev_score:
                # Extract action sequence for the completed level
                level_actions = [
                    s["action"] for s in self.current_steps[level_start_step:]
                ]
                self._save_shortcut(self.current_level, level_actions)
                self.current_level = curr_score + 1
                self.memory.set_level(self.current_level)
                self._load_skill()  # Reload skill for new level
                self._last_score_step = self.step_count  # Reset stuck counter
                level_start_step = len(self.current_steps)
                logger.info("Level up! Now on level %d", self.current_level)
                # Force agent to reflect on what caused the score
                self._force_score_review()

            # Trim messages to stay within window
            self._trim_messages()

    # ── LLM Step ──────────────────────────────────────────────────────

    def _llm_step(self, observation: str) -> bool:
        """Single step: push observation → call LLM → process tools.

        Returns True if a game action was executed.

        Gemini message protocol:
        - Each assistant tool_call gets exactly ONE tool response
        - Tool responses must immediately follow their assistant message
        - Observations are delivered via a synthetic "observe" assistant+tool pair
        """
        # Deliver observation as a user message.
        # This avoids Gemini's strict function_call→function_response pairing
        # issues. Each tool_call gets exactly one tool response (added during
        # processing), and observations are delivered cleanly as user messages.
        self.messages.append({
            "role": "user",
            "content": observation,
        })

        for round_idx in range(MAX_TOOL_ROUNDS):
            msg_count_before = len(self.messages)
            response = self._call_llm()
            if not response or not response.choices:
                if len(self.messages) > msg_count_before:
                    self.messages = self.messages[:msg_count_before]
                return False

            message = response.choices[0].message
            if not message.tool_calls:
                logger.warning("LLM returned no tool calls")
                return False

            # Add assistant message to history (strip thinking tokens)
            assistant_msg: dict[str, Any] = {"role": "assistant"}
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
                }
                for tc in message.tool_calls
            ]
            self.messages.append(assistant_msg)

            # Process ALL tool calls. Each gets exactly one tool response.
            game_action_taken = False

            for tc in message.tool_calls:
                name = tc.function.name
                args_str = tc.function.arguments or "{}"

                if name in GAME_ACTIONS:
                    ok = self._execute_game_action(name, args_str)
                    if ok:
                        game_action_taken = True
                        self.messages.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": "Action executed successfully.",
                        })
                    else:
                        self.messages.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": f"ERROR: {name} failed (server error). Try a different action.",
                        })
                else:
                    logger.info("Non-game tool: %s(%s)", name, args_str[:80] if args_str else "")
                    result = self._handle_tool(name, args_str)
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    })

            if game_action_taken:
                return True

            steps_since_score = self.step_count - self._last_score_step
            is_stuck = steps_since_score >= STUCK_THRESHOLD

            # When stuck: force hypothesis on round 4 by REPLACING tool output
            if is_stuck and round_idx == 2 and self.messages and self.messages[-1]["role"] == "tool":
                logger.info("FORCING hypothesis prompt at round %d (stuck %d steps)", round_idx, steps_since_score)
                self.messages[-1]["content"] = (
                    "⛔ SYSTEM OVERRIDE — Your analysis is not making progress. "
                    f"You have been stuck for {steps_since_score} steps without scoring.\n\n"
                    "You MUST do ALL of the following in your NEXT response:\n"
                    "1. Call `list_memory(folder='hypotheses')` to see your current hypotheses.\n"
                    "2. Call `contradict(filename='...', observation='...')` "
                    "for any hypothesis that your recent observations have CONTRADICTED.\n"
                    "3. Call `write_memory(folder='hypotheses', filename='current_hypothesis.md', "
                    "content='...')` with a NEW hypothesis that is DIFFERENT from all previous ones. "
                    "Include: what you've tried, what failed, and what you'll try next.\n"
                    "4. Call a GAME ACTION (ACTION1-ACTION4) to test your NEW hypothesis.\n\n"
                    "Clean up wrong hypotheses and try something FUNDAMENTALLY different NOW."
                )

            # Nudge on last allowed round
            if round_idx == MAX_TOOL_ROUNDS - 1 and self.messages and self.messages[-1]["role"] == "tool":
                self.messages[-1]["content"] += (
                    "\n\n⚠️ You MUST call a game action NOW (ACTION1-ACTION6). "
                    "Save discoveries with write_memory, then MOVE."
                )

        return False

    # ── Tool Handling ─────────────────────────────────────────────────

    def _handle_tool(self, name: str, args_str: str) -> str:
        """Handle non-game-action tool calls."""
        try:
            args = json.loads(args_str) if args_str else {}
        except json.JSONDecodeError:
            return "Error: invalid JSON."

        if name == "list_memory":
            return self.memory.list_files(args.get("folder", ""), scope=args.get("scope"))
        elif name == "read_memory":
            return self.memory.read_file(args.get("folder", ""), args.get("filename", ""), scope=args.get("scope"))
        elif name == "write_memory":
            return self.memory.write_file(
                args.get("folder", ""),
                args.get("filename", ""),
                args.get("content", ""),
                scope=args.get("scope"),
            )
        elif name == "confirm":
            return self.memory.confirm(args.get("filename", ""), args.get("observation", ""), scope=args.get("scope"))
        elif name == "contradict":
            return self.memory.contradict(args.get("filename", ""), args.get("observation", ""), scope=args.get("scope"))
        elif name == "promote_to_shared":
            if not self._in_score_review:
                return (
                    "Error: promote_to_shared is only available during score/level-up review. "
                    "It will be enabled when you score and advance to a new level."
                )
            return self.memory.promote_to_shared(
                args.get("folder", ""),
                args.get("filename", ""),
                source_scope=args.get("source_scope"),
            )
        elif name == "update_skill":
            return self._handle_update_skill(args.get("content", ""))
        else:
            return f"Unknown tool: {name}. Valid: ACTION1-6, list/read/write_memory, confirm, contradict, promote_to_shared, update_skill."

    def _handle_update_skill(self, content: str) -> str:
        """Update the per-game per-level SKILL.md with evolved game knowledge."""
        if not content or len(content.strip()) < 20:
            return "Error: content too short. SKILL.md must contain meaningful guidance."

        # Write to per-game per-level path (not the universal file)
        level_dir = self._skill_base_dir / self.game_id / f"level{self.current_level}"
        level_dir.mkdir(parents=True, exist_ok=True)
        skill_path = level_dir / "SKILL.md"
        skill_path.write_text(content, encoding="utf-8")
        self._load_skill()  # Reload combined skill into system prompt
        logger.info("SKILL.md updated for %s/level%d (%d chars)", self.game_id, self.current_level, len(content))
        return f"SKILL.md updated for {self.game_id}/level{self.current_level} ({len(content)} chars). This will guide your future actions."

    # ── Game Actions ──────────────────────────────────────────────────

    def _do_reset(self) -> Optional[Any]:
        """Reset game and return first frame."""
        try:
            raw = self.arc_env.step(action=GameAction.RESET, data={}, reasoning={})
            return self._convert_frame(raw)
        except Exception as e:
            logger.error("Reset failed: %s", e)
            return None

    def _execute_game_action(self, name: str, args_str: str = "{}", record: bool = True) -> bool:
        """Execute a game action and record the step. Returns True if successful."""
        try:
            data = json.loads(args_str) if isinstance(args_str, str) and args_str else {}
        except json.JSONDecodeError:
            data = {}

        action = GameAction[name]

        prev_frame = self.frames[-1] if self.frames else None
        prev_score = prev_frame.levels_completed if prev_frame else 0

        try:
            raw = self.arc_env.step(action=action, data=data, reasoning={})
            frame = self._convert_frame(raw)
        except Exception as e:
            logger.error("Action %s failed: %s", name, e)
            return False

        if frame:
            self.frames.append(frame)
            self.step_count += 1

            curr_score = frame.levels_completed
            # Detect effect (exclude border/timer area)
            effect = "no_change"
            if prev_frame and prev_frame.frame and frame.frame:
                prev_grid = prev_frame.frame[0]
                curr_grid = frame.frame[0]
                inner_changed = False
                for r in range(4, 60):
                    for c in range(4, 60):
                        if prev_grid[r][c] != curr_grid[r][c]:
                            inner_changed = True
                            break
                    if inner_changed:
                        break
                effect = "moved" if inner_changed else "blocked"
            if curr_score > prev_score:
                effect = f"scored +{curr_score - prev_score}"

            self.current_steps.append({
                "action": name,
                "effect": effect,
                "score": curr_score,
                "step": self.step_count,
            })
            logger.info("Step %d: %s → %s (score=%d)", self.step_count, name, effect, curr_score)

            # Record to JSONL
            if record:
                try:
                    self.recorder.record({
                        "frame": frame.frame,
                        "action": name,
                        "score": curr_score,
                        "state": frame.state.name,
                        "step": self.step_count,
                        "effect": effect,
                    })
                except Exception as e:
                    logger.debug("Recording failed: %s", e)

            return True
        return False

    def _convert_frame(self, raw: Any) -> Optional[Any]:
        """Convert raw frame data to usable format."""
        if raw is None:
            return None
        from arcengine import FrameData
        return FrameData(
            game_id=raw.game_id,
            frame=[arr.tolist() for arr in raw.frame] if raw.frame is not None else [],
            state=raw.state,
            levels_completed=raw.levels_completed,
            win_levels=raw.win_levels,
            guid=raw.guid,
            full_reset=raw.full_reset,
            available_actions=raw.available_actions,
        )

    # ── Skill loading ────────────────────────────────────────────────

    def _load_skill(self) -> None:
        """Load universal skill + per-game per-level skill into self._skill."""
        parts = []

        # Universal skill (always loaded)
        universal = self._skill_base_dir / "SKILL.md"
        if universal.is_file():
            parts.append(universal.read_text(encoding="utf-8"))

        # Per-game per-level skill (loaded if exists)
        level_skill = self._skill_base_dir / self.game_id / f"level{self.current_level}" / "SKILL.md"
        if level_skill.is_file():
            parts.append(f"\n# Level {self.current_level} Specific Knowledge ({self.game_id})\n" +
                         level_skill.read_text(encoding="utf-8"))

        self._skill = "\n\n".join(parts) if parts else ""

    # ── Prompts ───────────────────────────────────────────────────────

    def _build_system_prompt(self) -> str:
        """System prompt: skill + game/level context + verified rules + strategy."""
        sections = [self._skill]

        # Game-wide facts (ALWAYS loaded, high priority)
        facts_path = self._skill_base_dir / self.game_id / "FACTS.md"
        if facts_path.is_file():
            facts_content = facts_path.read_text(encoding="utf-8").strip()
            if facts_content:
                sections.append(
                    "## Universal Game Knowledge (CRITICAL — these facts apply to ALL levels)\n" + facts_content
                )

        # Game and level context
        sections.append(
            f"# Context\n"
            f"Game: {self.game_id} | Level: {self.current_level} | Attempt: {self.retry_count + 1}\n\n"
            f"Memory scopes: `current` (this level), `shared` (game-wide, read-only — populated via promote_to_shared after scoring), `levelN` (other levels).\n\n"
            f"**CRITICAL — PERSIST ALL KNOWLEDGE**: Your message history is SHORT and will be compressed. "
            f"ANYTHING you learn MUST be saved to memory or skill files IMMEDIATELY. "
            f"If it's not in memory, it's LOST. Write discoveries, hypotheses, and strategies "
            f"to memory after EVERY significant observation. Don't rely on remembering — WRITE IT DOWN."
        )

        # Live memory snapshot — all folders, all counts, always up-to-date
        memory_snapshot = self.memory.get_memory_snapshot()
        if memory_snapshot:
            sections.append(f"# Memory Snapshot (live)\n{memory_snapshot}")

        # Retry context
        if self.retry_count > 0:
            sections.append(
                f"# Attempt {self.retry_count + 1}. Previous attempts failed — try DIFFERENT approach.\n"
                "Use `list_memory` with different scopes to review past findings from this and other levels."
            )

        return "\n\n".join(sections)

    def _build_observation(self) -> str:
        """Build observation from current game state."""
        latest = self.frames[-1] if self.frames else None
        if not latest:
            return "No frame data."

        sections = []

        # Score and state
        score = latest.levels_completed
        sections.append(f"Game: {self.game_id} | Level: {self.current_level} | Score: {score} | Step: {self.step_count}")

        # Level-up notice
        if self.current_steps and len(self.current_steps) >= 2:
            prev_score = self.current_steps[-2].get("score", 0)
            if score > prev_score:
                sections.append(f"LEVEL UP! Now on level {score + 1}. New layout, same mechanics.")

        # Grid (compact)
        if latest.frame:
            sections.append(f"Grid:\n{_compact_grid(latest.frame[0])}")

        # Grid diff
        if len(self.frames) >= 2 and self.frames[-2].frame and latest.frame:
            diff = _grid_diff(self.frames[-2].frame[0], latest.frame[0])
            last_action = self.current_steps[-1]["action"] if self.current_steps else "RESET"
            sections.append(f"After {last_action}: {diff}")

        # Recent action history (last 8)
        if self.current_steps:
            recent = self.current_steps[-8:]
            hist = " → ".join(f"{s['action']}({s['effect']})" for s in recent)
            sections.append(f"History: {hist}")

        # Immediate blocked feedback
        if self.current_steps and self.current_steps[-1]["effect"] == "blocked":
            last_act = self.current_steps[-1]["action"]
            sections.append(f"⚠️ {last_act} was BLOCKED — you hit a wall and didn't move. That direction is impassable from here. Try a different direction.")

        # Repeated blocked warning
        if len(self.current_steps) >= 3:
            last3 = [s["effect"] for s in self.current_steps[-3:]]
            if all(e in ("no_change", "blocked") for e in last3):
                sections.append("🚨 Last 3 actions ALL BLOCKED! You are stuck. Look at the grid carefully — which colors are walkable? Try a completely different direction.")

        # Periodic memory write reminder
        if self.step_count > 0 and self.step_count % 10 == 0:
            sections.append(
                "📝 MEMORY CHECK: Write key discoveries to memory! "
                "`write_memory(folder='discoveries', ...)` for facts, "
                "`write_memory(folder='hypotheses', ...)` for theories."
            )

        # POI awareness — highlight non-background, non-player objects the agent might want to investigate
        if latest.frame and self.step_count > 0 and self.step_count % 5 == 0:
            poi_info = self._detect_pois(latest.frame[0])
            if poi_info:
                sections.append(f"🔍 Points of Interest:\n{poi_info}")

        # Stuck detection → hypothesis nudge
        steps_since_score = self.step_count - self._last_score_step
        if steps_since_score >= STUCK_THRESHOLD and (steps_since_score - STUCK_THRESHOLD) % HYPOTHESIS_INTERVAL == 0:
            logger.info("HYPOTHESIS NUDGE triggered at step %d (stuck for %d steps)", self.step_count, steps_since_score)
            sections.append(
                f"🔬 HYPOTHESIS CHECK — {steps_since_score} steps without scoring. STOP and think:\n"
                "1. Review hypotheses: `list_memory(folder='hypotheses')`\n"
                "2. Disprove wrong ones with evidence + second_thought\n"
                "3. Form a NEW testable hypothesis and test it NOW\n"
                "If your approach isn't working, it's WRONG. Try something fundamentally different."
            )

        # Meta-summary trigger every 50 steps
        if self.step_count > 0 and self.step_count % 50 == 0 and self.step_count != self._last_meta_summary_step:
            self._last_meta_summary_step = self.step_count
            sections.append(
                "📊 META-SUMMARY TIME: You've played 50 steps. Synthesize your knowledge:\n"
                "Call `write_memory(folder='summaries', filename='strategy.md', content='...')` with:\n"
                "- What you KNOW works (verified rules)\n"
                "- What you've TRIED that failed\n"
                "- Your CURRENT best theory for how to score\n"
                "- Your NEXT plan of action"
            )

        # Predict-then-act
        sections.append(
            "Before acting, STATE YOUR PREDICTION: 'I expect [ACTION] will [effect] because [reason].' "
            "Then call the action. This tests your understanding."
        )
        return "\n".join(sections)

    def _detect_pois(self, grid: list[list[int]]) -> str:
        """Detect points of interest — non-background color clusters that may be interactive."""
        if not grid:
            return ""
        rows, cols = len(grid), len(grid[0])

        # Find background color
        color_count: Counter[int] = Counter()
        for r in range(4, rows - 4):
            for c in range(4, cols - 4):
                color_count[grid[r][c]] += 1
        if not color_count:
            return ""
        bg = color_count.most_common(1)[0][0]

        # Group non-bg colors with bounding boxes
        color_bounds: dict[int, list[int]] = {}  # color → [min_r, max_r, min_c, max_c, count]
        for r in range(4, rows - 4):
            for c in range(4, cols - 4):
                v = grid[r][c]
                if v != bg:
                    if v not in color_bounds:
                        color_bounds[v] = [r, r, c, c, 0]
                    b = color_bounds[v]
                    b[0] = min(b[0], r)
                    b[1] = max(b[1], r)
                    b[2] = min(b[2], c)
                    b[3] = max(b[3], c)
                    b[4] += 1

        if not color_bounds:
            return ""

        # Format: show each color cluster as a POI
        lines = []
        for color in sorted(color_bounds):
            b = color_bounds[color]
            min_r, max_r, min_c, max_c, count = b
            size = f"{max_r - min_r + 1}x{max_c - min_c + 1}"
            lines.append(f"- Color {color}: {count} cells, area ({min_r},{min_c})-({max_r},{max_c}) [{size}]")

        return "\n".join(lines[:15])  # Cap at 15 POIs

    def _force_score_review(self) -> None:
        """Force agent to record what caused a score increase. Called on level-up."""
        completed_level = self.current_level - 1

        # Build a summary of what happened in the last ~15 steps before scoring
        recent = self.current_steps[-15:] if self.current_steps else []
        action_log = "\n".join(
            f"Step {s['step']}: {s['action']} → {s['effect']}" for s in recent
        )

        review_content = (
            f"---\n"
            f"name: \"Level {completed_level} win sequence\"\n"
            f"description: \"Actions that led to scoring on level {completed_level}\"\n"
            f"---\n\n"
            f"# How I scored on level {completed_level}\n\n"
            f"## Action sequence (last 15 steps before scoring):\n{action_log}\n\n"
            f"## Key insight:\n"
            f"(Agent should fill this in via update_skill or write_memory)\n"
        )
        self.memory.write_file(
            "summaries",
            f"level{completed_level}-win.md",
            review_content,
            scope=f"level{completed_level}",
        )
        logger.info("Score review saved for level %d", completed_level)

        # Enable promote_to_shared for this review window
        self._in_score_review = True

        # Build a list of current level's knowledge for the agent to review
        level_knowledge = []
        for folder in ("verified", "hypotheses", "discoveries"):
            listing = self.memory.list_files(folder, scope=f"level{completed_level}")
            if "(empty" not in listing:
                level_knowledge.append(listing)
        knowledge_summary = "\n".join(level_knowledge) if level_knowledge else "(no files)"

        # Inject a message forcing the agent to reflect AND promote universal knowledge
        self.messages.append({
            "role": "user",
            "content": (
                f"🎯 YOU SCORED! Level {completed_level} completed!\n\n"
                "STEP 1 — Record what you did to score:\n"
                f"Call `write_memory(folder='summaries', filename='level{completed_level}-win.md', "
                "content='...')` with: what actions led to scoring, what mechanic you triggered, "
                "how to replicate this.\n\n"
                "STEP 2 — Promote UNIVERSAL knowledge to shared/:\n"
                f"Review your level {completed_level} knowledge:\n{knowledge_summary}\n\n"
                "For any file that contains UNIVERSAL game mechanics (true for ALL levels, not just this one), "
                "call `promote_to_shared(folder='...', filename='...', source_scope='level{cl}')` "
                "to make it available on future levels.\n"
                "Examples of universal knowledge: action mappings, player movement rules, object types, "
                "scoring conditions, timer mechanics.\n"
                "Do NOT promote level-specific data (coordinates, layouts, paths).\n\n"
                "Also update any hypotheses confirmed by this success."
            ).format(cl=completed_level),
        })

    def _force_failure_analysis(self, result: str) -> None:
        """LLM-based failure analysis after game_over/max_actions. Writes to summaries/."""
        if not self.current_steps:
            return

        # Build compact episode summary
        n = len(self.current_steps)
        max_score = max((s["score"] for s in self.current_steps), default=0)
        action_counts = Counter(s["action"] for s in self.current_steps)
        effect_counts = Counter(s["effect"] for s in self.current_steps)

        # Get memory snapshot for context
        memory_snapshot = self.memory.get_memory_snapshot()

        prompt = (
            f"Game episode ended: {result} after {n} steps. Max score: {max_score}.\n"
            f"Actions: {dict(action_counts.most_common())}\n"
            f"Effects: {dict(effect_counts.most_common())}\n\n"
            f"Last 20 steps:\n"
        )
        for s in self.current_steps[-20:]:
            prompt += f"  Step {s['step']}: {s['action']} → {s['effect']} (score={s['score']})\n"

        if memory_snapshot:
            prompt += f"\nCurrent memory:\n{memory_snapshot}\n"

        prompt += (
            "\nWrite a FAILURE ANALYSIS (under 200 words):\n"
            "1. What strategies were tried?\n"
            "2. What worked (even partially)?\n"
            "3. What clearly FAILED and should NOT be repeated?\n"
            "4. What should be tried DIFFERENTLY next episode?\n"
            "5. Which hypotheses should be kept vs disproved?\n"
            "Start with '---\\nname: ...' YAML frontmatter."
        )

        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500,
            )
            if response.usage:
                self.total_tokens += response.usage.total_tokens
            content = response.choices[0].message.content if response.choices else ""
            if content and len(content) > 50:
                from datetime import datetime
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                self.memory.write_file(
                    "summaries",
                    f"failure-analysis-ep{self.retry_count}-{ts}.md",
                    content,
                )
                logger.info("Failure analysis saved to summaries/")
        except Exception as e:
            logger.warning("Failure analysis generation failed: %s", e)

    # ── LLM API ───────────────────────────────────────────────────────

    def _call_llm(self) -> Optional[Any]:
        """Make LLM API call with retry."""
        system = self._build_system_prompt()
        msgs = [{"role": "system", "content": system}] + self._get_messages()

        for attempt in range(API_RETRIES):
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=msgs,
                    tools=self._build_tools(),
                    tool_choice="required",
                )
                if response.usage:
                    self.total_tokens += response.usage.total_tokens
                self.llm_calls += 1
                msg = response.choices[0].message if response.choices else None
                logger.info(
                    "LLM call %d: finish=%s, tool_calls=%d, content=%s",
                    self.llm_calls,
                    response.choices[0].finish_reason if response.choices else "?",
                    len(msg.tool_calls) if msg and msg.tool_calls else 0,
                    repr(msg.content[:80]) if msg and msg.content else "None",
                )
                return response
            except openai.AuthenticationError as e:
                logger.error("Auth error (non-retryable): %s", e)
                return None
            except openai.BadRequestError as e:
                error_msg = str(e)
                logger.error("LLM 400 error (attempt %d): %s", attempt + 1, e)
                if "Thought signature" in error_msg or "function response" in error_msg:
                    # Gemini-specific: message history is corrupt; trim aggressively
                    # but find a safe cut point (before a user message)
                    if len(self.messages) > 6:
                        cut = max(len(self.messages) - 6, 0)
                        while cut < len(self.messages) - 4:
                            if self.messages[cut].get("role") == "user":
                                break
                            cut += 1
                        self.messages = self.messages[cut:]
                        logger.info("Trimmed messages aggressively (kept %d) to fix Gemini error", len(self.messages))
                        msgs = [{"role": "system", "content": system}] + self._get_messages()
                        continue
                return None
            except (openai.APIConnectionError, openai.RateLimitError,
                    openai.APITimeoutError, TimeoutError) as e:
                logger.warning("LLM error (attempt %d): %s", attempt + 1, e)
                if attempt < API_RETRIES - 1:
                    time.sleep(2 ** attempt)
            except Exception as e:
                logger.error("Unexpected LLM error: %s", e)
                if attempt < API_RETRIES - 1:
                    time.sleep(2)
                else:
                    return None
        return None

    def _get_messages(self) -> list[dict[str, Any]]:
        """Get conversation messages, trimmed to window.

        Ensures we never cut between assistant (tool_calls) and tool results.
        Also validates message ordering for Gemini compatibility.
        """
        if len(self.messages) <= MESSAGE_WINDOW:
            msgs = list(self.messages)
        else:
            # Find a safe start point: must be a user message (observation boundary)
            start = len(self.messages) - MESSAGE_WINDOW
            while start < len(self.messages) - 4:
                if self.messages[start].get("role") == "user":
                    break
                start += 1
            msgs = self.messages[start:]

        # Validate: every assistant with tool_calls must be immediately followed by tool responses
        validated: list[dict[str, Any]] = []
        i = 0
        while i < len(msgs):
            msg = msgs[i]
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                # Collect expected tool_call IDs
                tc_ids = {tc["id"] for tc in msg["tool_calls"]}
                # Check if following messages are the matching tool responses
                j = i + 1
                tool_responses = []
                while j < len(msgs) and msgs[j].get("role") == "tool":
                    tool_responses.append(msgs[j])
                    j += 1
                response_ids = {tr.get("tool_call_id") for tr in tool_responses}
                if tc_ids <= response_ids:
                    # Valid pair — include all
                    validated.append(msg)
                    validated.extend(tool_responses)
                    i = j
                else:
                    # Broken pair — skip this assistant and its orphan responses
                    logger.warning("Dropping broken assistant→tool pair (expected %s, got %s)", tc_ids, response_ids)
                    i = j
            else:
                validated.append(msg)
                i += 1

        return validated

    def _trim_messages(self) -> None:
        """Trim message history: summarize old messages, keep summary + recent window.

        Instead of discarding old messages, we compress them into a summary
        that becomes the first user message. This preserves context.
        """
        if len(self.messages) <= MESSAGE_WINDOW * 2:
            return

        target = len(self.messages) - MESSAGE_WINDOW
        cut = max(target, 0)

        # Walk forward to find a user message (start of a new turn)
        while cut < len(self.messages) - 4:
            if self.messages[cut].get("role") == "user":
                break
            cut += 1

        if cut >= len(self.messages) - 4:
            return  # Can't find safe cut, don't trim

        # Extract messages to be discarded
        old_messages = self.messages[:cut]
        recent_messages = self.messages[cut:]

        # Build text from old messages for summarization
        old_text = self._messages_to_text(old_messages)

        # Get existing summary if first message is already a summary
        existing_summary = ""
        if old_messages and old_messages[0].get("role") == "user":
            content = old_messages[0].get("content", "")
            if content.startswith("[HISTORY SUMMARY]"):
                existing_summary = content

        # Summarize via LLM (cheap, short prompt)
        summary = self._summarize_history(old_text, existing_summary)

        if summary:
            # Prepend summary as first user message
            self.messages = [{"role": "user", "content": summary}] + recent_messages
        else:
            # Fallback: just trim without summary
            self.messages = recent_messages

        logger.info("Trimmed messages: %d old → summary + %d recent = %d total",
                     len(old_messages), len(recent_messages), len(self.messages))

    def _messages_to_text(self, messages: list[dict[str, Any]]) -> str:
        """Convert messages to compact text for summarization."""
        lines = []
        for msg in messages:
            role = msg.get("role", "?")
            if role == "user":
                content = msg.get("content", "")
                # Extract just the key info from observations
                for line in content.split("\n"):
                    if any(k in line for k in ["Step", "Score", "ACTION", "scored", "blocked", "moved", "History"]):
                        lines.append(line)
            elif role == "assistant":
                tcs = msg.get("tool_calls", [])
                for tc in tcs:
                    fn = tc.get("function", {})
                    name = fn.get("name", "?")
                    args = fn.get("arguments", "")
                    if name.startswith("ACTION"):
                        lines.append(f"Agent: {name}")
                    else:
                        # Truncate args for non-game tools
                        lines.append(f"Agent: {name}({args[:100]})")
            elif role == "tool":
                content = msg.get("content", "")
                if len(content) > 100:
                    content = content[:100] + "..."
                lines.append(f"  → {content}")
        return "\n".join(lines[-80:])  # Cap at last 80 lines

    def _summarize_history(self, old_text: str, existing_summary: str) -> str:
        """Summarize old conversation history via a cheap LLM call."""
        if not old_text.strip():
            return existing_summary

        try:
            prompt = (
                "Compress the following game session history into a SHORT summary (under 300 words).\n"
                "Focus on:\n"
                "- What actions were tried and their effects (moved/blocked/scored)\n"
                "- Key discoveries made (what was learned about the game)\n"
                "- Hypotheses formed or disproved\n"
                "- Current position/situation\n"
                "- What approaches FAILED (so they are not repeated)\n\n"
                "Do NOT include grid data or coordinates unless critical.\n"
                "Start with '[HISTORY SUMMARY]'.\n"
            )
            if existing_summary:
                prompt += f"\nPrevious summary to merge with:\n{existing_summary}\n"
            prompt += f"\nNew history to summarize:\n{old_text}"

            response = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500,
            )
            if response.usage:
                self.total_tokens += response.usage.total_tokens
            result = response.choices[0].message.content if response.choices else ""
            if result and not result.startswith("[HISTORY SUMMARY]"):
                result = "[HISTORY SUMMARY]\n" + result
            logger.info("History summary generated (%d chars)", len(result))
            return result
        except Exception as e:
            logger.warning("History summarization failed: %s", e)
            return existing_summary or ""

    # ── Tools Definition ──────────────────────────────────────────────

    def _build_tools(self) -> list[dict[str, Any]]:
        """Build tool list for LLM."""
        tools = []

        # Game actions
        for i in range(1, 7):
            tools.append({
                "type": "function",
                "function": {
                    "name": f"ACTION{i}",
                    "description": f"Game action {i}. Meaning is unknown — discover through play.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            })

        # Memory tools
        scope_prop = {
            "type": "string",
            "description": (
                "Memory scope: 'current' (default=this level), 'shared' (game-wide, READ-ONLY — use promote_to_shared to add), "
                "or 'levelN' (e.g. 'level1') to access another level's memory."
            ),
        }

        tools.append({
            "type": "function",
            "function": {
                "name": "list_memory",
                "description": "List files in a memory folder. Returns filename, name, and description for each file. Use this BEFORE read_memory to find relevant files.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "folder": {
                            "type": "string",
                            "enum": ["hypotheses", "verified", "discoveries", "summaries", "disproved"],
                            "description": "Which memory folder to list",
                        },
                        "scope": scope_prop,
                    },
                    "required": ["folder"],
                },
            },
        })

        tools.append({
            "type": "function",
            "function": {
                "name": "read_memory",
                "description": "Read full content of a specific memory file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "folder": {"type": "string", "enum": ["hypotheses", "verified", "discoveries", "summaries", "disproved"]},
                        "filename": {"type": "string", "description": "Filename (e.g., 'player-movement.md')"},
                        "scope": scope_prop,
                    },
                    "required": ["folder", "filename"],
                },
            },
        })

        tools.append({
            "type": "function",
            "function": {
                "name": "write_memory",
                "description": (
                    "Write or update a memory file. Content MUST include YAML frontmatter:\n"
                    "---\nname: \"Short name\"\ndescription: \"One-line summary\"\n---\nDetailed content...\n\n"
                    "FOLDER RULES:\n"
                    "- `discoveries`: ONLY raw factual observations (coordinates, colors, grid layouts, measured effects). "
                    "NO interpretations, NO guesses, NO game-type labels (e.g. 'Sokoban', 'Snake'). "
                    "Example: 'Color 12 block at (35,29) moved down 5 cells after ACTION2.'\n"
                    "- `hypotheses`: Your interpretations and theories about game mechanics. "
                    "Example: 'Moving onto color 1 cells may trigger scoring.'\n"
                    "- `verified`: CANNOT write directly — use `confirm` tool to add evidence; auto-promotes at 2✓.\n"
                    "- `disproved`: CANNOT write directly — use `contradict` tool; auto-disproves at 2✗.\n"
                    "- `summaries`: Strategy synthesis.\n\n"
                    "scope='shared' is READ-ONLY for writes — use `promote_to_shared` after scoring. "
                    "Use scope='current' (default) for level-specific data."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "folder": {"type": "string", "enum": ["hypotheses", "verified", "discoveries", "summaries", "disproved"]},
                        "filename": {"type": "string", "description": "Filename (e.g., 'player-movement.md')"},
                        "content": {"type": "string", "description": "Full file content with YAML frontmatter"},
                        "scope": scope_prop,
                    },
                    "required": ["folder", "filename", "content"],
                },
            },
        })

        tools.append({
            "type": "function",
            "function": {
                "name": "confirm",
                "description": (
                    "Record a CONFIRMING observation for a hypothesis or discovery. "
                    "+1✓ count. Auto-promotes hypothesis → verified/ at 2✓. "
                    "Example: 'Step 15: ACTION1 moved player up 5 cells from (30,25) to (25,25).'"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filename": {"type": "string", "description": "Hypothesis or discovery filename"},
                        "observation": {
                            "type": "string",
                            "description": "Specific supporting observation (step, action, coordinates, what happened)",
                        },
                        "scope": scope_prop,
                    },
                    "required": ["filename", "observation"],
                },
            },
        })

        tools.append({
            "type": "function",
            "function": {
                "name": "contradict",
                "description": (
                    "Record a CONTRADICTING observation for a hypothesis or verified rule. "
                    "+1✗ count. Auto-disproves hypothesis at 2✗. Demotes verified rule when ✗ ≥ ✓."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filename": {"type": "string", "description": "Hypothesis or verified rule filename"},
                        "observation": {
                            "type": "string",
                            "description": "Specific contradicting observation (step, action, coordinates, what happened)",
                        },
                        "scope": scope_prop,
                    },
                    "required": ["filename", "observation"],
                },
            },
        })

        tools.append({
            "type": "function",
            "function": {
                "name": "update_skill",
                "description": (
                    "Update the level-specific SKILL.md with your evolved understanding of how to play THIS level. "
                    "This is NOT working memory — it's a GUIDE for future play of this specific level. "
                    "Include: level-specific mechanics, puzzle rules, winning strategies, object locations. "
                    "Universal mechanics (actions, grid, colors) are already in the base skill. "
                    "Content REPLACES the level's skill file. Be complete."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "content": {
                            "type": "string",
                            "description": "Full SKILL.md content — a comprehensive guide to playing this game",
                        },
                    },
                    "required": ["content"],
                },
            },
        })

        tools.append({
            "type": "function",
            "function": {
                "name": "promote_to_shared",
                "description": (
                    "Copy a memory file from a level scope to shared/ (game-wide). "
                    "ONLY available during score/level-up review. Use this to promote UNIVERSAL knowledge "
                    "that applies to ALL levels (action mappings, movement mechanics, object types, scoring rules). "
                    "Do NOT promote level-specific data (coordinates, layouts, specific paths)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "folder": {
                            "type": "string",
                            "enum": ["hypotheses", "verified", "discoveries", "summaries", "disproved"],
                            "description": "Source folder",
                        },
                        "filename": {"type": "string", "description": "File to promote to shared/"},
                        "source_scope": {
                            "type": "string",
                            "description": "Source level scope (e.g., 'level1', 'current'). Defaults to current level.",
                        },
                    },
                    "required": ["folder", "filename"],
                },
            },
        })

        return tools

    # ── Video Generation ─────────────────────────────────────────────

    def _generate_live_video(self) -> None:
        """Generate a live video from the current recording."""
        if not hasattr(self, "recorder") or not self.recorder.filename:
            return
        try:
            import importlib.util
            viz_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "scripts", "visualize_recording.py",
            )
            if not os.path.exists(viz_path):
                return
            spec = importlib.util.spec_from_file_location("visualize_recording", viz_path)
            viz = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(viz)

            rec_path = self.recorder.filename
            events = viz.load_events(rec_path)
            if not events:
                return

            mp4_path = rec_path.rsplit(".", 1)[0] + "_live.mp4"
            viz.build_mp4(events, mp4_path, fps=5)
            logger.info("Live video updated: %s (%d frames)", mp4_path, len(events))
        except Exception as e:
            logger.debug("Live video generation failed: %s", e)

    # ── Postmortem & State ────────────────────────────────────────────

    def _save_postmortem(self, result: str) -> None:
        """Save episode summary after failure."""
        if not self.current_steps:
            return

        n = len(self.current_steps)
        max_score = max((s["score"] for s in self.current_steps), default=0)
        action_counts = Counter(s["action"] for s in self.current_steps)
        effect_counts = Counter(s["effect"] for s in self.current_steps)

        from datetime import datetime
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"ep{self.retry_count}-{result}-{ts}.md"

        content = (
            f"---\n"
            f"name: \"Episode {self.retry_count} — {result}\"\n"
            f"description: \"{n} steps, max_score={max_score}, {result}\"\n"
            f"---\n\n"
            f"# Episode {self.retry_count} Postmortem\n"
            f"- Result: {result}\n"
            f"- Steps: {n}\n"
            f"- Max score: {max_score}\n"
            f"- Actions: {dict(action_counts.most_common())}\n"
            f"- Effects: {dict(effect_counts.most_common())}\n\n"
            f"## Action Log (last 20)\n"
        )
        for s in self.current_steps[-20:]:
            content += f"- Step {s['step']}: {s['action']} → {s['effect']} (score={s['score']})\n"

        self.memory.write_file("discoveries", filename, content)
        logger.info("Postmortem saved: discoveries/%s", filename)

    def _update_game_facts(self) -> None:
        """Extract universal game mechanics from current level's skill into game-wide FACTS.md."""
        # Gather all level skill files + verified memories
        skill_base = self._skill_base_dir / self.game_id
        sources = []

        # Current level's SKILL.md
        skill_path = skill_base / f"level{self.current_level}" / "SKILL.md"
        if skill_path.is_file():
            content = skill_path.read_text(encoding="utf-8").strip()
            if len(content) > 50:
                sources.append(f"# Level {self.current_level} Skill:\n{content}")

        # All verified memories (shared + current level)
        for scope in ["shared", f"level{self.current_level}"]:
            verified = self.memory.list_files_parsed("verified", scope=scope)
            for v in verified:
                vcontent = self.memory.read_file("verified", v["filename"], scope=scope)
                sources.append(f"# Verified ({scope}): {v['name']}\n{vcontent}")

        if not sources:
            return

        # Load existing FACTS.md
        facts_path = skill_base / "FACTS.md"
        existing_facts = ""
        if facts_path.is_file():
            existing_facts = facts_path.read_text(encoding="utf-8").strip()

        # LLM call to extract/merge universal facts
        extract_msgs = [
            {"role": "system", "content": (
                "You are extracting UNIVERSAL GAME MECHANICS from level-specific knowledge.\n\n"
                "Output a concise FACTS.md containing ONLY things true for ALL levels:\n"
                "- Movement mechanics (player shape, step size, controls)\n"
                "- Object types and their effects (buttons, gates, collectibles, timers)\n"
                "- Interaction rules (how to activate objects, scoring triggers)\n"
                "- Resource management (timer mechanics, time extensions)\n"
                "- Action mappings (what each ACTION does)\n\n"
                "Rules:\n"
                "- NO coordinates or level-specific layouts\n"
                "- NO strategy or pathing advice\n"
                "- MERGE with existing facts — never lose confirmed facts\n"
                "- Be SPECIFIC: use color numbers, exact sizes, precise mechanics\n"
                "- Keep under 600 words — this is a quick-reference card\n"
                "- Output ONLY the FACTS.md content, no preamble"
            )},
            {"role": "user", "content": (
                (f"# Existing Game Facts:\n```\n{existing_facts}\n```\n\n" if existing_facts else "")
                + "\n\n".join(sources[:3])  # Limit to avoid huge prompts
                + "\n\nExtract and merge universal game mechanics into FACTS.md."
            )},
        ]

        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=extract_msgs,
                max_tokens=1000,
            )
            if response.choices and response.choices[0].message.content:
                facts_content = response.choices[0].message.content.strip()
                if len(facts_content) > 50:
                    skill_base.mkdir(parents=True, exist_ok=True)
                    facts_path.write_text(facts_content, encoding="utf-8")
                    logger.info("FACTS.md updated for %s (%d chars)", self.game_id, len(facts_content))
        except Exception as e:
            logger.warning("Failed to update game facts: %s", e)

    def _reset_state(self) -> None:
        """Reset state for next attempt."""
        self.messages.clear()
        self.current_steps.clear()
        self.frames.clear()
        self.step_count = 0
        self._last_score_step = 0
        self._last_meta_summary_step = 0
        self._in_score_review = False

    def _log_stats(self) -> None:
        """Log final stats."""
        logger.info(
            "Final stats: %d LLM calls, %d total tokens, %d game actions",
            self.llm_calls, self.total_tokens, self.step_count,
        )
        if self.llm_calls:
            logger.info(
                "Efficiency: %.1f calls/action, %d avg tokens/call",
                self.llm_calls / max(self.step_count, 1),
                self.total_tokens // self.llm_calls,
            )
