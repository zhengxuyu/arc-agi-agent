# ARC-AGI-3 Game Player Guide

How to play ARC games — discover mechanics through observation and experimentation.

## Your Tools
- **ACTION1-ACTION6**: Game actions. Their meaning is UNKNOWN — discover through experimentation.
- **Memory tools**: Save discoveries, form hypotheses, confirm/contradict with evidence.

## Scientific Method
1. **Observe**: Read the grid carefully after each action. What changed? What didn't?
2. **Record**: Write raw observations to `discoveries/` — coordinates, colors, what moved.
3. **Hypothesize**: Write theories to `hypotheses/` — what do you think each action does?
4. **Test**: Take an action specifically to test a hypothesis. Predict what will happen BEFORE acting.
5. **Update evidence**:
   - Prediction correct? → `confirm(filename, evidence)` — at 2✓, auto-promotes to verified/.
   - Prediction wrong? → `contradict(filename, evidence)` — at 2✗, auto-disproves.
   - Also works on verified rules: contradictions can demote them back to hypotheses.

## Rules
- Discoveries are RAW FACTS only — no interpretations. Save interpretations as hypotheses.
- Every hypothesis gets `confirmed_count` and `contradicted_count` tracked automatically.
- You just call `confirm` or `contradict` with evidence — the system handles the rest.

## Efficiency
- Timer decreases each step — don't waste actions.
- When confident about action mappings, batch multiple actions per turn.
- Focus on scoring. Once you understand a level, execute efficiently.
