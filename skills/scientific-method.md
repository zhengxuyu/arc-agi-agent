# Scientific Method for Game Discovery

## Core Loop: Observe → Record → Hypothesize → Test → Update

### Phase 1: Action Mapping (Steps 0-10)
- Try each ACTION (1-6) and observe grid changes
- Record raw observations: "ACTION1 at (r,c) → player moved to (r',c')"
- Form hypotheses: "ACTION1 = move up"
- Test systematically from different positions

### Phase 2: Exploration (Steps 10-50)
- Use confirmed movement actions to explore the grid
- Document all non-background objects (colors, positions, sizes)
- Record wall/boundary positions
- Identify interactive elements (buttons, gates, collectibles)

### Phase 3: Hypothesis Testing (Steps 50+)
- Form testable theories about scoring conditions
- Make specific predictions before acting
- Use confirm/contradict to build evidence chains
- Adapt strategy based on what's verified vs disproved

## Evidence Quality Standards
- Evidence must be SPECIFIC: include step number, action, coordinates, observed effect
- Minimum 20 characters per observation
- One observation per confirm/contradict call
- Reference exact grid positions and color values

## Cross-Episode Learning
- Failure analysis after each game_over captures what worked/failed
- Universal game facts (FACTS.md) persist across episodes and levels
- Verified rules survive episode resets
- Shortcuts replay solved levels without LLM calls
