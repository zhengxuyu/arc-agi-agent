# Evidence-Based Memory System

## Memory Organization
```
memory/{game_id}/
  shared/        — game-wide knowledge (cross-level, read-only via promote_to_shared)
  level1/        — level-specific knowledge
  level2/        — ...

Each scope has subfolders:
  hypotheses/  — unverified ideas (confirmed_count, contradicted_count tracked)
  verified/    — confirmed rules (auto-promoted when confirmed_count >= 2)
  discoveries/ — raw observations (confirmed_count, contradicted_count tracked)
  summaries/   — strategy synthesis
  disproved/   — falsified hypotheses (auto-moved when contradicted_count >= 2)
```

## Evidence Tools

### `confirm(filename, observation)`
- Increments `confirmed_count` by 1
- Appends timestamped evidence section to the file
- Auto-promotes hypothesis/discovery → verified/ when count reaches 2
- Works on files in hypotheses/, discoveries/, or verified/

### `contradict(filename, observation)`
- Increments `contradicted_count` by 1
- Appends timestamped contradiction section
- Auto-disproves hypothesis/discovery → disproved/ when count reaches 2
- Demotes verified rule → hypotheses/ when contradictions exceed confirmations

### `promote_to_shared(folder, filename, source_scope)`
- Only available during score/level-up review window
- Copies level-specific knowledge to shared/ scope
- Use for UNIVERSAL mechanics only (not coordinates/layouts)

## Auto-Management
- Hypotheses auto-pruned when exceeding 20 (oldest moved to disproved/)
- YAML frontmatter counters injected automatically on creation
- Files cannot be written directly to verified/ or disproved/ — managed by confirm/contradict
- shared/ scope is read-only for writes — use promote_to_shared after scoring

## YAML Frontmatter Format
```yaml
---
name: "Short descriptive name"
description: "One-line summary of the hypothesis or discovery"
confirmed_count: 0
contradicted_count: 0
---
Detailed content follows...
```
