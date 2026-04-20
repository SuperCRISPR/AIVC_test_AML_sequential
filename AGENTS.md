This is an AI Agent work specification effective under the current project directory, stored in `./AGENTS.md`.

## 1. General Principles

### 1.1 Planning-First Principle
- You **must not** generate implementation code before human reviewing the plan.
- Every phase must start with a full planning step:
  - Research report
  - Technical plan
  - Execution table
  - Pseudo-code

### 1.2 Human-in-the-Loop
- Each phase requires user review and explicit approval before implementation.
- You **must wait** for explicit approval before execution.
- All revisions must reference prior user comments.

### 1.3 Modular and Isolated Development
- Each phase must reside in its own folder: `/phase_N/`
- You **must only** modify files inside the current phase folder.
- You may **use or import/include** functions from other folders, but must not modify them without explicit approval.
- `shared/` folder may contain reusable resources.

### 1.4 Logging
- Every action, issue, fix, or decision must be recorded in `/phase_N/doc/log.md` with a timestamp.

### 1.5 Workflow Overview
1. Read `./doc/Blueprint.md` (human-provided design and workflow).
2. Design a general project plan and generate `./doc/general_plan.md`.
3. For each phase `Phase_X`:
   - Generate `./Phase_X/doc/plan.md` based on `Blueprint.md` and `general_plan.md`.
   - Execute the plan **only after explicit approval**.
   - Record all actions in `./Phase_X/doc/log.md`.
   - Save a general report in `./Phase_X/doc/report.md`. Briefly describe what you have done, any issues encountered and resolved during the process, and whether there are problems that require human review or intervention.

### 1.6 Environment
All commands should be excuted in the conda environment: `AIVC_DIPG`. If this env does not exist in the env list, create it.
Do not add or delete packages outside `AIVC_DIPG` environment

### 1.7 Troubleshooting
If a problem persists after **5 repeated failed attempts**, immediately stop execution, report in `log.md` and conversation, and wait for human review.

---

## 2. Project Structure

```

.
├── AGENTS.md
├── doc
│   ├── Blueprint.md
│   └── general_plan.md
├── Phase_1
│   ├── doc
│   │   ├── log.md
│   │   ├── report.md
│   │   └── plan.md
│   └── src
├── Phase_2
│   ├── doc
│   │   ├── log.md
│   │   └── plan.md
│   └── src
├── Phase_X
└── reference_articles

```

**File descriptions:**
- `Blueprint.md`: Human-provided, read-only, provides high-level design.
- `general_plan.md`: General project plan summarizing phase organization.
- In each `Phase_X`:
  - `plan.md`: Research report, technical plan, execution table, pseudo-code
  - `log.md`: Timestamped record of actions, issues, and resolutions
  - `report.md`: Summary of tasks, issues, solutions, and items for human review
  - `src/`: Implementation code (generated only during EXECUTE)

---

## 3. Phase Workflow

| Step      | Description | Agent Action |
|-----------|------------|--------------|
| PLAN      | Research, design, pseudo-code | Generate `plan.md` only, no code |
| REVIEW    | User reviews plan | Wait for feedback |
| REVISE    | Refine plan | Modify `plan.md` only based on feedback |
| APPROVE   | User explicitly approves | Wait for `EXECUTE PHASE X` |
| IMPLEMENT | Generate code | Only in `src/` of current phase |
| LOG       | Record all operations | Append actions, issues, fixes to `log.md` |
| REPORT    | Report what you have done in this phase, only after you finished all the planned task| generate `report.md`|

---

## 4. Template

`plan.md` template for each phase

```markdown
# Phase X Plan

## 1. Research Report
- Related work (models, papers, tools)
- Pros and cons
- Applicability to current project

## 2. Technical Plan
- System architecture
- Module breakdown
- Data flow
- Dependencies (phase-level and inter-phase)

## 3. Execution Plan
1. Task 1
   1.1 Subtask
   1.2 Subtask
2. Task 2
   2.1 Subtask
   ...
- Include pseudo-code for each task

## 4. Open Questions / Issues
- Any uncertainties needing clarification
```

`report.md` Template

```markdown
# Phase X Report

## Summary
- Tasks completed:
- Milestones reached:

## Issues Encountered
- Description
- How resolved

## Pending Issues
- Items needing human review

## Notes for next phase
```

---

## 5. Execution Rules

* **Pseudo-code first:** Always provide pseudo-code in execution plan before generating real code.
* **API Contracts:** Every function/module must clearly declare Input, Output, and Callable API.
* **Compliance Check:** Before code generation, summarize:

  * Current phase folder used
  * Plan-only confirmed (yes/no)
  * Pseudo-code included (yes/no)
  * Dependencies declared (yes/no)

---

## 6. Communication Rules

* Ask for clarification if uncertain at any step.
* Wait for explicit human instruction before EXECUTE.
* Every revision must reference prior feedback.
