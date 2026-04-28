 Fig 1: LangGraph Multi-Round Reasoning State Diagram

  ┌─────────────────────────────────────────────────────────────────────────────────────────┐
  │  LangGraph Multi-Round Reasoning State Diagram                                         │
  ├─────────────────────────────────────────────────────────────────────────────────────────┤

    ←←←←←←←←←←←←←←←←←←←←  TOP ROW (Y=7.2)  ←←←←←←←←←←←←←←←←←←←←←←

    ┌────────┐       ┌──────────────────┐    ┌────────────────────┐    ┌───────────────────────┐    ┌──────────────┐
    │  START │──────▶│ initial_reasoning│───▶│evaluate_confidence │───▶│ confidence >= 0.9?   │───▶│ END(complete)│
    └────────┘       │ LLM: patient...  │    │extract JSON+bonus │    └───────────────────────┘    └──────────────┘
                     └──────────────────┘    └────────────────────┘              │  YES(green)
                                                                           ┌───────┘
                                                                           │ NO(red, dashed)
                                                                           ▼
    ┌───────────────────────┐    ┌──────────────┐    ┌──────────────────┐    ┌──────────────────┐
    │ iteration >= 5?       │───▶│END(max_iter) │    │   keyword_gen    │    │  retrieve_info   │──┐
    └───────────────────────┘    └──────────────┘    │ extract->retriev │    │ ChromaDB MMR     │  │
          │  YES(green)                                 └──────────────────┘    └──────────────────┘  │
          │ NO(red, dashed)                                   │                                           │
          ▼                                                   ▼                                           │
    ┌──────────────────┐    ┌──────────────────┐    ┌──────────────────────┐                              │
    │ refined_reasoning │──▶│ keyword_gen      │──▶│ retrieve_info        │──────────────────────────────┘
    │ LLM+retrieved    │    └──────────────────┘    └──────────────────────┘
    └──────────────────┘
          │
          │ LOOP (return to evaluate_confidence)
          │ Route: down→right edge→up to evaluate_confidence top
          ▼

    ──────────────────────────────────────────────────────────────────────────────────────
    LEGEND (top-right):
    [■ LLM Reasoning: #AEC7E8]  [■ Evaluation: #D9D9D9]  [■ Conditional: white dashed]
    [■ Retrieval: #98DF8A]  [■ END: #7F7F7F]

    NODE DIMENSIONS: W=2.8, H=0.95
    TOP ROW Y=7.2, BOTTOM ROW Y=4.5
    BOTTOM SEQUENCE (left→right): keyword_gen → retrieve_info → refined_reasoning
    X positions: KW=2.0, RI=5.3, RR=8.6
    Loop spine Y=1.8
    YES/NO badges: green #2CA02C / red #D62728