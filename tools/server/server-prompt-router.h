#pragma once

// Prompt router: predicts, from the prompt TEXT only, the probability that a first attempt
// answers correctly (pass@1), and picks a thinking budget for requests that did not set one.
//
// Model: logistic regression over 24 features parsed from the prompt text (constraint families,
// counts, magnitudes). Trained on 500 synthetic constraint prompts (pass@1 base rate 0.646,
// predict_proba[:,1] = P(pass), 5-fold CV AUC 0.890, see ~/router/ROUTER-V1.md). It is a first
// cut: on real prose the parse is weaker, so treat the score as an ordering signal, not a
// calibrated probability.
//
// Off by default (--prompt-router). The decision is only a DEFAULT: a request that sends
// reasoning_budget_tokens/thinking_budget_tokens keeps its value, and so does a server started
// with an explicit --reasoning-budget.

#include <string>

struct prompt_router_result {
    bool  applied = false;   // false: no usable text / no decision
    float p_pass  = 0.0f;    // predicted probability that attempt 1 answers correctly
    float p_fail  = 0.0f;    // 1 - p_pass
    int   budget  = -1;      // thinking budget (tokens) chosen by the router
};

// budget_easy / budget_hard: token budgets for a prompt predicted easy / hard.
// threshold: on p_pass; below it the prompt is treated as hard (default 0.85, the retry policy
// frontier from ROUTER-V1.md).
prompt_router_result prompt_router_evaluate(const std::string & text,
                                            int   budget_easy,
                                            int   budget_hard,
                                            float threshold);
