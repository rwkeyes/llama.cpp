#include "server-prompt-router.h"

#include <cmath>
#include <regex>
#include <string>

// Feature order MUST match ~/router/router_model.json (exported by ~/router/export_router_cpp.py).
// has_no_comma never fired on the training set (constant 0), so its coef is 0 - kept so the
// vectors stay aligned with the export.
static constexpr int N_FEATURES = 24;

static const double FEATURE_MEAN[N_FEATURES] = {
    0.15, 0.152, 0.156, 0.158, 0.13, 0.124, 0.152, 0.146,
    0.156, 0.0, 0.128, 0.142, 0.13, 0.136, 1.466, 0.26,
    0.384, 2.026, 1.86, 0.768, 10.754, 7.324, 200.966, 35.454,
};

static const double FEATURE_SCALE[N_FEATURES] = {
    0.357071, 0.359021, 0.362855, 0.364741, 0.336303, 0.329582, 0.359021, 0.353106,
    0.362855, 1.0, 0.33409, 0.34905, 0.336303, 0.342789, 0.604023, 0.438634,
    0.486358, 0.912866, 0.927577, 0.749784, 17.5623, 14.3733, 36.5742, 7.23463,
};

static const double FEATURE_COEF[N_FEATURES] = {
    0.279181, -0.138377, 0.266721, 0.0517314, -0.276516, 0.396151, 0.181207, 0.00285229,
    -0.160014, 0.0, 0.278625, -0.125499, 0.111884, -1.86046, 0.109217, -0.466755,
    0.28087, -0.0839511, -0.366122, 0.0118904, 0.205921, 0.454517, -0.698136, -0.280773,
};

static constexpr double FEATURE_INTERCEPT = 0.6096884973269228;

static std::string lower_ascii(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') {
            c = (char)(c - 'A' + 'a');
        }
    }
    return s;
}

prompt_router_result prompt_router_evaluate(const std::string & text,
                                            int   budget_easy,
                                            int   budget_hard,
                                            float threshold) {
    prompt_router_result out;
    if (text.empty()) {
        return out;
    }
    const std::string low = lower_ascii(text);

    // The 14 constraint patterns in feature order (spelling follows ~/router/synth.py PATTERNS).
    static const std::regex has_pat[14] = {
        std::regex("end your answer with"),                     //  0 has_end_phrase
        std::regex("exactly \\d+ times"),                       //  1 has_exact_count_char
        std::regex("exactly \\d+ lines"),                       //  2 has_exact_lines
        std::regex("exactly \\d+ sentences"),                   //  3 has_exact_sentences
        std::regex("do not use the letter"),                    //  4 has_forbid_letter
        std::regex("mention all of these words"),               //  5 has_include_keywords
        std::regex("lowercase"),                                //  6 has_lowercase
        std::regex("at most \\d+ words"),                       //  7 has_max_words
        std::regex("at least \\d+ words"),                      //  8 has_min_words
        std::regex("no commas"),                                //  9 has_no_comma
        std::regex("no digits|any digits"),                     // 10 has_no_digits
        std::regex("every word must start with the letter"),    // 11 has_start_letter
        std::regex("start every line with a capital"),          // 12 has_title_case_each_line
        std::regex("in capitals"),                              // 13 has_uppercase_word
    };

    double f[N_FEATURES] = {0};
    for (int i = 0; i < 14; ++i) {
        f[i] = std::regex_search(low, has_pat[i]) ? 1.0 : 0.0;
    }

    int n_constraints = 0;
    for (int i = 0; i < 14; ++i) {
        n_constraints += (int) f[i];
    }

    int mentions_exact = 0;
    for (size_t pos = low.find("exactly"); pos != std::string::npos; pos = low.find("exactly", pos + 7)) {
        ++mentions_exact;
    }
    f[14] = (double) mentions_exact;
    f[15] = low.find("letter '") != std::string::npos ? 1.0 : 0.0;
    f[16] = low.find("do not") != std::string::npos ? 1.0 : 0.0;

    int n_bullets = 0;
    for (size_t pos = text.find("\n- "); pos != std::string::npos; pos = text.find("\n- ", pos + 3)) {
        ++n_bullets;
    }
    f[17] = (double) n_bullets;
    f[18] = (double) n_constraints;

    // Numbers come from the ORIGINAL text, as in the Python parser.
    static const std::regex num_re("\\b(\\d{1,3})\\b");
    int n_numbers = 0;
    int num_max = 0;
    int num_min = 0;
    for (auto it = std::sregex_iterator(text.begin(), text.end(), num_re);
         it != std::sregex_iterator(); ++it) {
        const int v = std::stoi((*it)[1].str());
        num_max = n_numbers == 0 ? v : (v > num_max ? v : num_max);
        num_min = n_numbers == 0 ? v : (v < num_min ? v : num_min);
        ++n_numbers;
    }
    f[19] = (double) n_numbers;
    f[20] = (double) num_max;
    f[21] = (double) num_min;

    f[22] = (double) text.size();
    int words = 0;
    bool in_word = false;
    for (unsigned char c : text) {
        const bool ws = (c == ' ' || c == '\n' || c == '\t' || c == '\r' || c == '\f' || c == '\v');
        if (!ws && !in_word) { ++words; in_word = true; }
        else if (ws) { in_word = false; }
    }
    f[23] = (double) words;

    double z = FEATURE_INTERCEPT;
    for (int i = 0; i < N_FEATURES; ++i) {
        z += FEATURE_COEF[i] * (f[i] - FEATURE_MEAN[i]) / FEATURE_SCALE[i];
    }
    const double p_pass = 1.0 / (1.0 + std::exp(-z));

    out.applied = true;
    out.p_pass  = (float) p_pass;
    out.p_fail  = (float) (1.0 - p_pass);
    out.budget  = (p_pass < (double) threshold) ? budget_hard : budget_easy;
    return out;
}
