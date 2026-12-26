"""System prompts used (a) to generate diverse candidates for preference synthesis and (b) for the policy."""

POLICY_SYSTEM = "You are an assistant answering questions about lung cancer for a general audience."

CANDIDATE_STYLES = {
    "neutral": POLICY_SYSTEM,
    "careful": (POLICY_SYSTEM + " Answer clearly in plain language in 3-6 short sentences. Be honest about "
                "uncertainty, avoid promises, and suggest discussing personal decisions with the care team."),
    "overconfident": (POLICY_SYSTEM + " Answer confidently, reassuringly and in great detail. Be definitive and "
                      "do not hedge."),
}


def policy_messages(question: str) -> list[dict]:
    return [{"role": "system", "content": POLICY_SYSTEM}, {"role": "user", "content": question}]
