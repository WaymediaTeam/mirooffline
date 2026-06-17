#!/home/user/mirooffline/backend/.venv/bin/python
"""
Mock LLM Server — OpenAI-compatible chat completions + Ollama embeddings/tags.

Provides just enough to let the MiroFish backend start and make basic API calls
when real Ollama models are unavailable.

Endpoints:
  POST /v1/chat/completions   — OpenAI-format chat completions (text + JSON mode)
  POST /api/embed             — Ollama embedding endpoint (768-d vectors)
  GET  /api/tags              — Ollama model list
"""

import hashlib
import json
import math
import time
import uuid
import re
from flask import Flask, request, jsonify

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _deterministic_embedding(text: str, dim: int = 768) -> list[float]:
    """Return a deterministic 768-d unit vector seeded by the SHA-256 of *text*."""
    h = hashlib.sha256(text.encode("utf-8")).digest()
    # Expand hash to enough bytes: we need dim floats.
    # Chain hashes to get enough entropy.
    raw = b""
    seed = h
    while len(raw) < dim * 4:
        seed = hashlib.sha256(seed).digest()
        raw += seed
    vec = []
    for i in range(dim):
        # Take 4 bytes -> unsigned int -> map to [-1, 1]
        b = raw[i * 4 : i * 4 + 4]
        val = int.from_bytes(b, "little") / (2**32 - 1) * 2 - 1
        vec.append(val)
    # L2-normalise so cosine similarity works sensibly
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _make_completion_id() -> str:
    return "chatcmpl-mock-" + uuid.uuid4().hex[:12]


def _detect_json_intent(messages: list[dict]) -> str | None:
    """Scan the conversation for clues about what kind of JSON is expected."""
    full = " ".join(m.get("content", "") for m in messages if isinstance(m.get("content"), str))
    lower = full.lower()

    # Ontology generation
    if "entity_types" in lower and "edge_types" in lower:
        return "ontology"
    # NER extraction
    if "entities" in lower and "relations" in lower and "extract" in lower:
        return "ner"
    # OASIS profile
    if "persona" in lower and "bio" in lower and "mbti" in lower:
        return "profile"
    # Time config
    if "total_simulation_hours" in lower or ("peak_hours" in lower and "off_peak" in lower):
        return "time_config"
    # Event config
    if "hot_topics" in lower and "initial_posts" in lower:
        return "event_config"
    # Agent configs batch
    if "agent_configs" in lower and "activity_level" in lower:
        return "agent_configs"
    # Sub-queries
    if "sub_queries" in lower or "sub-queries" in lower:
        return "sub_queries"
    # Agent selection
    if "selected_indices" in lower:
        return "selected_indices"
    # Interview questions
    if "questions" in lower and "interview" in lower:
        return "interview_questions"
    # Report outline
    if "sections" in lower and ("report" in lower or "outline" in lower):
        return "report_outline"
    return None


# Pre-built mock JSON payloads ------------------------------------------------

_MOCK_ONTOLOGY = {
    "entity_types": [
        {"name": "Document", "description": "A written document or article",
         "attributes": [{"name": "title", "type": "text", "description": "Document title"},
                        {"name": "date_published", "type": "text", "description": "Publication date"}],
         "examples": ["Research paper", "News article"]},
        {"name": "Topic", "description": "A subject or theme",
         "attributes": [{"name": "label", "type": "text", "description": "Topic label"}],
         "examples": ["Machine Learning", "Climate Change"]},
        {"name": "Location", "description": "A geographical place",
         "attributes": [{"name": "region", "type": "text", "description": "Geographic region"}],
         "examples": ["Beijing", "Silicon Valley"]},
        {"name": "Event", "description": "A notable occurrence",
         "attributes": [{"name": "date_occurred", "type": "text", "description": "When the event happened"}],
         "examples": ["Product launch", "Conference"]},
        {"name": "Product", "description": "A commercial product or service",
         "attributes": [{"name": "category", "type": "text", "description": "Product category"}],
         "examples": ["iPhone", "ChatGPT"]},
        {"name": "Institution", "description": "A formal body or establishment",
         "attributes": [{"name": "inst_type", "type": "text", "description": "Type of institution"}],
         "examples": ["MIT", "World Bank"]},
        {"name": "Concept", "description": "An abstract idea or principle",
         "attributes": [{"name": "field", "type": "text", "description": "Academic field"}],
         "examples": ["Democracy", "Supply and demand"]},
        {"name": "Technology", "description": "A technology or technical system",
         "attributes": [{"name": "domain", "type": "text", "description": "Technology domain"}],
         "examples": ["Blockchain", "5G"]},
        {"name": "Person", "description": "A human individual",
         "attributes": [{"name": "role", "type": "text", "description": "Role or title"}],
         "examples": ["Elon Musk", "Marie Curie"]},
        {"name": "Organization", "description": "A company, agency, or group",
         "attributes": [{"name": "industry", "type": "text", "description": "Industry sector"}],
         "examples": ["Google", "United Nations"]},
    ],
    "edge_types": [
        {"name": "AUTHORED", "description": "Person authored a document",
         "source_targets": [{"source": "Person", "target": "Document"}], "attributes": []},
        {"name": "WORKS_FOR", "description": "Person works for an organization",
         "source_targets": [{"source": "Person", "target": "Organization"}], "attributes": []},
        {"name": "LOCATED_IN", "description": "Entity is located in a place",
         "source_targets": [{"source": "Organization", "target": "Location"}], "attributes": []},
        {"name": "RELATED_TO", "description": "General relation between entities",
         "source_targets": [{"source": "Topic", "target": "Topic"}], "attributes": []},
        {"name": "PART_OF", "description": "Entity is part of another",
         "source_targets": [{"source": "Person", "target": "Institution"}], "attributes": []},
        {"name": "MENTIONS", "description": "Document mentions an entity",
         "source_targets": [{"source": "Document", "target": "Topic"}], "attributes": []},
        {"name": "USES", "description": "Entity uses a technology",
         "source_targets": [{"source": "Organization", "target": "Technology"}], "attributes": []},
        {"name": "PARTICIPATED_IN", "description": "Person participated in event",
         "source_targets": [{"source": "Person", "target": "Event"}], "attributes": []},
    ],
    "analysis_summary": "Generated a general-purpose ontology with 10 entity types and 8 edge types covering people, organizations, documents, topics, and their relationships."
}

_MOCK_NER = {
    "entities": [
        {"name": "Unknown Entity", "type": "Topic", "attributes": {"label": "general"}}
    ],
    "relations": []
}

_MOCK_PROFILE = {
    "bio": "A thoughtful observer of the world, interested in technology and culture.",
    "persona": "This individual is a moderate, analytical thinker who values evidence-based reasoning. They tend to consider multiple perspectives before forming an opinion and express themselves clearly and respectfully. They are curious about emerging technologies and their societal impact. In discussions they prefer substantive arguments over emotional appeals. They enjoy reading, following current events, and engaging in constructive debate. Their communication style is measured and articulate, reflecting a background in education and professional development.",
    "age": 32,
    "gender": "female",
    "mbti": "INTJ",
    "country": "US",
    "profession": "Research Analyst",
    "interested_topics": ["Technology", "Science", "Education", "Society"]
}

_MOCK_TIME_CONFIG = {
    "total_simulation_hours": 48,
    "minutes_per_round": 60,
    "agents_per_hour_min": 3,
    "agents_per_hour_max": 30,
    "peak_hours": [19, 20, 21, 22],
    "off_peak_hours": [0, 1, 2, 3, 4, 5],
    "morning_hours": [6, 7, 8],
    "work_hours": [9, 10, 11, 12, 13, 14, 15, 16, 17, 18],
    "reasoning": "Standard 48-hour simulation with typical social media activity patterns."
}

_MOCK_EVENT_CONFIG = {
    "hot_topics": ["technology", "society", "innovation"],
    "narrative_direction": "Neutral exploration of current developments in technology and their societal implications.",
    "initial_posts": [
        {"content": "What do you all think about the latest developments in AI? I'm curious about the practical applications.", "poster_type": "Person"},
        {"content": "I've been reading about new approaches to sustainable technology. Some really promising ideas out there.", "poster_type": "Person"},
    ],
    "reasoning": "Chose broadly engaging topics that can generate diverse discussion."
}

_MOCK_AGENT_CONFIGS = {
    "agent_configs": [
        {
            "agent_id": 0,
            "activity_level": 0.6,
            "posts_per_hour": 0.3,
            "comments_per_hour": 0.8,
            "active_hours": [9, 10, 11, 18, 19, 20, 21, 22],
            "response_delay_min": 3,
            "response_delay_max": 30,
            "sentiment_bias": 0.0,
            "stance": "neutral",
            "influence_weight": 1.0,
        }
    ]
}

_MOCK_SUB_QUERIES = {"sub_queries": ["What are the key facts?", "What is the timeline of events?", "Who are the main actors involved?"]}

_MOCK_SELECTED_INDICES = {"selected_indices": [0], "reasoning": "Selected the most relevant entity based on available context."}

_MOCK_INTERVIEW_QUESTIONS = {"questions": ["What is your perspective on this topic?", "Can you describe the key events?", "What do you think the impact will be?"]}

_MOCK_REPORT_OUTLINE = {
    "title": "Analysis Report",
    "summary": "A comprehensive analysis of the topic based on available data.",
    "sections": [
        {"title": "Background", "description": "Overview of the topic and context."},
        {"title": "Key Findings", "description": "Main findings from the analysis."},
        {"title": "Conclusions", "description": "Summary and implications."},
    ]
}

_JSON_RESPONSES = {
    "ontology": _MOCK_ONTOLOGY,
    "ner": _MOCK_NER,
    "profile": _MOCK_PROFILE,
    "time_config": _MOCK_TIME_CONFIG,
    "event_config": _MOCK_EVENT_CONFIG,
    "agent_configs": _MOCK_AGENT_CONFIGS,
    "sub_queries": _MOCK_SUB_QUERIES,
    "selected_indices": _MOCK_SELECTED_INDICES,
    "interview_questions": _MOCK_INTERVIEW_QUESTIONS,
    "report_outline": _MOCK_REPORT_OUTLINE,
}

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    data = request.get_json(force=True)
    messages = data.get("messages", [])
    model = data.get("model", "qwen2.5:0.5b")
    is_json_mode = (
        data.get("response_format", {}).get("type") == "json_object"
    )

    # Build response content
    if is_json_mode:
        intent = _detect_json_intent(messages)
        payload = _JSON_RESPONSES.get(intent, {"result": "ok", "status": "success"})
        content = json.dumps(payload)
    else:
        # Plain text response — echo back something reasonable
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = m.get("content", "")
                break
        content = (
            "Based on the information provided, here is a brief analysis: "
            "The key points have been noted and considered. "
            "The situation appears straightforward and the available evidence "
            "supports a balanced perspective on this matter."
        )

    # Estimate token counts
    prompt_tokens = sum(len(m.get("content", "").split()) for m in messages)
    completion_tokens = len(content.split())

    return jsonify({
        "id": _make_completion_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    })


@app.route("/api/embed", methods=["POST"])
def ollama_embed():
    """Ollama-compatible /api/embed endpoint."""
    data = request.get_json(force=True)
    texts = data.get("input", [])
    if isinstance(texts, str):
        texts = [texts]
    embeddings = [_deterministic_embedding(t) for t in texts]
    return jsonify({"embeddings": embeddings})


# Legacy endpoint some Ollama clients use
@app.route("/api/embeddings", methods=["POST"])
def ollama_embeddings_legacy():
    """Legacy /api/embeddings endpoint (single text)."""
    data = request.get_json(force=True)
    prompt = data.get("prompt", "")
    embedding = _deterministic_embedding(prompt)
    return jsonify({"embedding": embedding})


@app.route("/api/tags", methods=["GET"])
def ollama_tags():
    """Ollama-compatible model listing."""
    now = "2026-06-17T00:00:00Z"
    return jsonify({
        "models": [
            {
                "name": "qwen2.5:0.5b",
                "modified_at": now,
                "size": 500_000_000,
                "digest": "abcdef1234567890",
                "details": {
                    "format": "gguf",
                    "family": "qwen2",
                    "parameter_size": "0.5B",
                    "quantization_level": "Q4_K_M",
                },
            },
            {
                "name": "nomic-embed-text",
                "modified_at": now,
                "size": 274_000_000,
                "digest": "fedcba0987654321",
                "details": {
                    "format": "gguf",
                    "family": "nomic-bert",
                    "parameter_size": "137M",
                    "quantization_level": "F16",
                },
            },
        ]
    })


# Health / root
@app.route("/", methods=["GET"])
def root():
    return "Ollama is running"


@app.route("/api/version", methods=["GET"])
def version():
    return jsonify({"version": "0.9.0-mock"})


if __name__ == "__main__":
    print("Starting Mock LLM Server on port 11434...")
    print("Endpoints:")
    print("  POST /v1/chat/completions  — OpenAI chat completions")
    print("  POST /api/embed            — Ollama embeddings (768-d)")
    print("  GET  /api/tags             — Ollama model list")
    app.run(host="0.0.0.0", port=11434, debug=False)
