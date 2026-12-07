import html
import logging
import os
import re
from collections import Counter

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


LOGGER = logging.getLogger(__name__)
MAX_REVIEWS = 500
MAX_REVIEW_LENGTH = 500
BATCH_SIZE = 32
MIXED_SEGMENT_CONFIDENCE = 0.60
TOPIC_THRESHOLD_DEFAULT = 0.30
SENTIMENT_MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
SENTIMENT_LABELS = ("POSITIVE", "NEGATIVE")
TOPIC_DESCRIPTIONS = (
    "waiting time: long waits, delays, queues, and time before appointments",
    "doctor and treatment: doctors, diagnosis, procedures, treatment, and medical explanations",
    "nursing care: nurses, bedside care, attentiveness, and help from nursing staff",
    "billing and cost: bills, charges, insurance, payments, and treatment costs",
    "cleanliness and hygiene: clean rooms, bathrooms, linens, and infection control",
    "food and canteen: meals, food quality, dietary options, and cafeteria service",
    "pharmacy: prescriptions, medicines, dosage, and pharmacy service",
    "facilities and equipment: hospital buildings, rooms, lifts, ramps, and medical equipment",
    "staff behaviour: courtesy, communication, respect, and staff helpfulness",
    "appointment and booking: scheduling, booking, registration, and appointment access",
)
TOPIC_NAMES = tuple(description.split(":", 1)[0] for description in TOPIC_DESCRIPTIONS)
OTHER_TOPIC = "Other"
COST_POSITIVE_DESCRIPTIONS = (
    "affordable care",
    "inexpensive treatment",
    "cheap hospital",
    "low medical cost",
    "reasonable bill",
)
COST_NEGATIVE_DESCRIPTIONS = (
    "expensive care",
    "costly treatment",
    "high hospital price",
    "excessive medical cost",
    "unreasonable bill",
)
COST_SENTIMENT_MARGIN = 0.12
COST_POSITIVE_PATTERN = re.compile(
    r"\b(?:cheap|inexpensive|affordable|budget[- ]friendly|low[- ](?:cost|priced?|price)|"
    r"reasonable(?:ly)?(?: priced?)?|nominal|economical)\b",
    re.IGNORECASE,
)
COST_NEGATIVE_PATTERN = re.compile(
    r"\b(?:expensive|costly|high[- ](?:cost|priced?|price)|overpriced|unaffordable|"
    r"exorbitant|excessive|outrageous)\b",
    re.IGNORECASE,
)
APPOINTMENT_POSITIVE_PATTERN = re.compile(
    r"\b(?:started\s+(?:on\s+)?time|on[- ]time|punctual|prompt|quick(?:ly)?\s+"
    r"(?:registration|check[- ]in|booking|appointment)|fast(?:\s+\w+){0,2}\s+"
    r"(?:registration|check[- ]in|booking)|easy(?:\s+\w+){0,2}\s+booking|"
    r"registration\s+was\s+(?:quick|fast|easy|smooth)|booking\s+was\s+"
    r"(?:quick|fast|easy|smooth))\b",
    re.IGNORECASE,
)
APPOINTMENT_NEGATIVE_PATTERN = re.compile(
    r"\b(?:started?\s+late|delayed|delay(?:ed)?|long\s+(?:wait|waiting)|"
    r"(?:waiting|wait)\s+(?:two|three|four|\d+)\s+(?:hour|minute)s?|"
    r"(?:slow|lengthy|long)\s+(?:registration|check[- ]in|booking)|"
    r"(?:registration|check[- ]in|booking)\s+(?:was\s+)?(?:slow|lengthy|long))\b",
    re.IGNORECASE,
)
SENTIMENT_SEGMENT_SPLITTER = re.compile(
    r"(?<=[.!?])\s+|\s+\b(?:but|however|although|though|yet|while)\b,?\s+|;\s*",
    re.IGNORECASE,
)
SENTENCE_SPLITTER = re.compile(r"(?<=[.!?])\s+")
SAMPLE_REVIEWS = (
    "I waited almost two hours past my appointment time and nobody explained the delay.",
    "The doctor listened carefully and explained my treatment in a way I could understand.",
    "The nurses were kind, attentive, and checked on me regularly overnight.",
    "The final bill included several charges that nobody had explained beforehand.",
    "My room and bathroom were clean, and the cleaning team was thorough.",
    "The lunch arrived cold and there were very few options to choose from.",
    "The pharmacy filled my prescription quickly and the pharmacist explained the dosage.",
    "The wheelchair ramp was blocked and one of the lifts was out of service.",
    "The receptionist was dismissive when I asked where to go for my appointment.",
    "Booking online was simple and I received a helpful reminder the day before.",
    "We arrived on time but waited over an hour before anyone called us in.",
    "My consultant was patient, answered every question, and discussed the next steps.",
    "A nurse responded quickly when I needed help and treated me with respect.",
    "The waiting area bins were full and the floor did not look clean.",
    "The cafeteria staff were friendly and the food was fresh and reasonably priced.",
)

st.set_page_config(
    page_title="Healthcare Review Analyzer",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def load_sentiment_resources():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    cpu_count = os.cpu_count()
    if cpu_count:
        torch.set_num_threads(cpu_count)

    tokenizer = AutoTokenizer.from_pretrained(SENTIMENT_MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL_ID)
    model.to("cpu")
    model.eval()
    try:
        model = torch.quantization.quantize_dynamic(
            model,
            {torch.nn.Linear},
            dtype=torch.qint8,
        )
        model.eval()
    except Exception:
        LOGGER.warning(
            "Dynamic sentiment-model quantization was unavailable; using the regular model.",
            exc_info=True,
        )
    return tokenizer, model, torch


@st.cache_data(show_spinner=False)
def score_sentiment_batch(texts):
    unique_texts = tuple(dict.fromkeys(texts))
    if not unique_texts:
        return {}

    tokenizer, model, torch = load_sentiment_resources()
    id_to_label = {
        int(index): str(label).strip().upper()
        for index, label in model.config.id2label.items()
    }
    if set(id_to_label.values()) != set(SENTIMENT_LABELS):
        raise ValueError("The sentiment model did not provide the expected labels.")

    predictions = {}
    for start in range(0, len(unique_texts), BATCH_SIZE):
        batch = unique_texts[start : start + BATCH_SIZE]
        encoded = tokenizer(
            list(batch),
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        with torch.inference_mode():
            logits = model(**encoded).logits
            probabilities = torch.softmax(logits, dim=-1).cpu().numpy()

        for text, scores in zip(batch, probabilities):
            class_scores = {
                id_to_label[index]: float(score)
                for index, score in enumerate(scores)
            }
            label = max(class_scores, key=class_scores.get)
            predictions[text] = {
                "label": label,
                "confidence": class_scores[label],
                "scores": class_scores,
            }
    return predictions


@st.cache_resource
def load_embedding_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL_ID, device="cpu")


@st.cache_data(show_spinner=False)
def embed_sentence_batch(texts):
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    vectors = load_embedding_model().encode(
        list(texts),
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


@st.cache_data(show_spinner=False)
def calibrate_domain_sentiment(text, prediction):
    if COST_NEGATIVE_PATTERN.search(text):
        confidence = max(0.98, float(prediction["confidence"]))
        return {
            "label": "NEGATIVE",
            "confidence": confidence,
            "scores": {"POSITIVE": 1.0 - confidence, "NEGATIVE": confidence},
        }
    if COST_POSITIVE_PATTERN.search(text):
        confidence = max(0.98, float(prediction["confidence"]))
        return {
            "label": "POSITIVE",
            "confidence": confidence,
            "scores": {"POSITIVE": confidence, "NEGATIVE": 1.0 - confidence},
        }
    if APPOINTMENT_NEGATIVE_PATTERN.search(text):
        confidence = max(0.98, float(prediction["confidence"]))
        return {
            "label": "NEGATIVE",
            "confidence": confidence,
            "scores": {"POSITIVE": 1.0 - confidence, "NEGATIVE": confidence},
        }
    if APPOINTMENT_POSITIVE_PATTERN.search(text):
        confidence = max(0.98, float(prediction["confidence"]))
        return {
            "label": "POSITIVE",
            "confidence": confidence,
            "scores": {"POSITIVE": confidence, "NEGATIVE": 1.0 - confidence},
        }

    all_texts = (
        text,
        *COST_POSITIVE_DESCRIPTIONS,
        *COST_NEGATIVE_DESCRIPTIONS,
    )
    vectors = embed_sentence_batch(all_texts)
    text_vector = vectors[0]
    positive_vectors = vectors[1 : 1 + len(COST_POSITIVE_DESCRIPTIONS)]
    negative_vectors = vectors[
        1 + len(COST_POSITIVE_DESCRIPTIONS) :
    ]
    positive_score = float(
        np.max(positive_vectors @ text_vector)
        if len(positive_vectors)
        else 0.0
    )
    negative_score = float(
        np.max(negative_vectors @ text_vector)
        if len(negative_vectors)
        else 0.0
    )
    margin = positive_score - negative_score

    if margin >= COST_SENTIMENT_MARGIN:
        confidence = min(1.0, max(float(prediction["confidence"]), positive_score))
        return {
            "label": "POSITIVE",
            "confidence": confidence,
            "scores": {"POSITIVE": confidence, "NEGATIVE": 1.0 - confidence},
        }
    if margin <= -COST_SENTIMENT_MARGIN:
        confidence = min(1.0, max(float(prediction["confidence"]), negative_score))
        return {
            "label": "NEGATIVE",
            "confidence": confidence,
            "scores": {"POSITIVE": 1.0 - confidence, "NEGATIVE": confidence},
        }
    return prediction


@st.cache_data(show_spinner=False)
def get_topic_embeddings():
    return embed_sentence_batch(TOPIC_DESCRIPTIONS)


@st.cache_data(show_spinner=False)
def assign_topics(sentence_embeddings, topic_embeddings, threshold):
    similarities = np.asarray(sentence_embeddings) @ np.asarray(topic_embeddings).T
    if similarities.size == 0:
        return tuple()
    best_indices = np.argmax(similarities, axis=1)
    best_scores = similarities[np.arange(len(best_indices)), best_indices]
    return tuple(
        (
            TOPIC_NAMES[index] if score >= threshold else OTHER_TOPIC,
            float(score),
        )
        for index, score in zip(best_indices, best_scores)
    )


def split_sentiment_segments(review):
    return [
        segment.strip(" ,\t\r\n")
        for segment in SENTIMENT_SEGMENT_SPLITTER.split(review.strip())
        if segment.strip(" ,\t\r\n")
    ]


def split_topic_sentences(review):
    return [
        sentence.strip()
        for sentence in SENTENCE_SPLITTER.split(review.strip())
        if sentence.strip()
    ]


def get_sentiment_predictions(texts):
    text_cache = st.session_state.setdefault("sentiment_scores_by_text", {})
    unique_texts = tuple(dict.fromkeys(texts))
    missing_texts = tuple(text for text in unique_texts if text not in text_cache)
    if missing_texts:
        text_cache.update(score_sentiment_batch(missing_texts))
    return {
        text: calibrate_domain_sentiment(text, text_cache[text])
        for text in unique_texts
    }


def parse_reviews(values):
    reviews = [str(value).strip() for value in values if str(value).strip()]
    if not reviews:
        return None, "Enter or upload at least one review."
    if len(reviews) > MAX_REVIEWS:
        return None, f"Use {MAX_REVIEWS} reviews or fewer."
    long_reviews = [
        index
        for index, review in enumerate(reviews, start=1)
        if len(review) > MAX_REVIEW_LENGTH
    ]
    if long_reviews:
        examples = ", ".join(str(index) for index in long_reviews[:5])
        more = " and more" if len(long_reviews) > 5 else ""
        return (
            None,
            f"Keep each review to {MAX_REVIEW_LENGTH} characters or fewer. "
            f"Shorten review(s) {examples}{more}.",
        )
    return reviews, None


def analyze_reviews(reviews, include_topics, status=None):
    review_segments = []
    topic_sentences = []
    all_texts = []
    for review_index, review in enumerate(reviews):
        segments = [
            segment
            for segment in split_sentiment_segments(review)
            if len(segment.split()) >= 3
        ]
        sentences = split_topic_sentences(review) if include_topics else []
        review_segments.append(segments)
        topic_sentences.append(sentences)
        all_texts.append(review)
        all_texts.extend(segments)
        all_texts.extend(sentences)

    if status is not None:
        status.update(label="Scoring sentiment", state="running")
        status.write("Scoring sentiment")
    predictions = get_sentiment_predictions(all_texts)
    review_results = []
    for review, segments in zip(reviews, review_segments):
        segment_results = [
            {
                "text": segment,
                **predictions[segment],
            }
            for segment in segments
        ]
        positive_segments = [
            item
            for item in segment_results
            if item["label"] == "POSITIVE"
            and item["confidence"] >= MIXED_SEGMENT_CONFIDENCE
        ]
        negative_segments = [
            item
            for item in segment_results
            if item["label"] == "NEGATIVE"
            and item["confidence"] >= MIXED_SEGMENT_CONFIDENCE
        ]
        if positive_segments and negative_segments:
            label = "MIXED"
            confidence = (
                max(item["confidence"] for item in positive_segments)
                + max(item["confidence"] for item in negative_segments)
            ) / 2
        else:
            whole_review = predictions[review]
            label = whole_review["label"]
            confidence = whole_review["confidence"]
            if not segment_results:
                segment_results = [{"text": review, **whole_review}]
        review_results.append(
            {
                "review": review,
                "label": label,
                "confidence": confidence,
                "segments": segment_results,
            }
        )

    topic_records = []
    if include_topics:
        if status is not None:
            status.update(label="Finding topics", state="running")
            status.write("Finding topics")
        for review_index, sentences in enumerate(topic_sentences):
            for sentence in sentences:
                topic_records.append(
                    {
                        "review_index": review_index,
                        "text": sentence,
                        **predictions[sentence],
                    }
                )
        unique_sentences = tuple(dict.fromkeys(record["text"] for record in topic_records))
        unique_embeddings = embed_sentence_batch(unique_sentences)
        embedding_by_text = {
            text: unique_embeddings[index]
            for index, text in enumerate(unique_sentences)
        }
        sentence_embeddings = np.asarray(
            [embedding_by_text[record["text"]] for record in topic_records],
            dtype=np.float32,
        )
    else:
        sentence_embeddings = np.empty((0, 0), dtype=np.float32)

    if status is not None:
        status.update(label="Building summary", state="running")
        status.write("Building summary")
    return {
        "reviews": review_results,
        "topic_records": topic_records,
        "sentence_embeddings": sentence_embeddings,
    }


def build_topic_rows(analysis, topic_threshold):
    assignments = assign_topics(
        analysis["sentence_embeddings"],
        get_topic_embeddings(),
        topic_threshold,
    )
    topics = {
        name: {"mentions": 0, "positive": 0, "negative": 0}
        for name in TOPIC_NAMES + (OTHER_TOPIC,)
    }
    review_topics = [Counter() for _ in analysis["reviews"]]
    for record, (topic, similarity) in zip(analysis["topic_records"], assignments):
        record["topic"] = topic
        record["similarity"] = similarity
        topics[topic]["mentions"] += 1
        topics[topic][record["label"].lower()] += 1
        review_topics[record["review_index"]][topic] += 1

    rows = []
    for topic, counts in topics.items():
        mentions = counts["mentions"]
        if mentions < 3:
            status = "Not enough data"
        elif counts["positive"] >= counts["negative"]:
            status = "Strength"
        else:
            status = "Lagging"
        rows.append(
            {
                "topic": topic,
                **counts,
                "status": status,
                "positive_share": (
                    counts["positive"] / mentions if mentions else 0.0
                ),
                "negative_share": (
                    counts["negative"] / mentions if mentions else 0.0
                ),
            }
        )
    return rows, review_topics


def build_improvement_summary(reviews, topic_threshold):
    complaint_segments = []
    for review_index, review in enumerate(reviews):
        if review["label"] not in {"NEGATIVE", "MIXED"}:
            continue
        for segment in review["segments"]:
            if segment["label"] == "NEGATIVE":
                complaint_segments.append(
                    {
                        "review_index": review_index,
                        "review_label": review["label"],
                        "text": segment["text"],
                        "confidence": float(segment["confidence"]),
                    }
                )

    total_reviews = len(reviews)
    if not complaint_segments:
        return {
            "has_complaints": False,
            "total_reviews": total_reviews,
        }

    unique_segments = tuple(
        dict.fromkeys(segment["text"] for segment in complaint_segments)
    )
    segment_embeddings = embed_sentence_batch(unique_segments)
    embedding_by_text = {
        text: segment_embeddings[index]
        for index, text in enumerate(unique_segments)
    }
    topic_assignments = assign_topics(
        np.asarray(
            [embedding_by_text[segment["text"]] for segment in complaint_segments],
            dtype=np.float32,
        ),
        get_topic_embeddings(),
        topic_threshold,
    )

    topics = {}
    for segment, (topic, _) in zip(complaint_segments, topic_assignments):
        topic_data = topics.setdefault(
            topic,
            {
                "topic": topic,
                "count": 0,
                "negative_review_complaints": 0,
                "mixed_review_complaints": 0,
                "review_indices": set(),
                "quotes": [],
            },
        )
        topic_data["count"] += 1
        topic_data["review_indices"].add(segment["review_index"])
        if segment["review_label"] == "NEGATIVE":
            topic_data["negative_review_complaints"] += 1
        else:
            topic_data["mixed_review_complaints"] += 1
        topic_data["quotes"].append(
            {
                "text": segment["text"],
                "confidence": segment["confidence"],
            }
        )

    complaint_count = len(complaint_segments)
    complaint_review_count = len(
        {segment["review_index"] for segment in complaint_segments}
    )
    ranked_topics = sorted(
        topics.values(),
        key=lambda item: (-item["count"], item["topic"]),
    )
    for topic in ranked_topics:
        topic["share"] = topic["count"] / complaint_count
        topic["priority"] = (
            "High"
            if topic["share"] >= 0.30
            else "Medium"
            if topic["share"] >= 0.15
            else "Low"
        )
        topic["quotes"].sort(
            key=lambda quote: quote["confidence"],
            reverse=True,
        )

    biggest_topic = ranked_topics[0]
    review_share = (
        complaint_review_count / total_reviews if total_reviews else 0.0
    )
    headline = (
        f"{complaint_review_count} of {total_reviews} reviews "
        f"({review_share:.0%}) contain complaints. The biggest problem area is "
        f"{biggest_topic['topic']} ({biggest_topic['count']} complaints)."
    )
    action_items = [
        (
            f"{index}. {topic['topic']}: {topic['count']} of "
            f"{complaint_count} complaints. Review the comments above and "
            "investigate the issues patients reported."
        )
        for index, topic in enumerate(ranked_topics, start=1)
    ]

    report_lines = [
        headline,
        "",
        "Where to improve",
    ]
    for topic in ranked_topics:
        report_lines.extend(
            [
                (
                    f"{topic['topic']}: {topic['count']} of {complaint_count} "
                    f"complaints ({topic['share']:.0%}); priority: "
                    f"{topic['priority']}."
                ),
                (
                    f"From negative reviews: {topic['negative_review_complaints']}; "
                    "from negative parts of mixed reviews: "
                    f"{topic['mixed_review_complaints']}."
                ),
            ]
        )
        report_lines.extend(
            f'  "{quote["text"]}"'
            for quote in topic["quotes"][:3]
        )
    report_lines.extend(["", "What to improve first", *action_items])

    return {
        "has_complaints": True,
        "total_reviews": total_reviews,
        "complaint_count": complaint_count,
        "complaint_review_count": complaint_review_count,
        "headline": headline,
        "topics": ranked_topics,
        "action_items": action_items,
        "report_text": "\n".join(report_lines),
    }


def render_improvement_summary(summary):
    if not summary["has_complaints"]:
        st.markdown(
            '<div class="empty-state">No complaints found in these reviews.</div>',
            unsafe_allow_html=True,
        )
        return

    ranked_topics = summary["topics"]
    major_topics = [topic for topic in ranked_topics if topic["count"] >= 2]
    minor_topics = [topic for topic in ranked_topics if topic["count"] < 2]
    with st.container(border=True):
        st.markdown(
            f'<div class="summary-hero">{html.escape(summary["headline"])}</div>',
            unsafe_allow_html=True,
        )
        st.markdown("#### Where to improve")
        for topic in major_topics:
            share_percent = topic["share"] * 100
            quote_html = "".join(
                f'<li><blockquote>{html.escape(quote["text"])}</blockquote></li>'
                for quote in topic["quotes"][:3]
            )
            st.markdown(
                f"""
                <div class="improvement-topic-card">
                  <div class="improvement-topic-heading">
                    <strong>{html.escape(topic["topic"])}</strong>
                    <span class="priority-badge {topic["priority"].lower()}">
                      {topic["priority"]} priority
                    </span>
                  </div>
                  <div>{topic["count"]} of {summary["complaint_count"]} complaints,
                    {share_percent:.0f}%</div>
                  <div class="complaint-share-track">
                    <div class="complaint-share-fill" style="width:{share_percent:.2f}%"></div>
                  </div>
                  <div class="improvement-source-counts">
                    {topic["negative_review_complaints"]} from negative reviews ·
                    {topic["mixed_review_complaints"]} from negative parts of mixed reviews
                  </div>
                  <ul class="improvement-quotes">{quote_html}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if minor_topics:
            with st.expander("Minor issues", expanded=False):
                for topic in minor_topics:
                    st.markdown(
                        f"- {html.escape(topic['topic'])}: {topic['count']} of "
                        f"{summary['complaint_count']} complaints "
                        f"({topic['share']:.0%}, {topic['priority']} priority)"
                    )

        st.markdown("#### What to improve first")
        st.markdown(
            "<ol class=\"improvement-actions\">"
            + "".join(
                f"<li>{html.escape(action.split('. ', 1)[1])}</li>"
                for action in summary["action_items"]
            )
            + "</ol>",
            unsafe_allow_html=True,
        )
        st.caption("Counts come from the review text. Read the example comments before acting.")
        if summary["total_reviews"] < 5:
            st.caption("Few reviews were analysed, so treat this as a rough guide.")
        st.download_button(
            "Download improvement report (.txt)",
            data=summary["report_text"],
            file_name="improvement-report.txt",
            mime="text/plain",
            key="download_improvement_report",
        )


@st.cache_data(show_spinner=False)
def make_donut_chart(labels):
    counts = Counter(label.title() for label in labels)
    frame = pd.DataFrame(
        {
            "Sentiment": ["Positive", "Negative", "Mixed"],
            "Reviews": [
                counts["Positive"],
                counts["Negative"],
                counts["Mixed"],
            ],
        }
    )
    return (
        alt.Chart(frame)
        .mark_arc(innerRadius=62, outerRadius=105)
        .encode(
            theta=alt.Theta("Reviews:Q"),
            color=alt.Color(
                "Sentiment:N",
                scale=alt.Scale(
                    domain=["Positive", "Negative", "Mixed"],
                    range=["#34734A", "#702B3A", "#B8862B"],
                ),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            tooltip=["Sentiment:N", "Reviews:Q"],
        )
        .properties(height=290)
    )


@st.cache_data(show_spinner=False)
def summarize_sentiments(scored_reviews):
    labels = [label for label, _ in scored_reviews]
    confidences = [confidence for _, confidence in scored_reviews]
    return {
        "total": len(labels),
        "positive": labels.count("POSITIVE"),
        "negative": labels.count("NEGATIVE"),
        "mixed": labels.count("MIXED"),
        "average_confidence": (
            float(np.mean(confidences)) if confidences else 0.0
        ),
    }


def make_topic_chart(topic_rows):
    frame = pd.DataFrame(
        [
            {
                "Topic": row["topic"],
                "Sentiment": "Positive",
                "Mentions": row["positive"],
            }
            for row in topic_rows
            if row["topic"] != OTHER_TOPIC and row["mentions"]
        ]
        + [
            {
                "Topic": row["topic"],
                "Sentiment": "Negative",
                "Mentions": row["negative"],
            }
            for row in topic_rows
            if row["topic"] != OTHER_TOPIC and row["mentions"]
        ]
    )
    if frame.empty:
        return None
    return (
        alt.Chart(frame)
        .mark_bar()
        .encode(
            x=alt.X("Mentions:Q", title="Sentence mentions"),
            y=alt.Y("Topic:N", sort="-x", title=None),
            color=alt.Color(
                "Sentiment:N",
                scale=alt.Scale(
                    domain=["Positive", "Negative"],
                    range=["#34734A", "#702B3A"],
                ),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            tooltip=["Topic:N", "Sentiment:N", "Mentions:Q"],
        )
        .properties(height=max(220, len(frame["Topic"].unique()) * 32))
    )


def show_kpi(label, value, accent):
    st.markdown(
        f"""
        <div class="kpi-card {accent}">
          <div class="kpi-label">{html.escape(label)}</div>
          <div class="kpi-value">{html.escape(str(value))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_topic_table(topic_rows):
    rows = []
    for row in topic_rows:
        status_class = {
            "Strength": "strength",
            "Lagging": "lagging",
            "Not enough data": "not-enough",
        }[row["status"]]
        rows.append(
            "<tr>"
            f"<td>{html.escape(row['topic'])}</td>"
            f"<td>{row['mentions']}</td>"
            f"<td>{row['positive']}</td>"
            f"<td>{row['negative']}</td>"
            f'<td><span class="topic-status {status_class}">'
            f"{html.escape(row['status'])}</span></td>"
            "</tr>"
        )
    return (
        '<div class="table-scroll"><table class="data-table">'
        "<thead><tr><th>Topic</th><th>Mentions</th><th>Positive</th>"
        "<th>Negative</th><th>Status</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def render_single_result(review_result):
    label = review_result["label"]
    segments = review_result["segments"]
    positive = sum(item["label"] == "POSITIVE" for item in segments)
    negative = sum(item["label"] == "NEGATIVE" for item in segments)
    segment_total = positive + negative
    positive_share = positive / segment_total if segment_total else 0.5
    negative_share = 1 - positive_share
    segment_items = []
    for item in segments:
        sentiment_class = item["label"].lower()
        icon = "+" if item["label"] == "POSITIVE" else "−"
        segment_items.append(
            f'<li class="segment-item {sentiment_class}">'
            f'<span class="segment-icon">{icon}</span>'
            f"{html.escape(item['text'])}"
            f'<span class="segment-meta">{item["label"]} · '
            f'{item["confidence"]:.0%}</span></li>'
        )

    mixed_visual = ""
    if label == "MIXED":
        mixed_visual = (
            '<div class="mixed-chip">MIXED</div>'
            '<div class="segment-share-bar">'
            f'<span class="share-positive" style="width:{positive_share:.1%}"></span>'
            f'<span class="share-negative" style="width:{negative_share:.1%}"></span>'
            "</div>"
            '<div class="share-labels">'
            f"<span>Positive {positive_share:.0%}</span>"
            f"<span>Negative {negative_share:.0%}</span></div>"
        )
    result_class = label.lower()
    verdict = "MIXED" if label == "MIXED" else label
    st.markdown(
        f"""
        <div class="single-result {result_class}">
          <div class="verdict-heading">Review result</div>
          <div class="verdict-label">{verdict}</div>
          {mixed_visual}
          <div class="segment-breakdown-title">Segment breakdown</div>
          <ul class="segment-breakdown">{''.join(segment_items)}</ul>
          <div class="single-original">{html.escape(review_result['review'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_from_label(label):
    return {
        "POSITIVE": "positive",
        "NEGATIVE": "negative",
        "MIXED": "mixed",
    }[label]


def load_sample_reviews():
    st.session_state["batch_input_mode"] = "Paste reviews"
    st.session_state["batch_text"] = "\n".join(SAMPLE_REVIEWS)
    st.session_state.pop("batch_results", None)


def clear_batch_input():
    st.session_state["batch_input_mode"] = "Paste reviews"
    st.session_state["batch_text"] = ""
    st.session_state.pop("batch_results", None)


def load_single_example(text):
    st.session_state["single_review_text"] = text
    st.session_state.pop("single_result", None)


st.markdown(
    """
    <style>
    .stApp { background: #FAF9F6; color: #292929; }
    [data-testid="stHeader"] { background: #FAF9F6; }
    .block-container { max-width: 1220px; padding: 1.5rem 1.5rem 3rem; }
    h1, h2, h3, p, label { color: #292929; }
    .hero-band {
        padding: 1.35rem 1.65rem; margin-bottom: 1.1rem; border-radius: 16px;
        background: #4B1F2A; box-shadow: 0 4px 14px rgba(41,41,41,.08);
    }
    .hero-band h1 { margin: 0 0 .4rem; color: #FFFFFF; font-size: clamp(1.65rem,3.5vw,2.2rem); }
    .hero-band p { margin: 0; color: #FFFFFF; }
    .section-title { margin: 1.5rem 0 .8rem; color: #4B1F2A; font-size: 1.4rem; font-weight: 750; }
    .kpi-card {
        min-height: 92px; padding: 1rem 1.1rem; border: 1px solid #E8F2EA;
        border-left: 5px solid #4B1F2A; border-radius: 16px; background: #FFFFFF;
        box-shadow: 0 2px 10px rgba(41,41,41,.05);
    }
    .kpi-card.positive { border-left-color: #34734A; }
    .kpi-card.negative { border-left-color: #702B3A; }
    .kpi-card.mixed { border-left-color: #B8862B; }
    .kpi-label { margin-bottom: .35rem; color: #292929; font-size: .9rem; }
    .kpi-value { color: #292929; font-size: 1.35rem; font-weight: 750; }
    .empty-state {
        margin-top: 1.2rem; padding: 1.5rem; border: 1px dashed #34734A;
        border-radius: 16px; background: #FFFFFF; color: #292929; text-align: center;
    }
    .single-result {
        margin-top: 1rem; padding: 1.1rem 1.2rem; border-left: 6px solid #34734A;
        border-radius: 16px; background: #E8F2EA; color: #292929; line-height: 1.6;
        overflow-wrap: anywhere;
    }
    .single-result.negative { border-left-color: #702B3A; background: #FFFFFF; }
    .single-result.mixed { border-left: 0; background: #FFFFFF; }
    .verdict-heading { color: #4B1F2A; font-weight: 700; }
    .verdict-label { margin: .15rem 0 .5rem; color: #34734A; font-size: 1.7rem; font-weight: 850; }
    .negative .verdict-label { color: #702B3A; }
    .mixed .verdict-label {
        display: inline-block; padding: .18rem .55rem; border-radius: 8px;
        background: linear-gradient(90deg, #34734A 0 50%, #702B3A 50% 100%);
        color: #FFFFFF;
    }
    .mixed-chip {
        display: inline-block; padding: .2rem .7rem; border-radius: 999px;
        background: #B8862B; color: #FFFFFF; font-size: .85rem; font-weight: 800;
    }
    .segment-breakdown-title { margin-top: .8rem; color: #4B1F2A; font-weight: 700; }
    .segment-breakdown { margin: .35rem 0 .7rem; padding: 0; list-style: none; }
    .segment-item {
        margin: .4rem 0; padding: .6rem .7rem; border-radius: 9px;
        background: #E8F2EA; overflow-wrap: anywhere;
    }
    .segment-item.negative { background: #FAF9F6; }
    .segment-icon {
        display: inline-flex; width: 1.45rem; height: 1.45rem; align-items: center;
        justify-content: center; margin-right: .4rem; border-radius: 50%;
        background: #34734A; color: #FFFFFF; font-weight: 800;
    }
    .segment-item.negative .segment-icon { background: #702B3A; }
    .segment-meta { display: block; margin: .2rem 0 0 1.85rem; color: #292929; font-size: .86rem; }
    .segment-share-bar {
        display: flex; height: 14px; overflow: hidden; margin: .7rem 0 .3rem;
        border-radius: 999px; background: #FAF9F6;
    }
    .share-positive { height: 100%; background: #34734A; }
    .share-negative { height: 100%; background: #702B3A; }
    .share-labels { display: flex; justify-content: space-between; gap: .8rem; font-size: .85rem; }
    .single-original { margin-top: .7rem; padding: .8rem; border-radius: 10px; background: #FAF9F6; }
    .summary-hero {
        margin: .25rem 0 1rem; padding: 1rem 1.1rem; border-left: 5px solid #34734A;
        border-radius: 12px; background: #E8F2EA; color: #292929; font-size: 1.05rem; line-height: 1.65;
    }
    .improvement-topic-card {
        margin: .75rem 0; padding: 1rem; border: 1px solid #E8F2EA;
        border-left: 5px solid #702B3A; border-radius: 12px; background: #FFFFFF;
        color: #292929; line-height: 1.55;
    }
    .improvement-topic-heading {
        display: flex; align-items: center; justify-content: space-between;
        gap: .75rem; margin-bottom: .35rem; color: #4B1F2A; font-size: 1.05rem;
    }
    .priority-badge {
        padding: .18rem .55rem; border-radius: 999px;
        font-size: .75rem; font-weight: 750; white-space: nowrap;
    }
    .priority-badge.high { background: #702B3A; color: #FFFFFF; }
    .priority-badge.medium { background: #4B1F2A; color: #FFFFFF; }
    .priority-badge.low { background: #E8F2EA; color: #292929; }
    .complaint-share-track {
        height: 8px; overflow: hidden; margin: .55rem 0;
        border-radius: 999px; background: #FAF9F6;
    }
    .complaint-share-fill { height: 100%; background: #702B3A; }
    .improvement-source-counts { color: #292929; font-size: .86rem; }
    .improvement-quotes { margin: .5rem 0 0; padding-left: 1.15rem; }
    .improvement-quotes blockquote {
        margin: .3rem 0; padding: .45rem .7rem; border-left: 3px solid #702B3A;
        border-radius: 0 8px 8px 0; background: #FAF9F6; overflow-wrap: anywhere;
    }
    .improvement-actions { padding-left: 1.4rem; line-height: 1.7; }
    .topic-status, .result-chip {
        display: inline-block; padding: .22rem .58rem; border-radius: 999px;
        font-size: .78rem; font-weight: 700; white-space: nowrap;
    }
    .topic-status.strength, .result-positive { background: #34734A; color: #FFFFFF; }
    .topic-status.lagging, .result-negative { background: #702B3A; color: #FFFFFF; }
    .topic-status.not-enough { background: #EFEFED; color: #292929; }
    .result-mixed { background: #B8862B; color: #FFFFFF; }
    .data-table { width: 100%; border-collapse: collapse; color: #292929; font-size: .92rem; }
    .table-scroll { overflow-x: auto; border-radius: 12px; }
    .data-table th, .data-table td { padding: .75rem .7rem; border-bottom: 1px solid #E8F2EA; text-align: left; vertical-align: top; }
    .data-table th { background: #FAF9F6; color: #4B1F2A; font-weight: 700; white-space: nowrap; }
    .data-table td { overflow-wrap: anywhere; }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #E8F2EA; border-radius: 16px; background: #FFFFFF;
        box-shadow: 0 2px 10px rgba(41,41,41,.045);
    }
    div[data-testid="stAlert"] { border: 1px solid #E8F2EA; border-radius: 12px; }
    div.stButton > button, div.stFormSubmitButton > button {
        min-height: 2.7rem; border: 1px solid #702B3A; border-radius: 11px;
        background: #FFFFFF; color: #702B3A; white-space: normal;
    }
    div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] {
        border-color: #702B3A; background: #702B3A; color: #FFFFFF;
    }
    div.stButton > button:hover, div.stFormSubmitButton > button:hover {
        border-color: #4B1F2A; background: #E8F2EA; color: #4B1F2A;
    }
    [data-testid="stTabs"] button { color: #4B1F2A; font-weight: 650; }
    @media (max-width: 850px) {
        .block-container { padding: 1rem .85rem 2rem; }
        .hero-band { padding: 1.2rem 1.1rem; }
        [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: .75rem; }
        [data-testid="column"] { min-width: calc(50% - .5rem) !important; flex: 1 1 calc(50% - .5rem) !important; }
    }
    @media (max-width: 480px) {
        [data-testid="column"] { min-width: 100% !important; flex: 1 1 100% !important; }
        .kpi-card { min-height: 80px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-band">
      <h1>Healthcare Review Analyzer</h1>
      <p>Explore patient feedback and identify areas to improve.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

batch_tab, single_tab = st.tabs(["Batch Analysis", "Single Review"])

with batch_tab:
    st.markdown('<div class="section-title">Review input</div>', unsafe_allow_html=True)
    sample_col, clear_col = st.columns([1, 1])
    with sample_col:
        st.button(
            "Load sample reviews",
            on_click=load_sample_reviews,
            width="stretch",
            key="load_sample_reviews",
        )
    with clear_col:
        st.button(
            "Clear",
            on_click=clear_batch_input,
            width="stretch",
            key="clear_batch",
        )

    input_mode = st.radio(
        "Choose how to add reviews",
        ["Paste reviews", "Upload a file"],
        horizontal=True,
        key="batch_input_mode",
    )
    uploaded_file = None
    selected_column = None
    file_error = None
    raw_reviews = []
    with st.form("batch_analysis_form", clear_on_submit=False):
        if input_mode == "Paste reviews":
            batch_text = st.text_area(
                "One review per line",
                placeholder="Paste hospital reviews here, one review per line...",
                height=190,
                key="batch_text",
            )
            raw_reviews = batch_text.splitlines()
        else:
            uploaded_file = st.file_uploader(
                "Upload a UTF-8 .txt or .csv file",
                type=["txt", "csv"],
                key="batch_file",
            )
            if uploaded_file is not None:
                if uploaded_file.name.lower().endswith(".txt"):
                    try:
                        raw_reviews = uploaded_file.getvalue().decode("utf-8-sig").splitlines()
                    except UnicodeDecodeError:
                        file_error = "Save the text file as UTF-8 and try again."
                else:
                    try:
                        csv_data = pd.read_csv(uploaded_file)
                        if len(csv_data.columns) == 0:
                            file_error = "The CSV needs a header row and a review column."
                        else:
                            selected_column = st.selectbox(
                                "Choose the review text column",
                                options=list(csv_data.columns),
                            )
                            raw_reviews = (
                                csv_data[selected_column]
                                .dropna()
                                .astype(str)
                                .tolist()
                            )
                    except (
                        UnicodeDecodeError,
                        pd.errors.EmptyDataError,
                        pd.errors.ParserError,
                        ValueError,
                    ):
                        file_error = "The CSV could not be read. Check that it is valid UTF-8 CSV."
        st.caption(f"Detected reviews: {sum(bool(str(item).strip()) for item in raw_reviews)} / {MAX_REVIEWS}")
        st.caption("Demo only. Do not enter real patient names or personal information.")
        submitted = st.form_submit_button(
            "Analyse Reviews",
            type="primary",
            width="stretch",
        )

    topic_threshold = st.slider(
        "Topic similarity threshold",
        min_value=0.10,
        max_value=0.80,
        value=TOPIC_THRESHOLD_DEFAULT,
        step=0.01,
        help="Sentences below this similarity are assigned to Other.",
        key="topic_similarity_threshold",
    )

    if submitted:
        st.session_state.pop("batch_results", None)
        if file_error:
            st.error(file_error)
        else:
            validated_reviews, validation_error = parse_reviews(raw_reviews)
            if validation_error:
                st.error(validation_error)
            else:
                status = None
                try:
                    with st.status("Reading reviews", expanded=True) as status:
                        status.write("Reading reviews")
                        result = analyze_reviews(
                            validated_reviews,
                            include_topics=True,
                            status=status,
                        )
                        st.session_state["batch_results"] = result
                        status.update(
                            label="Analysis complete",
                            state="complete",
                            expanded=False,
                        )
                except (ImportError, OSError, RuntimeError, ValueError):
                    LOGGER.exception("Batch analysis failed.")
                    if status is not None:
                        status.update(label="Analysis failed", state="error")
                    st.error("Analysis could not be completed. Check the app logs for details.")

    batch_results = st.session_state.get("batch_results")
    if batch_results:
        topic_rows, review_topics = build_topic_rows(
            batch_results,
            topic_threshold,
        )
        reviews = batch_results["reviews"]
        sentiment_summary = summarize_sentiments(
            tuple((item["label"], item["confidence"]) for item in reviews)
        )

        st.markdown('<div class="section-title">Batch overview</div>', unsafe_allow_html=True)
        kpi_columns = st.columns(5)
        kpis = (
            ("Total", sentiment_summary["total"], ""),
            ("Positive", sentiment_summary["positive"], "positive"),
            ("Negative", sentiment_summary["negative"], "negative"),
            ("Mixed", sentiment_summary["mixed"], "mixed"),
            ("Average confidence", f"{sentiment_summary['average_confidence']:.1%}", ""),
        )
        for column, (label, value, accent) in zip(kpi_columns, kpis):
            with column:
                show_kpi(label, value, accent)

        chart_col, topic_col = st.columns([1, 1.35])
        with chart_col:
            st.markdown('<div class="section-title">Sentiment mix</div>', unsafe_allow_html=True)
            st.altair_chart(
                make_donut_chart(tuple(item["label"] for item in reviews)),
                width="stretch",
            )
        with topic_col:
            st.markdown('<div class="section-title">Topic breakdown</div>', unsafe_allow_html=True)
            topic_chart = make_topic_chart(topic_rows)
            if topic_chart is not None:
                st.altair_chart(topic_chart, width="stretch")

        st.markdown('<div class="section-title">Review results</div>', unsafe_allow_html=True)
        result_filter = st.selectbox(
            "Filter results",
            ["All", "Positive", "Negative", "Mixed"],
            key="batch_result_filter",
        )
        filtered_reviews = [
            (index, item)
            for index, item in enumerate(reviews)
            if result_filter == "All" or item["label"].title() == result_filter
        ]
        table_rows = []
        for review_index, item in filtered_reviews:
            topics = ", ".join(
                topic
                for topic, _ in review_topics[review_index].most_common()
                if topic != OTHER_TOPIC
            )
            table_rows.append(
                "<tr>"
                f"<td>{html.escape(item['review'])}</td>"
                f'<td><span class="result-chip result-{status_from_label(item["label"])}">'
                f"{item['label']}</span></td>"
                f"<td>{item['confidence']:.1%}</td>"
                f"<td>{html.escape(topics or OTHER_TOPIC)}</td>"
                "</tr>"
            )
        st.markdown(
            '<div class="table-scroll"><table class="data-table">'
            "<thead><tr><th>Review</th><th>Result</th><th>Confidence</th>"
            "<th>Topics</th></tr></thead>"
            f"<tbody>{''.join(table_rows)}</tbody></table></div>",
            unsafe_allow_html=True,
        )
        st.markdown('<div class="section-title">Improvement Summary</div>', unsafe_allow_html=True)
        improvement_summary = build_improvement_summary(reviews, topic_threshold)
        render_improvement_summary(improvement_summary)
    else:
        st.markdown(
            '<div class="empty-state">Paste reviews above or load sample reviews to begin.</div>',
            unsafe_allow_html=True,
        )

with single_tab:
    st.markdown('<div class="section-title">Analyse one review</div>', unsafe_allow_html=True)
    with st.form("single_review_form", clear_on_submit=False):
        single_text = st.text_input(
            "Patient review",
            placeholder="Type or paste one review on a single line...",
            key="single_review_text",
        )
        analyse_single = st.form_submit_button(
            "Analyse",
            type="primary",
            width="stretch",
        )
    st.caption("Demo only. Do not enter real patient names or personal information.")

    if analyse_single:
        st.session_state.pop("single_result", None)
        validated_reviews, validation_error = parse_reviews([single_text])
        if validation_error:
            st.error(validation_error)
        else:
            status = None
            try:
                with st.status("Reading reviews", expanded=True) as status:
                    status.write("Reading reviews")
                    result = analyze_reviews(
                        validated_reviews,
                        include_topics=False,
                        status=status,
                    )
                    st.session_state["single_result"] = result["reviews"][0]
                    status.update(
                        label="Analysis complete",
                        state="complete",
                        expanded=False,
                    )
            except (ImportError, OSError, RuntimeError, ValueError):
                LOGGER.exception("Single-review analysis failed.")
                if status is not None:
                    status.update(label="Analysis failed", state="error")
                st.error("Analysis could not be completed. Check the app logs for details.")

    single_result = st.session_state.get("single_result")
    if single_result:
        render_single_result(single_result)

    st.markdown('<div class="section-title">Example reviews</div>', unsafe_allow_html=True)
    examples = (
        "The doctor took time to listen and explained every step clearly.",
        "The nurses were kind, attentive, and made me feel comfortable.",
        "I waited for hours without any updates from the staff.",
        "The room was dirty and the billing process was confusing.",
        "The doctor was kind, but the waiting time was terrible.",
        "Nurses were attentive, although the room was not clean.",
    )
    for start in range(0, len(examples), 2):
        columns = st.columns(2)
        for column, example_index in zip(columns, range(start, start + 2)):
            with column:
                st.button(
                    examples[example_index],
                    key=f"single_example_{example_index}",
                    on_click=load_single_example,
                    args=(examples[example_index],),
                    width="stretch",
                )
