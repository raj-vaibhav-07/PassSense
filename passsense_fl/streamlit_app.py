"""Local Streamlit interface for comparing PassSense scoring methods."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import streamlit as st

from passsense_fl.api import LstmScorer, PROJECT_ROOT, _zxcvbn_score


def _checkpoint_from_environment(variable: str, default: Path) -> Path:
    """Resolve a local checkpoint without accepting a browser-supplied path."""
    value = os.getenv(variable)
    return Path(value).expanduser() if value else default


@st.cache_resource(show_spinner="Loading local model checkpoints…")
def load_scorers() -> tuple[LstmScorer, LstmScorer]:
    """Load once; do not default to an incomplete federated artifact."""
    central = LstmScorer(
        "centralized_lstm",
        _checkpoint_from_environment(
            "PASSENSE_CENTRAL_CHECKPOINT", PROJECT_ROOT / "artifacts/central/best.pt"
        ),
    )
    federated = LstmScorer(
        "federated_lstm",
        _checkpoint_from_environment(
            "PASSENSE_FEDERATED_CHECKPOINT",
            PROJECT_ROOT / "artifacts/federated/final.pt",
        ),
    )
    central.load()
    federated.load()
    return central, federated


def _format_guesses(value: float) -> str:
    for divisor, suffix in (
        (1e12, "trillion"),
        (1e9, "billion"),
        (1e6, "million"),
        (1e3, "thousand"),
    ):
        if value >= divisor:
            return f"{value / divisor:.2f} {suffix}"
    return f"{value:.0f}"


def _render_card(
    *,
    accent: str,
    badge: str,
    title: str,
    description: str,
    label: str,
    value: str,
    detail: str,
    meter_percent: int | None = None,
) -> None:
    """Render controlled values only; a submitted password is never interpolated."""
    meter = ""
    if meter_percent is not None:
        meter = (
            '<div class="meter" aria-label="zxcvbn strength">'
            f'<span style="width: {meter_percent}%"></span></div>'
        )
    st.markdown(
        f"""
        <section class="model-card {accent}">
          <div class="card-topline"><span class="card-badge">{badge}</span><span class="ready-dot">READY</span></div>
          <h3>{title}</h3>
          <p class="card-description">{description}</p>
          <div class="value-label">{label}</div>
          <div class="value">{value}</div>
          {meter}
          <p class="card-detail">{detail}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def _render_unavailable_card(title: str, detail: str) -> None:
    st.markdown(
        f"""
        <section class="model-card unavailable">
          <div class="card-topline"><span class="card-badge">LSTM</span><span class="unavailable-dot">UNAVAILABLE</span></div>
          <h3>{title}</h3>
          <p class="card-description">Character-level predictability signal</p>
          <div class="unavailable-message">{detail}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def _show_zxcvbn(result: dict[str, Any]) -> None:
    score = int(result["score"])
    _render_card(
        accent="zxcvbn-card",
        badge="BASELINE",
        title="zxcvbn",
        description="Heuristic estimate of offline password guesses.",
        label="ESTIMATED GUESSES",
        value=_format_guesses(float(result["estimated_guesses"])),
        detail=f"Strength {score}/4  •  log₁₀ guesses {result['guesses_log10']:.2f}",
        meter_percent=(score + 1) * 20,
    )


def _show_lstm(title: str, result: dict[str, Any], badge: str) -> None:
    if result["status"] == "ready":
        _render_card(
            accent="lstm-card",
            badge=badge,
            title=title,
            description="Character-level predictability; not a password rank.",
            label="AVERAGE NEGATIVE LOG-LIKELIHOOD",
            value=f"{result['average_negative_log_likelihood']:.3f}",
            detail=(
                "Lower = more predictable to this model  •  "
                f"log probability {result['log_probability']:.2f}"
            ),
        )
    elif result["status"] == "unsupported_input":
        _render_unavailable_card(title, "Use printable ASCII with 4–30 characters.")
    else:
        _render_unavailable_card(title, "Verified checkpoint not loaded.")


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
          .stApp {background:radial-gradient(circle at 10% 0%,rgba(37,99,235,.22),transparent 30rem),radial-gradient(circle at 95% 4%,rgba(139,92,246,.16),transparent 26rem),#07111f;color:#e8eefb}
          .block-container {max-width:1180px;padding-top:3.4rem;padding-bottom:4rem}
          [data-testid="stHeader"] {background:transparent}
          .hero {margin-bottom:1.4rem}.eyebrow {color:#7dd3fc;font-size:.75rem;font-weight:800;letter-spacing:.14em;margin-bottom:.8rem}
          .hero h1 {font-size:clamp(2.5rem,5vw,4.4rem);line-height:1;letter-spacing:-.06em;margin:0;color:#f8fbff}.hero h1 span {color:#7dd3fc}
          .hero p {max-width:680px;color:#b5c4dd;font-size:1.08rem;line-height:1.65;margin:1rem 0 0}
          .notice {border-left:3px solid #38bdf8;background:rgba(14,30,52,.78);border-radius:0 12px 12px 0;color:#c8d6eb;padding:.85rem 1rem;margin:1.4rem 0}.notice strong {color:#f8fbff}
          [data-testid="stForm"] {background:rgba(11,27,47,.86);border:1px solid rgba(125,211,252,.22);border-radius:18px;padding:1.25rem 1.15rem .5rem;box-shadow:0 18px 44px rgba(0,0,0,.25)}
          [data-testid="stTextInput"] label {color:#d7e3f4!important;font-weight:650}[data-testid="stTextInput"] input {background:#07111f!important;border:1px solid #31445f!important;border-radius:10px!important;color:#f8fbff!important}[data-testid="stTextInput"] input::placeholder {color:#7587a3!important}
          div.stButton>button,div[data-testid="stFormSubmitButton"]>button {background:linear-gradient(120deg,#0284c7,#6366f1)!important;border:0!important;border-radius:10px!important;box-shadow:0 8px 24px rgba(37,99,235,.28);color:white!important;font-weight:750!important;padding:.58rem 1.2rem!important}
          .availability {display:flex;flex-wrap:wrap;gap:.55rem;margin:1.15rem 0 1.5rem}.chip {border:1px solid rgba(74,222,128,.28);background:rgba(34,197,94,.10);border-radius:999px;color:#a7f3d0;font-size:.82rem;padding:.35rem .7rem}.chip.off {border-color:rgba(251,146,60,.35);background:rgba(249,115,22,.11);color:#fed7aa}
          .model-card {height:100%;min-height:310px;border-radius:18px;border:1px solid #293d59;background:linear-gradient(145deg,rgba(18,38,65,.96),rgba(9,23,41,.96));box-shadow:0 15px 34px rgba(0,0,0,.20);box-sizing:border-box;padding:1.25rem}.zxcvbn-card {border-top:3px solid #38bdf8}.lstm-card {border-top:3px solid #a78bfa}.unavailable {border-top:3px solid #fb923c}
          .card-topline {display:flex;align-items:center;justify-content:space-between;gap:.5rem}.card-badge {border-radius:999px;background:rgba(125,211,252,.13);color:#7dd3fc;font-size:.67rem;font-weight:800;letter-spacing:.08em;padding:.3rem .52rem}.ready-dot,.unavailable-dot {font-size:.66rem;font-weight:800;letter-spacing:.06em;color:#86efac}.unavailable-dot {color:#fdba74}
          .model-card h3 {color:#f7fbff;font-size:1.35rem;letter-spacing:-.025em;margin:1rem 0 .4rem}.card-description {color:#afbed3;font-size:.89rem;line-height:1.5;min-height:2.8rem;margin:0 0 1.2rem}.value-label {color:#7f96b6;font-size:.7rem;font-weight:750;letter-spacing:.08em}.value {color:#f7fbff;font-size:clamp(1.7rem,2.8vw,2.35rem);font-weight:800;letter-spacing:-.045em;margin:.32rem 0 .85rem;overflow-wrap:anywhere}.meter {background:#152840;border-radius:999px;height:8px;margin:.4rem 0 1rem;overflow:hidden}.meter span {display:block;height:100%;border-radius:inherit;background:linear-gradient(90deg,#0ea5e9,#818cf8)}.card-detail {color:#a8b8ce;font-size:.82rem;line-height:1.6;margin:0}.unavailable-message {border:1px dashed #6c553d;border-radius:10px;color:#fdba74;margin-top:1.4rem;padding:.9rem;font-size:.9rem}.footnote {border-top:1px solid #233751;color:#98a9c2;font-size:.9rem;line-height:1.65;margin-top:2.1rem;padding-top:1.2rem}
          @media (max-width:750px) {.block-container {padding-top:2.1rem}.model-card {min-height:0;margin-bottom:.8rem}}
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="PassSense", page_icon="🔐", layout="wide")
    _inject_styles()
    central, federated = load_scorers()
    st.markdown(
        """
        <div class="hero"><div class="eyebrow">PASSWORD RESEARCH DEMONSTRATOR</div><h1>Pass<span>Sense</span></h1><p>Compare three complementary signals for password guessability: a heuristic baseline, a centralized LSTM, and a privacy-preserving federated LSTM.</p></div>
        <div class="notice"><strong>Demo mode only.</strong> Use a made-up password. It is scored in memory for this request and is not intentionally stored or logged by this application.</div>
        """,
        unsafe_allow_html=True,
    )
    with st.form("score-form", clear_on_submit=True):
        password = st.text_input("Enter a demo password to analyse", type="password", max_chars=128, placeholder="Do not enter a real password")
        submitted = st.form_submit_button("Analyse with all three models")
    central_chip = "Centralized LSTM ready" if central.available else "Centralized LSTM unavailable"
    federated_chip = "Federated LSTM ready" if federated.available else "Federated LSTM unavailable"
    central_class = "chip" if central.available else "chip off"
    federated_class = "chip" if federated.available else "chip off"
    st.markdown(f'<div class="availability"><span class="chip">zxcvbn ready</span><span class="{central_class}">{central_chip}</span><span class="{federated_class}">{federated_chip}</span></div>', unsafe_allow_html=True)
    if not submitted:
        return
    if not password:
        st.warning("Enter a non-empty demo password.")
        return
    zxcvbn_result = _zxcvbn_score(password)
    central_result = central.score(password)
    federated_result = federated.score(password)
    del password
    col_zxcvbn, col_central, col_federated = st.columns(3, gap="medium")
    with col_zxcvbn:
        _show_zxcvbn(zxcvbn_result)
    with col_central:
        _show_lstm("Centralized LSTM", central_result, "CENTRALIZED")
    with col_federated:
        _show_lstm("Federated LSTM", federated_result, "FEDERATED")
    st.markdown("""<div class="footnote"><strong>How to read this:</strong> zxcvbn estimates a number of guesses. The LSTMs report model-specific character predictability, not a guess count or password rank. Compare each LSTM value only within that model; lower negative log-likelihood means the sequence appeared more predictable to it.</div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
