"""Small amount of CSS on top of the Streamlit theme in .streamlit/config.toml.

All CSS here is static - no user-provided text is ever injected into HTML.
"""
import streamlit as st

_CSS = """
<style>
.block-container { padding-top: 1.5rem; max-width: 1280px; }
div[data-testid="stMetric"] {
    background: var(--secondary-background-color, #111827);
    border: 1px solid rgba(148,163,184,.25);
    border-radius: 12px; padding: .9rem 1.1rem;
}
div[data-testid="stMetricLabel"] p { font-size: .72rem; letter-spacing: .08em; text-transform: uppercase; opacity: .75; }
.rca-brand { font-size: 1.9rem; font-weight: 800; letter-spacing: -.5px;
    background: linear-gradient(135deg,#00d4ff,#7c3aed); -webkit-background-clip: text;
    -webkit-text-fill-color: transparent; }
.rca-tag { font-size: .72rem; letter-spacing: .18em; text-transform: uppercase; opacity: .6; margin-bottom: .6rem; }
</style>
"""


def apply_theme() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def render_header() -> None:
    st.markdown('<div class="rca-brand">IntelliRCA</div>', unsafe_allow_html=True)
    st.markdown('<div class="rca-tag">Intelligent root-cause analysis for business KPIs</div>', unsafe_allow_html=True)
