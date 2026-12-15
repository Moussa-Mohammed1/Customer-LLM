import os
import time

import streamlit as st
from openai import OpenAI

DEFAULT_VLLM_URL = os.getenv("VLLM_API_BASE", "http://localhost:8000/v1")
DEFAULT_MODEL = os.getenv("VLLM_MODEL", "Moussa-Mohammed/qwen2.5-1.5b-customer-support")
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, accurate, and polite e-commerce customer support assistant. "
    "Help customers with orders, payments, refunds, shipping, and account management."
)

st.set_page_config(page_title="Customer Support LLM", page_icon="🛍️", layout="wide")
st.title("🛍️ E-Commerce Customer Support Assistant")
st.caption("Fine-tuned Qwen2.5-1.5B-Instruct (LoRA) served via vLLM")

with st.sidebar:
    st.header("⚙️ Settings")
    vllm_url = st.text_input("vLLM API Base URL", value=DEFAULT_VLLM_URL)
    model_name = st.text_input("Model Name", value=DEFAULT_MODEL)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    max_tokens = st.slider("Max New Tokens", 64, 512, 256, 32)
    system_prompt = st.text_area("System Prompt", value=DEFAULT_SYSTEM_PROMPT, height=110)

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("Quick Test Prompts")
    sample_prompts = [
        "I placed order #84920 two days ago and it still says processing. How can I cancel it?",
        "I received a damaged product in my package. How do I request a refund?",
        "My payment was declined at checkout but I see a pending charge on my card.",
        "How can I update the shipping address on my upcoming delivery?",
    ]
    for idx, sample in enumerate(sample_prompts):
        if st.button(sample[:55] + "...", key=f"sample_{idx}", use_container_width=True):
            st.session_state.pending_prompt = sample

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            st.caption(msg["meta"])

prompt = st.chat_input("Ask about orders, refunds, payments, shipping, or your account...")
if not prompt and st.session_state.get("pending_prompt"):
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    client = OpenAI(base_url=vllm_url, api_key="EMPTY")
    api_messages = [{"role": "system", "content": system_prompt}] + [
        {"role": m["role"], "content": m["content"]} for m in st.session_state.messages
    ]

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""
        start = time.perf_counter()
        ttft = None

        try:
            stream = client.chat.completions.create(
                model=model_name,
                messages=api_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    if ttft is None:
                        ttft = time.perf_counter() - start
                    full_response += delta
                    placeholder.markdown(full_response + "▌")

            total_time = time.perf_counter() - start
            placeholder.markdown(full_response)
            meta = f"TTFT: {ttft:.2f}s | Total: {total_time:.2f}s" if ttft else f"Total: {total_time:.2f}s"
            st.caption(meta)
            st.session_state.messages.append(
                {"role": "assistant", "content": full_response, "meta": meta}
            )
        except Exception as exc:
            st.error(f"Could not reach vLLM server at `{vllm_url}`: {exc}")