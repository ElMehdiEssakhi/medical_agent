import streamlit as st
import requests
import uuid

st.title("Medical Assistant")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "done" not in st.session_state:
    st.session_state.done = False

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if st.session_state.done:
    st.success("Report generated. Consultation complete.")
else:
    if prompt := st.chat_input("Your response..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        res = requests.post("http://localhost:8000/chat", json={
            "message": prompt,
            "thread_id": st.session_state.thread_id
        }).json()
        print(res)

        st.session_state.messages.append({"role": "assistant", "content": res["response"]})
        with st.chat_message("assistant"):
            st.markdown(res["response"])

        st.session_state.done = res["done"]
        st.rerun()

#streamlit run frontend.py           # terminal 2