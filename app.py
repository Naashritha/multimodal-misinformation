import streamlit as st


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="MMDetect",
    page_icon="M",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CSS ONLY
# No HTML UI elements are used below.
# ============================================================

st.markdown(
    """
    <style>

    /* ---------- Global ---------- */

    .stApp {
        background: #eef3f9;
        color: #172033;
    }

    #MainMenu,
    footer,
    header {
        visibility: hidden;
    }

    .stDeployButton {
        display: none;
    }

    .block-container {
        max-width: 1160px;
        padding-top: 2.2rem;
        padding-bottom: 4rem;
    }


    /* ---------- Sidebar ---------- */

    section[data-testid="stSidebar"] {
        width: 240px !important;
        min-width: 240px !important;
        max-width: 240px !important;
        background: #101b31;
        border-right: 0;
    }

    section[data-testid="stSidebar"] > div {
        padding: 1.6rem 1rem;
    }

    section[data-testid="stSidebar"] h3 {
        color: #ffffff !important;
        font-size: 1.05rem !important;
        margin-bottom: 0.15rem !important;
    }

    section[data-testid="stSidebar"] .stCaption {
        color: #8e9bb1 !important;
        font-size: 0.68rem !important;
    }

    section[data-testid="stSidebar"] hr {
        border-color: #293650 !important;
        margin: 1.2rem 0 !important;
    }

    /* Sidebar navigation */

    section[data-testid="stSidebar"]
    [data-testid="stRadio"] label {
        border-radius: 8px;
        padding: 0.65rem 0.75rem;
        color: #9ca9bd;
        font-size: 0.8rem;
        font-weight: 500;
    }

    section[data-testid="stSidebar"]
    [data-testid="stRadio"] label:hover {
        background: #192640;
        color: #ffffff;
    }

    section[data-testid="stSidebar"]
    [data-testid="stRadio"] label:has(input:checked) {
        background: #1d345e;
        color: #ffffff;
        border-left: 3px solid #4d8df7;
    }

    section[data-testid="stSidebar"]
    [data-testid="stRadio"] label > div:first-child {
        display: none;
    }


    /* ---------- Typography ---------- */

    h1 {
        color: #14213a !important;
        font-size: 2.15rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.04em !important;
        margin-bottom: 0.3rem !important;
    }

    h2 {
        color: #1b2942 !important;
        font-size: 1.15rem !important;
        font-weight: 650 !important;
    }

    h3 {
        color: #25334b !important;
        font-size: 0.9rem !important;
        font-weight: 600 !important;
    }

    .stCaption {
        color: #748196 !important;
        font-size: 0.75rem !important;
    }


    /* ---------- Text area ---------- */

    .stTextArea textarea {
        background: #ffffff !important;
        color: #172033 !important;
        border: 1px solid #d4deea !important;
        border-radius: 10px !important;
        font-size: 0.82rem !important;
        padding: 0.9rem !important;
        min-height: 210px !important;
    }

    .stTextArea textarea:focus {
        border-color: #4d8df7 !important;
        box-shadow: 0 0 0 3px rgba(77,141,247,0.10) !important;
    }

    label[data-testid="stWidgetLabel"] {
        color: #344054 !important;
        font-size: 0.75rem !important;
        font-weight: 600 !important;
    }


    /* ---------- File uploader ---------- */

    [data-testid="stFileUploader"] section {
        min-height: 210px;
        background: #f8fbff !important;
        border: 1px dashed #b9c8dc !important;
        border-radius: 10px !important;
    }

    [data-testid="stFileUploader"] section:hover {
        background: #f3f8ff !important;
        border-color: #4d8df7 !important;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] span {
        font-size: 0.72rem !important;
        color: #748196 !important;
    }

    [data-testid="stImage"] img {
        border-radius: 9px;
        border: 1px solid #d9e2ec;
    }


    /* ---------- Buttons ---------- */

    .stButton > button {
        border-radius: 8px !important;
        min-height: 40px !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
    }

    .primary-button .stButton > button {
        background: #2563eb !important;
        color: white !important;
        border: 1px solid #2563eb !important;
        box-shadow: 0 4px 10px rgba(37,99,235,0.16) !important;
    }

    .primary-button .stButton > button:hover {
        background: #1d4ed8 !important;
        border-color: #1d4ed8 !important;
    }


    /* ---------- Result containers ---------- */

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff;
        border: 1px solid #dce4ee !important;
        border-radius: 10px !important;
    }


    /* ---------- Alerts ---------- */

    div[data-testid="stAlert"] {
        border-radius: 8px !important;
        font-size: 0.76rem !important;
    }


    /* ---------- Expanders ---------- */

    [data-testid="stExpander"] {
        background: #ffffff;
        border: 1px solid #dce4ee;
        border-radius: 9px;
    }

    [data-testid="stExpander"] summary {
        color: #344054;
        font-size: 0.78rem;
        font-weight: 600;
    }


    /* ---------- Responsive ---------- */

    @media (max-width: 900px) {

        section[data-testid="stSidebar"] {
            width: 210px !important;
            min-width: 210px !important;
        }

        .block-container {
            padding-left: 1.2rem;
            padding-right: 1.2rem;
        }

        h1 {
            font-size: 1.7rem !important;
        }
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("### MMDetect")

    st.caption(
        "Multimodal Misinformation Detection"
    )

    st.divider()

    st.radio(
        "Navigation",
        ["Analyze"],
        label_visibility="collapsed",
    )

    st.divider()

    st.caption("ACADEMIC PROJECT")
    st.caption("Multimodal AI Research")
    st.caption("Version 1.0")


# ============================================================
# HEADER
# ============================================================

st.caption("MULTIMODAL AI ANALYSIS")

st.title("Analyze Social Media Content")

st.caption(
    "Analyze text and visual content to identify potential "
    "misinformation and contextual inconsistencies."
)

st.write("")


# ============================================================
# INPUT SECTION
# ============================================================

st.subheader("Post Content")

st.caption(
    "Enter the social media text and upload the associated image."
)

st.write("")


left, right = st.columns(
    [1.1, 0.9],
    gap="large"
)


with left:

    text_input = st.text_area(
        "Post text",
        placeholder=(
            "Paste the social media post text here..."
        ),
        height=210,
    )


with right:

    uploaded_image = st.file_uploader(
        "Post image",
        type=[
            "jpg",
            "jpeg",
            "png",
            "webp"
        ],
        help="Upload the image associated with the post.",
    )

    if uploaded_image:

        st.image(
            uploaded_image,
            use_container_width=True
        )


# ============================================================
# ACTION
# ============================================================

st.write("")

button_col, empty_col = st.columns(
    [0.22, 0.78]
)

with button_col:

    st.markdown(
        '<div class="primary-button">',
        unsafe_allow_html=True
    )

    analyze = st.button(
        "Analyze Post",
        use_container_width=True
    )

    st.markdown(
        "</div>",
        unsafe_allow_html=True
    )


# ============================================================
# RESULTS
# ============================================================

if analyze:

    if not text_input and not uploaded_image:

        st.warning(
            "Please enter post text or upload an image before analyzing."
        )

    else:

        st.divider()

        st.subheader("Analysis Results")

        st.caption(
            "Multimodal assessment of the submitted content."
        )

        st.write("")

        r1, r2, r3 = st.columns(
            3,
            gap="medium"
        )

        with r1:

            with st.container(border=True):

                st.caption(
                    "GENERAL MISINFORMATION"
                )

                st.subheader(
                    "Pending"
                )

                st.caption(
                    "Confidence will appear here"
                )


        with r2:

            with st.container(border=True):

                st.caption(
                    "OUT-OF-CONTEXT"
                )

                st.subheader(
                    "Pending"
                )

                st.caption(
                    "Confidence will appear here"
                )


        with r3:

            with st.container(border=True):

                st.caption(
                    "TEXT–IMAGE CONSISTENCY"
                )

                st.subheader(
                    "Pending"
                )

                st.caption(
                    "Similarity score will appear here"
                )


        st.write("")

        with st.container(border=True):

            st.markdown("##### Analysis Explanation")

            st.caption(
                "The detailed interpretation of the multimodal "
                "analysis will appear here after the model "
                "completes processing."
            )