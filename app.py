
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Dubai Property Rental Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_model.pkl"
LOCATION_PATH = BASE_DIR / "location_coordinates.csv"


# ==========================================
# 2. CUSTOM DESIGN
# ==========================================
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #F4F7FB;
        color: #26364A;
    }

    [data-testid="stHeader"] {
        background-color: #F4F7FB;
    }

    .main .block-container {
        max-width: 1200px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Main header */
    .hero {
        background: linear-gradient(120deg, #142D4E, #087E8B);
        padding: 35px;
        border-radius: 18px;
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white !important;
        font-size: 34px;
        margin-bottom: 10px;
    }

    .hero p {
        color: #E8F6F7 !important;
        font-size: 16px;
        margin-bottom: 0;
    }

    /* Section headings */
    .section-heading {
        color: #142D4E;
        font-size: 21px;
        font-weight: 700;
        margin-top: 10px;
        margin-bottom: 15px;
    }

    /* Result card */
    .result-card {
        background: #FFFFFF;
        border: 1px solid #DCE5EF;
        border-radius: 16px;
        padding: 25px;
        margin-top: 15px;
    }

    .result-label {
        color: #526777;
        font-size: 15px;
        font-weight: 600;
    }

    .result-price {
        color: #078A83;
        font-size: 36px;
        font-weight: 800;
        margin-top: 8px;
    }

    .small-note {
        color: #64748B;
        font-size: 13px;
    }

    /* Buttons */
    div.stButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        background-color: #078A83;
        color: white !important;
        border: none;
        border-radius: 9px;
        padding: 12px 20px;
        font-weight: 700;
        min-height: 45px;
    }

    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {
        background-color: #066D68;
        color: white !important;
    }

    /* Input sections */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border-color: #DCE5EF;
        border-radius: 12px;
    }

    /* Number input boxes */
    .main [data-testid="stNumberInput"] input {
        background-color: #FFFFFF !important;
        color: #142D4E !important;
        -webkit-text-fill-color: #142D4E !important;
        border: 1px solid #C7D4E2 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }

    /* Number input plus and minus buttons */
    .main [data-testid="stNumberInput"] button {
        background-color: #E8F1F5 !important;
        color: #142D4E !important;
        border-color: #C7D4E2 !important;
    }

    .main [data-testid="stNumberInput"] button:hover {
        background-color: #D5E8ED !important;
        color: #087E8B !important;
    }

    /* Select boxes */
    .main [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        color: #142D4E !important;
        border-color: #C7D4E2 !important;
    }

    /* Main text */
    .main p,
    .main label {
        color: #26364A;
    }

    .main h1,
    .main h2,
    .main h3 {
        color: #142D4E !important;
    }

    .main [data-testid="stCaptionContainer"] p {
        color: #64748B !important;
    }

    /* Make all input labels dark and readable */
    [data-testid="stWidgetLabel"] p,
    .stNumberInput label,
    .stSelectbox label,
    .stTextInput label,
    .stSlider label {
        color: #172B4D !important;
        font-weight: 600 !important;
        opacity: 1 !important;
    }

    /* Metrics */
    [data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #DCE5EF;
        padding: 18px;
        border-radius: 12px;
    }

    /* Sidebar */
    div[data-testid="stSidebar"] {
        background-color: #142D4E;
    }

    div[data-testid="stSidebar"] p,
    div[data-testid="stSidebar"] h1,
    div[data-testid="stSidebar"] h2,
    div[data-testid="stSidebar"] h3,
    div[data-testid="stSidebar"] strong {
        color: #FFFFFF !important;
    }

    div[data-testid="stSidebar"] hr {
        border-color: #526777;
    }

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD MODEL AND LOCATION DATA
# ==========================================
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_locations():
    return pd.read_csv(LOCATION_PATH)


try:
    model = load_model()
    location_coordinates = load_locations()

except FileNotFoundError:
    st.error(
        "A required file is missing. Make sure best_model.pkl "
        "and location_coordinates.csv are in the project folder."
    )
    st.stop()

except Exception as e:
    st.error(f"Could not load the model or location file: {e}")
    st.stop()


# ==========================================
# 4. GET CATEGORIES FROM THE TRAINED MODEL
# ==========================================
preprocessor = model.named_steps["preprocessor"]
categorical_pipeline = preprocessor.named_transformers_["cat"]
encoder = categorical_pipeline.named_steps["encoder"]

categorical_features = [
    "Type",
    "Furnishing",
    "Purpose",
    "Location",
    "City",
    "Property_Size"
]

categories = dict(
    zip(categorical_features, encoder.categories_)
)


# ==========================================
# 5. SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown("## 🏠 Property Predictor")
    st.write("Dubai Property Rental Price Prediction System")

    st.divider()

    st.markdown("### About the Project")
    st.write(
        "This application uses machine learning to estimate "
        "the annual rental price of residential properties."
    )

    st.markdown("### Model Information")
    st.write("**Algorithm:** Random Forest Regression")
    st.write("**Prediction target:** Annual Rent")
    st.write("**Currency:** AED")

    st.divider()

    st.caption(
        "The prediction is an estimate based on patterns "
        "learned from the training dataset."
    )


# ==========================================
# 6. MAIN HEADER
# ==========================================
st.markdown("""
<div class="hero">
    <h1>🏙️ Property Rental Price Predictor</h1>
    <p>
        Estimate annual property rental prices across the UAE.
        Enter the property details below to generate a prediction.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 7. INPUT FORM
# ==========================================
st.markdown(
    '<div class="section-heading">Property Details</div>',
    unsafe_allow_html=True
)

with st.form("property_form"):

    # Property information
    with st.container(border=True):
        st.markdown("### 🏡 Property Information")
        st.caption("Enter the main characteristics of the property.")

        col1, col2, col3 = st.columns(3)

        with col1:
            beds = st.number_input(
                "Bedrooms",
                min_value=0,
                max_value=20,
                value=2,
                step=1
            )

        with col2:
            baths = st.number_input(
                "Bathrooms",
                min_value=0,
                max_value=20,
                value=2,
                step=1
            )

        with col3:
            area = st.number_input(
                "Property Area (sqft)",
                min_value=1.0,
                max_value=100000.0,
                value=1000.0,
                step=50.0
            )

        col4, col5, col6 = st.columns(3)

        with col4:
            property_type = st.selectbox(
                "Property Type",
                options=list(categories["Type"])
            )

        with col5:
            furnishing = st.selectbox(
                "Furnishing Status",
                options=list(categories["Furnishing"])
            )

        with col6:
            property_size = st.selectbox(
                "Property Size",
                options=list(categories["Property_Size"])
            )

    # Location information
    with st.container(border=True):
        st.markdown("### 📍 Location Information")
        st.caption("Select the city and property location.")

        city = st.selectbox(
            "City",
            options=list(categories["City"])
        )

        city_locations = location_coordinates[
            location_coordinates["City"] == city
        ]

        location_options = sorted(
            city_locations["Location"].dropna().unique().tolist()
        )

        if not location_options:
            location_options = list(categories["Location"])

        location = st.selectbox(
            "Property Location",
            options=location_options
        )

    # Listing information
    with st.container(border=True):
        st.markdown("### 📅 Listing Information")
        st.caption("Select the month in which the property listing was posted.")

        month_names = {
            1: "January", 2: "February", 3: "March",
            4: "April", 5: "May", 6: "June",
            7: "July", 8: "August", 9: "September",
            10: "October", 11: "November", 12: "December"
        }

        posted_month = st.selectbox(
            "Posted Month",
            options=list(range(1, 13)),
            format_func=lambda month: month_names[month]
        )

        posted_year = 2024

        st.caption(
            "Posting year is fixed at 2024, the most represented "
            "year in the training dataset."
        )

    st.write("")

    submitted = st.form_submit_button(
        "🔍 Predict Annual Rental Price",
        use_container_width=True
    )


# ==========================================
# 8. MAKE PREDICTION
# ==========================================
if submitted:

    selected_location = location_coordinates[
        (location_coordinates["City"] == city) &
        (location_coordinates["Location"] == location)
    ]

    if not selected_location.empty:
        latitude = selected_location.iloc[0]["Latitude"]
        longitude = selected_location.iloc[0]["Longitude"]
    else:
        latitude = np.nan
        longitude = np.nan

    input_data = pd.DataFrame([{
        "Beds": beds,
        "Baths": baths,
        "Area_in_sqft": area,
        "Latitude": latitude,
        "Longitude": longitude,
        "Posted_year": posted_year,
        "Posted_month": posted_month,
        "Type": property_type,
        "Furnishing": furnishing,
        "Purpose": "For Rent",
        "Location": location,
        "City": city,
        "Property_Size": property_size
    }])

    try:
        prediction = model.predict(input_data)[0]

        st.divider()

        st.markdown(
            '<div class="section-heading">Your Prediction</div>',
            unsafe_allow_html=True
        )

        result_col1, result_col2 = st.columns([1.3, 1])

        with result_col1:
            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">
                    ESTIMATED ANNUAL RENT
                </div>
                <div class="result-price">
                    AED {prediction:,.2f}
                </div>
                <p class="small-note">
                    Estimated annual rental price based on
                    the property details provided.
                </p>
            </div>
            """, unsafe_allow_html=True)

        with result_col2:
            st.markdown("### 📋 Property Summary")

            st.write(f"**City:** {city}")
            st.write(f"**Location:** {location}")
            st.write(f"**Property type:** {property_type}")
            st.write(f"**Bedrooms:** {beds}")
            st.write(f"**Bathrooms:** {baths}")
            st.write(f"**Area:** {area:,.0f} sqft")
            st.write(f"**Furnishing:** {furnishing}")

        st.success("Your rental price prediction was generated successfully.")

        st.caption(
            "Disclaimer: This is a machine learning estimate, "
            "not a confirmed market rental price. Actual rental "
            "prices may differ."
        )

    except Exception as e:
        st.error(f"Unable to generate prediction: {e}")


# ==========================================
# 9. FOOTER
# ==========================================
st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#64748B; padding:10px;">
        <p><b>Dubai Property Rental Price Prediction System</b></p>
        <p>Machine Learning Project | Random Forest Regression</p>
    </div>
    """,
    unsafe_allow_html=True
)
