import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
import sqlite3
import hashlib
from streamlit_option_menu import option_menu

# Set page config
st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")

# Initialize database
def init_db():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT UNIQUE NOT NULL,
                  email TEXT UNIQUE NOT NULL,
                  password TEXT NOT NULL)''')
    conn.commit()
    conn.close()

# Hash password
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

# Verify password
def verify_password(password, hashed):
    return hash_password(password) == hashed

# Check if user exists
def user_exists(username):
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute("SELECT * FROM users WHERE username=?", (username,))
    result = c.fetchone()
    conn.close()
    return result is not None

# Add user to database
def add_user(username, email, password):
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    try:
        c.execute("INSERT INTO users (username, email, password) VALUES (?, ?, ?)",
                  (username, email, hash_password(password)))
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        conn.close()
        return False

# Verify login credentials
def verify_login(username, password):
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute("SELECT password FROM users WHERE username=?", (username,))
    result = c.fetchone()
    conn.close()
    
    if result:
        return verify_password(password, result[0])
    return False

# Initialize database
init_db()

# Load the saved best model and data
model = joblib.load('xgb_model.pkl')
scaler, expected_columns = joblib.load("scaler.pkl")
saved_categories = joblib.load('saved_categories.pkl')
saved_states = joblib.load('saved_states.pkl')
data = pd.read_csv('transactionData.csv')

states = data['state'].unique()
categories = data['category'].unique()

dataset_directory = './plots'
images_list = [d for d in os.listdir(dataset_directory) if os.path.isfile(os.path.join(dataset_directory, d))]

# Define UI
st.title("Anomaly Detection for Financial Transactions Using Deep Learning")

# Initialize session state for authentication
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False
if 'username' not in st.session_state:
    st.session_state.username = None

# Option Menu
menu_options = ['Home', 'Login', 'SignUp', 'About', 'Visualization']
if st.session_state.authenticated:
    menu_options = ['Home', 'Prediction', 'Visualization', 'About', 'Logout']

selected = option_menu(
    menu_title=None,
    options=menu_options,
    orientation="horizontal",
    icons=['house', 'box-arrow-in-right', 'person-plus', 'info-circle', 'bar-chart'] if not st.session_state.authenticated else ['house', 'code-slash', 'bar-chart', 'info-circle', 'box-arrow-left'],
    default_index=0
)

# Home Page
if selected == 'Home':
    st.header("Credit Card Fraud Detection System")
    st.markdown("""
    ### Problem Statement
    Credit card fraud is a significant problem in the financial industry, costing billions of dollars annually. 
    As digital transactions continue to grow, the need for effective fraud detection systems becomes increasingly important.
    
    Traditional rule-based systems often fail to detect sophisticated fraud patterns and generate too many false positives, 
    leading to customer inconvenience and operational inefficiencies.
    
    ### Our Solution
    We've developed a machine learning-based system that analyzes transaction patterns to detect potentially fraudulent activities 
    in real-time. Our model uses advanced algorithms to identify suspicious transactions with high accuracy while minimizing false positives.
    
    #### Key Features:
    - Real-time fraud detection
    - High accuracy with low false positive rate
    - User-friendly interface for transaction analysis
    - Comprehensive visualization of model performance
    """)

# Login Page
elif selected == 'Login':
    st.header("Login")
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submit = st.form_submit_button("Login")
        
        if submit:
            if verify_login(username, password):
                st.session_state.authenticated = True
                st.session_state.username = username
                st.success("Login successful!")
                st.rerun()
            else:
                st.error("Invalid username or password")

# SignUp Page
elif selected == 'SignUp':
    st.header("Create an Account")
    with st.form("signup_form"):
        username = st.text_input("Username")
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        confirm_password = st.text_input("Confirm Password", type="password")
        submit = st.form_submit_button("Sign Up")
        
        if submit:
            if password != confirm_password:
                st.error("Passwords do not match")
            elif user_exists(username):
                st.error("Username already exists")
            else:
                if add_user(username, email, password):
                    st.success("Account created successfully! Please login.")
                else:
                    st.error("Error creating account. Please try again.")

# About Page
elif selected == 'About':
    st.header("About the Project")
    st.markdown("""
    ### Model Development Process
    
    #### 1. Data Collection and Preprocessing
    - Collected historical transaction data with labeled fraud cases
    - Handled missing values and outliers
    - Engineered features such as time-based features (hour, day of week, weekend)
    
    #### 2. Feature Engineering
    - Transaction amount normalization
    - Time-based feature extraction
    - Categorical variable encoding (state, category)
    
    #### 3. Model Selection and Training
    - Experimented with various algorithms including:
        - Logistic Regression
        - Support Vector Classifier
        - Decision Tree Classifier
        - Random Forest Classifier
        - XGBoost Classifier
        - Artificial Neural Networks
    - Performed hyperparameter tuning
    - Selected XGBoost as the best performing model
    
    #### 4. Evaluation Metrics
    - Accuracy: Measures overall correctness
    - Precision: Measures correctness of fraud detection
    - Recall: Measures ability to detect all fraud cases
    - F1-Score: Balanced measure of precision and recall
    - AUC-ROC: Measures model's ability to distinguish between classes
    
    #### 5. Deployment
    - Developed a user-friendly web interface using Streamlit
    - Implemented user authentication system
    - Added visualization capabilities for model performance analysis
    """)

# Visualization Page
elif selected == 'Visualization':
    st.header("Model Performance Visualizations")
    
    # Group images by type
    metrics_images = [img for img in images_list if '_metrics.png' in img]
    cm_images = [img for img in images_list if '_cm.png' in img]
    comparison_images = [img for img in images_list if '_comparison.png' in img]
    overview_images = [img for img in images_list if 'overview.png' in img]
    
    if metrics_images:
        st.subheader("Model Metrics")
        cols = st.columns(2)
        for i, img in enumerate(metrics_images):
            cols[i % 2].image(f"./plots/{img}")
        st.divider()
    
    if cm_images:
        st.subheader("Confusion Matrices")
        cols = st.columns(2)
        for i, img in enumerate(cm_images):
            cols[i % 2].image(f"./plots/{img}")
        st.divider()
    
    if comparison_images:
        st.subheader("Model Comparisons")
        cols = st.columns(2)
        for i, img in enumerate(comparison_images):
            cols[i % 2].image(f"./plots/{img}")
        st.divider()

    if overview_images:
        st.subheader("Overview")
        for img in overview_images:
            st.image(f"./plots/{img}")
            st.divider()

# Prediction Page (only for authenticated users)
elif selected == 'Prediction' and st.session_state.authenticated:
    st.header(f"Welcome, {st.session_state.username}!")
    st.subheader("Fraud Detection Prediction")
    
    transaction_id = st.text_input("Transaction ID", placeholder="Enter Transaction ID (12 Digits)")
    if len(transaction_id) == 12:
        day_of_week_mapping = {
            'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3,
            'Friday': 4, 'Saturday': 5, 'Sunday': 6
        }

        state_abbrev_to_name = {
            'OR': 'Oregon (OR)', 'LA': 'Louisiana (LA)', 'MN': 'Minnesota (MN)', 'MI': 'Michigan(MI)',
            'FL': 'Florida (FL)', 'VT': 'Vermont (VT)', 'OH': 'Ohio (OH)', 'TX': 'Texas (TX)',
            'TN': 'Tennessee (TN)','IA': 'Iowa (IA)','PA': 'Pennsylvania (PA)','MO': 'Missouri (MO)',
            'NY': 'New York (NY)','AZ': 'Arizona (AZ)','IL': 'Illinois (IL)','WI': 'Wisconsin (WI)',
            'ND': 'North Dakota (ND)','MS': 'Mississippi (MS)','MD': 'Maryland (MD)','AL': 'Alabama (AL)',
            'NC': 'North Carolina (NC)','KS': 'Kansas (KS)','OK': 'Oklahoma (OK)','NJ': 'New Jersey (NJ)',
            'WY': 'Wyoming (WY)','VA': 'Virginia (VA)','CA': 'California (CA)','WA': 'Washington (WA)',
            'IN': 'Indiana (IN)','DC': 'District of Columbia (DC)','SC': 'South Carolina (SC)','SD': 'South Dakota (SD)',
            'NH': 'New Hampshire (NH)','NE': 'Nebraska (NE)','MA': 'Massachusetts (MA)','UT': 'Utah (UT)',
            'KY': 'Kentucky (KY)','MT': 'Montana (MT)','ME': 'Maine (ME)','CO': 'Colorado (CO)',
            'WV': 'West Virginia (WV)','AK': 'Alaska (AK)','NM': 'New Mexico (NM)','AR': 'Arkansas (AR)',
            'NV': 'Nevada (NV)','ID': 'Idaho (ID)','GA': 'Georgia (GA)','RI': 'Rhode Island (RI)',
            'HI': 'Hawaii HI','CT': 'Connecticut (CT)','DE': 'Delaware (DE)'
        }
        state_name_to_abbrev = {v: k for k, v in state_abbrev_to_name.items()}

        # Data for prediction
        category = st.selectbox("Choose Category", options=categories, placeholder="Choose Category")
        amount = st.number_input("Enter Transaction Amount in $", min_value=1, max_value=15000, value=10)
        hour = st.number_input("Enter Transaction Hour", min_value=0, max_value=23, value=0)
        
        day_of_week = st.selectbox("Choose Day of the Week", options=list(day_of_week_mapping.keys()), placeholder="Choose Day of the Week")
        day_of_week = day_of_week_mapping[day_of_week]

        is_weekend = st.radio("Is it a Weekend?", options=['Yes', 'No'], horizontal=True)
        is_weekend = 1 if is_weekend == 'Yes' else 0

        state = st.selectbox("Choose State", options=list(state_name_to_abbrev.keys()), placeholder="Choose State")
        state = state_name_to_abbrev[state]

        if st.button("Predict"):
            # Create input DataFrame
            input_data = pd.DataFrame([[
                amount, hour, day_of_week, is_weekend, state, category
            ]], columns=['amt', 'hour', 'dayofweek', 'is_weekend', 'state', 'category'])

            # One-hot encode categorical variables
            input_data = pd.get_dummies(input_data, columns=['state', 'category'], dtype=int)
            
            # Reindex to match the model's expected input
            data_final = input_data.reindex(columns=expected_columns, fill_value=0)
            data_scaled = scaler.transform(data_final)

            # Make prediction
            try:
                # Try different ways to get the prediction probability
                prediction_result = model.predict(data_scaled)
                
                # Handle different model output formats
                if hasattr(prediction_result, 'shape') and len(prediction_result.shape) > 1:
                    probability = prediction_result[0][0]
                elif isinstance(prediction_result, (list, np.ndarray)) and len(prediction_result) > 0:
                    probability = prediction_result[0]
                else:
                    probability = prediction_result
                
                prediction = int(probability > 0.5)

                st.header(f"Transaction with ID : {transaction_id} is ")
                if prediction == 1:
                    st.error(f"⚠️ Fraudulent Transaction (Probability: {probability:.4f})")
                else:
                    st.success(f"✅ Not a Fraudulent Transaction")
                    
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")
                st.info("Showing raw prediction output for debugging:")
                st.write(model.predict(data_scaled))
    else:
        st.error("Transaction ID must be 12 digits long.")

# Logout functionality
elif selected == 'Logout':
    st.session_state.authenticated = False
    st.session_state.username = None
    st.success("Logged out successfully!")
    st.rerun()

# Handle unauthorized access to Prediction page
elif selected == 'Prediction' and not st.session_state.authenticated:
    st.warning("Please login to access the prediction page.")
    selected = 'Login'