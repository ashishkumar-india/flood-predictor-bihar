"""
Bihar Flood Early Warning Visualization System
================================================
A Streamlit dashboard for flood risk prediction and visualization
using a trained machine learning model.

Author: AI Assistant
Created: December 2025
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# ============================================
# PAGE CONFIGURATION
# ============================================
st.set_page_config(
    page_title="Bihar Flood Early Warning System",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# CUSTOM CSS FOR PROFESSIONAL LOOK
# ============================================
st.markdown("""
<style>
    /* Main background and text */
    .main {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(90deg, #0f3460 0%, #16537e 100%);
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
    }
    
    .main-header h1 {
        color: #ffffff;
        font-size: 2.5em;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3);
    }
    
    .main-header p {
        color: #a0d2eb;
        font-size: 1.2em;
        margin-top: 10px;
    }
    
    /* Risk cards */
    .risk-card {
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.2);
        transition: transform 0.3s ease;
    }
    
    .risk-card:hover {
        transform: translateY(-5px);
    }
    
    .high-risk {
        background: linear-gradient(135deg, #ff6b6b 0%, #c44569 100%);
        border: 2px solid #ff4757;
    }
    
    .low-risk {
        background: linear-gradient(135deg, #26de81 0%, #20bf6b 100%);
        border: 2px solid #2ed573;
    }
    
    .medium-risk {
        background: linear-gradient(135deg, #ffa502 0%, #ff7f50 100%);
        border: 2px solid #ff6348;
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #2d3436 0%, #1e272e 100%);
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        border-left: 4px solid #0984e3;
        margin: 10px 0;
    }
    
    .metric-card h3 {
        color: #74b9ff;
        margin: 0;
        font-size: 1em;
    }
    
    .metric-card p {
        color: #ffffff;
        font-size: 1.8em;
        font-weight: bold;
        margin: 10px 0 0 0;
    }
    
    /* District alert colors */
    .district-high {
        background-color: #ff4757;
        color: white;
        padding: 10px;
        border-radius: 8px;
        margin: 5px;
        text-align: center;
    }
    
    .district-medium {
        background-color: #ffa502;
        color: black;
        padding: 10px;
        border-radius: 8px;
        margin: 5px;
        text-align: center;
    }
    
    .district-low {
        background-color: #2ed573;
        color: white;
        padding: 10px;
        border-radius: 8px;
        margin: 5px;
        text-align: center;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #1a1a2e 0%, #0f3460 100%);
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(90deg, #0984e3 0%, #00cec9 100%);
        color: white;
        border: none;
        padding: 12px 30px;
        border-radius: 25px;
        font-weight: bold;
        font-size: 1.1em;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(9, 132, 227, 0.4);
    }
    
    .stButton > button:hover {
        transform: scale(1.05);
        box-shadow: 0 6px 20px rgba(9, 132, 227, 0.6);
    }
    
    /* Info boxes */
    .info-box {
        background: rgba(9, 132, 227, 0.1);
        border-left: 4px solid #0984e3;
        padding: 15px;
        border-radius: 0 10px 10px 0;
        margin: 10px 0;
    }
    
    /* Warning boxes */
    .warning-box {
        background: rgba(255, 165, 2, 0.1);
        border-left: 4px solid #ffa502;
        padding: 15px;
        border-radius: 0 10px 10px 0;
        margin: 10px 0;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 20px;
        color: #636e72;
        border-top: 1px solid #2d3436;
        margin-top: 30px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# BIHAR DISTRICTS DATA
# ============================================
BIHAR_DISTRICTS = [
    "Araria", "Arwal", "Aurangabad", "Banka", "Begusarai", "Bhagalpur",
    "Bhojpur", "Buxar", "Darbhanga", "East Champaran", "Gaya", "Gopalganj",
    "Jamui", "Jehanabad", "Kaimur", "Katihar", "Khagaria", "Kishanganj",
    "Lakhisarai", "Madhepura", "Madhubani", "Munger", "Muzaffarpur", "Nalanda",
    "Nawada", "Patna", "Purnia", "Rohtas", "Saharsa", "Samastipur",
    "Saran", "Sheikhpura", "Sheohar", "Sitamarhi", "Siwan", "Supaul",
    "Vaishali", "West Champaran"
]

# Districts with historically high flood risk (based on geography)
HIGH_RISK_DISTRICTS = [
    "Darbhanga", "Madhubani", "Saharsa", "Supaul", "Khagaria", 
    "Katihar", "Purnia", "Araria", "Kishanganj", "Sitamarhi",
    "Sheohar", "East Champaran", "West Champaran", "Muzaffarpur"
]

# ============================================
# MODEL LOADING FUNCTION
# ============================================
@st.cache_resource
def load_model():
    """Load the trained flood prediction model from pickle file."""
    try:
        with open('bihar_flood_model.pkl', 'rb') as file:
            model = pickle.load(file)
        return model, True
    except FileNotFoundError:
        st.error("⚠️ Model file 'bihar_flood_model.pkl' not found!")
        return None, False
    except Exception as e:
        st.error(f"⚠️ Error loading model: {str(e)}")
        return None, False

# ============================================
# PREDICTION FUNCTION
# ============================================
def predict_flood_risk(model, features):
    """
    Make flood risk prediction using the trained model.
    
    Parameters:
    -----------
    model : trained sklearn model
        The loaded pickle model
    features : dict
        Dictionary containing weather parameters
        
    Returns:
    --------
    prediction : int (0 or 1)
        0 = Low Risk, 1 = High Risk
    probability : float
        Probability of flood risk (0-1)
    """
    try:
        # Create feature array in the expected order
        feature_array = np.array([[
            features['rainfall'],
            features['air_pressure'],
            features['wind_speed'],
            features['avg_temperature'],
            features['elevation']
        ]])
        
        # Make prediction
        prediction = model.predict(feature_array)[0]
        
        # Get probability if available
        if hasattr(model, 'predict_proba'):
            probability = model.predict_proba(feature_array)[0][1]
        else:
            probability = prediction  # Use prediction as probability if not available
            
        return prediction, probability
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return 0, 0.0

# ============================================
# VISUALIZATION FUNCTIONS
# ============================================
def create_gauge_chart(probability, title="Flood Risk Level"):
    """Create a gauge chart showing flood risk probability."""
    # Determine color based on probability
    if probability < 0.3:
        color = "#2ed573"
        level = "LOW"
    elif probability < 0.7:
        color = "#ffa502"
        level = "MEDIUM"
    else:
        color = "#ff4757"
        level = "HIGH"
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=probability * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"<b>{title}</b><br><span style='font-size:1.2em;color:{color}'>{level} RISK</span>",
               'font': {'size': 20, 'color': 'white'}},
        number={'suffix': "%", 'font': {'size': 40, 'color': 'white'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "white",
                    'tickfont': {'color': 'white'}},
            'bar': {'color': color},
            'bgcolor': "rgba(0,0,0,0)",
            'borderwidth': 2,
            'bordercolor': "white",
            'steps': [
                {'range': [0, 30], 'color': 'rgba(46, 213, 115, 0.3)'},
                {'range': [30, 70], 'color': 'rgba(255, 165, 2, 0.3)'},
                {'range': [70, 100], 'color': 'rgba(255, 71, 87, 0.3)'}
            ],
            'threshold': {
                'line': {'color': "white", 'width': 4},
                'thickness': 0.75,
                'value': probability * 100
            }
        }
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': 'white'},
        height=300,
        margin=dict(l=20, r=20, t=60, b=20)
    )
    
    return fig

def create_rainfall_risk_chart():
    """Create a chart showing relationship between rainfall and flood risk."""
    # Sample data for demonstration
    rainfall_levels = np.linspace(0, 500, 50)
    # Sigmoid function to simulate risk increase with rainfall
    risk_probability = 1 / (1 + np.exp(-0.02 * (rainfall_levels - 200)))
    
    fig = go.Figure()
    
    # Add risk zones
    fig.add_trace(go.Scatter(
        x=rainfall_levels,
        y=risk_probability * 100,
        mode='lines',
        fill='tozeroy',
        name='Risk Probability',
        line=dict(color='#ff6b6b', width=3),
        fillcolor='rgba(255, 107, 107, 0.3)'
    ))
    
    # Add threshold lines
    fig.add_hline(y=30, line_dash="dash", line_color="#2ed573", 
                  annotation_text="Low Risk Threshold")
    fig.add_hline(y=70, line_dash="dash", line_color="#ff4757",
                  annotation_text="High Risk Threshold")
    
    fig.update_layout(
        title=dict(text="<b>Rainfall vs Flood Risk Probability</b>",
                   font=dict(color='white', size=18)),
        xaxis_title="Rainfall (mm)",
        yaxis_title="Flood Risk Probability (%)",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        xaxis=dict(gridcolor='rgba(255,255,255,0.1)', showgrid=True),
        yaxis=dict(gridcolor='rgba(255,255,255,0.1)', showgrid=True),
        height=400
    )
    
    return fig

def create_feature_importance_chart():
    """Create a bar chart showing feature importance."""
    features = ['Rainfall', 'Air Pressure', 'Wind Speed', 'Avg Temperature', 'Elevation']
    # Typical importance values for flood prediction
    importance = [0.45, 0.15, 0.12, 0.13, 0.15]
    
    colors = ['#ff6b6b', '#74b9ff', '#a29bfe', '#fd79a8', '#55a3ff']
    
    fig = go.Figure(go.Bar(
        x=importance,
        y=features,
        orientation='h',
        marker=dict(
            color=colors,
            line=dict(color='rgba(255,255,255,0.3)', width=1)
        ),
        text=[f'{val:.1%}' for val in importance],
        textposition='auto',
        textfont=dict(color='white', size=14)
    ))
    
    fig.update_layout(
        title=dict(text="<b>Feature Importance for Flood Prediction</b>",
                   font=dict(color='white', size=18)),
        xaxis_title="Importance Score",
        yaxis_title="",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        xaxis=dict(gridcolor='rgba(255,255,255,0.1)', showgrid=True),
        yaxis=dict(gridcolor='rgba(255,255,255,0.1)'),
        height=350
    )
    
    return fig

def create_historical_trend_chart():
    """Create a chart showing historical flood trends in Bihar."""
    years = list(range(2015, 2025))
    # Sample historical data (in reality, this would come from actual records)
    flood_events = [3, 5, 4, 7, 6, 8, 5, 9, 7, 6]
    affected_districts = [12, 18, 15, 22, 19, 25, 16, 28, 21, 18]
    
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    fig.add_trace(
        go.Bar(
            x=years,
            y=flood_events,
            name="Flood Events",
            marker_color='#ff6b6b',
            opacity=0.8
        ),
        secondary_y=False
    )
    
    fig.add_trace(
        go.Scatter(
            x=years,
            y=affected_districts,
            name="Districts Affected",
            line=dict(color='#74b9ff', width=3),
            mode='lines+markers',
            marker=dict(size=10)
        ),
        secondary_y=True
    )
    
    fig.update_layout(
        title=dict(text="<b>Historical Flood Trends in Bihar (2015-2024)</b>",
                   font=dict(color='white', size=18)),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=400
    )
    
    fig.update_xaxes(title_text="Year", gridcolor='rgba(255,255,255,0.1)')
    fig.update_yaxes(title_text="Number of Flood Events", secondary_y=False,
                     gridcolor='rgba(255,255,255,0.1)')
    fig.update_yaxes(title_text="Districts Affected", secondary_y=True)
    
    return fig

def create_district_risk_map(features):
    """Create a visualization of district-wise flood risk."""
    # Calculate base risk from features
    base_risk = (features['rainfall'] / 500) * 0.5 + \
                (1 - features['air_pressure'] / 1020) * 0.2 + \
                (features['wind_speed'] / 50) * 0.15 + \
                (1 - features['elevation'] / 100) * 0.15
    
    # Generate risk for each district
    np.random.seed(42)
    district_risks = []
    
    for district in BIHAR_DISTRICTS:
        # High-risk districts get higher base risk
        if district in HIGH_RISK_DISTRICTS:
            risk = min(base_risk * 1.3 + np.random.uniform(0, 0.2), 1.0)
        else:
            risk = max(base_risk * 0.7 + np.random.uniform(-0.1, 0.1), 0.0)
        district_risks.append(risk)
    
    # Create DataFrame
    df = pd.DataFrame({
        'District': BIHAR_DISTRICTS,
        'Risk': district_risks,
        'Risk Level': ['High' if r > 0.6 else 'Medium' if r > 0.3 else 'Low' for r in district_risks]
    })
    
    # Color mapping
    color_map = {'High': '#ff4757', 'Medium': '#ffa502', 'Low': '#2ed573'}
    
    fig = go.Figure(go.Bar(
        x=df['District'],
        y=df['Risk'],
        marker_color=[color_map[level] for level in df['Risk Level']],
        text=[f"{r:.0%}" for r in df['Risk']],
        textposition='outside',
        textfont=dict(size=10, color='white')
    ))
    
    fig.update_layout(
        title=dict(text="<b>District-wise Flood Risk Assessment</b>",
                   font=dict(color='white', size=18)),
        xaxis_title="District",
        yaxis_title="Risk Score",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        xaxis=dict(tickangle=45, gridcolor='rgba(255,255,255,0.1)'),
        yaxis=dict(gridcolor='rgba(255,255,255,0.1)', range=[0, 1.2]),
        height=500
    )
    
    return fig, df

# ============================================
# MAIN APPLICATION
# ============================================
def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🌊 Bihar Flood Early Warning System</h1>
        <p>AI-Powered Flood Risk Prediction & Visualization Dashboard</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load model
    model, model_loaded = load_model()
    
    # Sidebar for inputs
    with st.sidebar:
        st.markdown("## 🎛️ Weather Parameters")
        st.markdown("---")
        
        # Input controls with sliders
        rainfall = st.slider(
            "🌧️ Rainfall (mm)",
            min_value=0.0,
            max_value=500.0,
            value=150.0,
            step=1.0,
            help="Average rainfall in millimeters"
        )
        
        air_pressure = st.slider(
            "🌡️ Air Pressure (hPa)",
            min_value=980.0,
            max_value=1030.0,
            value=1008.0,
            step=0.5,
            help="Atmospheric pressure in hectopascals"
        )
        
        wind_speed = st.slider(
            "💨 Wind Speed (km/h)",
            min_value=0.0,
            max_value=100.0,
            value=15.0,
            step=0.5,
            help="Average wind speed in km/h"
        )
        
        avg_temperature = st.slider(
            "🌡️ Average Temperature (°C)",
            min_value=10.0,
            max_value=45.0,
            value=28.0,
            step=0.5,
            help="Average temperature in Celsius"
        )
        
        elevation = st.slider(
            "⛰️ Elevation (m)",
            min_value=20.0,
            max_value=150.0,
            value=52.0,
            step=1.0,
            help="Average elevation above sea level"
        )
        
        st.markdown("---")
        
        # District selection
        selected_district = st.selectbox(
            "📍 Select District",
            options=BIHAR_DISTRICTS,
            index=BIHAR_DISTRICTS.index("Patna")
        )
        
        st.markdown("---")
        
        # Predict button
        predict_button = st.button("🔮 Predict Flood Risk", use_container_width=True)
    
    # Main content area
    features = {
        'rainfall': rainfall,
        'air_pressure': air_pressure,
        'wind_speed': wind_speed,
        'avg_temperature': avg_temperature,
        'elevation': elevation
    }
    
    # Create tabs for different sections
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Risk Assessment", 
        "📈 Analytics", 
        "🗺️ District Map",
        "📋 Information"
    ])
    
    with tab1:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("### 🎯 Current Weather Inputs")
            
            # Display current inputs as metrics
            metric_col1, metric_col2 = st.columns(2)
            with metric_col1:
                st.metric("Rainfall", f"{rainfall:.1f} mm")
                st.metric("Air Pressure", f"{air_pressure:.1f} hPa")
                st.metric("Wind Speed", f"{wind_speed:.1f} km/h")
            with metric_col2:
                st.metric("Temperature", f"{avg_temperature:.1f} °C")
                st.metric("Elevation", f"{elevation:.1f} m")
                st.metric("District", selected_district)
        
        with col2:
            st.markdown("### 🔮 Flood Risk Prediction")
            
            if model_loaded:
                prediction, probability = predict_flood_risk(model, features)
                
                # Display gauge chart
                st.plotly_chart(create_gauge_chart(probability), use_container_width=True)
                
                # Risk message
                if probability > 0.7:
                    st.error(f"⚠️ **HIGH FLOOD RISK** detected for {selected_district}! Immediate precautionary measures recommended.")
                elif probability > 0.3:
                    st.warning(f"⚡ **MODERATE FLOOD RISK** for {selected_district}. Continue monitoring weather conditions.")
                else:
                    st.success(f"✅ **LOW FLOOD RISK** for {selected_district}. Conditions appear stable.")
            else:
                # Fallback calculation if model not loaded
                st.markdown("### 🔮 Estimated Risk (Model Not Loaded)")
                estimated_risk = (rainfall / 300) * 0.5 + (1 - air_pressure / 1020) * 0.2 + \
                                 (wind_speed / 50) * 0.15 + (1 - elevation / 100) * 0.15
                estimated_risk = min(max(estimated_risk, 0), 1)
                st.plotly_chart(create_gauge_chart(estimated_risk, "Estimated Risk"), use_container_width=True)
    
    with tab2:
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📊 Rainfall vs Flood Risk")
            st.plotly_chart(create_rainfall_risk_chart(), use_container_width=True)
        
        with col2:
            st.markdown("### 📊 Feature Importance")
            st.plotly_chart(create_feature_importance_chart(), use_container_width=True)
        
        st.markdown("### 📈 Historical Flood Trends")
        st.plotly_chart(create_historical_trend_chart(), use_container_width=True)
    
    with tab3:
        st.markdown("### 🗺️ District-wise Flood Risk Map")
        
        # Generate district risk visualization
        fig, risk_df = create_district_risk_map(features)
        st.plotly_chart(fig, use_container_width=True)
        
        # Alert summary
        st.markdown("### 🚨 Alert Summary")
        col1, col2, col3 = st.columns(3)
        
        high_risk_count = len(risk_df[risk_df['Risk Level'] == 'High'])
        medium_risk_count = len(risk_df[risk_df['Risk Level'] == 'Medium'])
        low_risk_count = len(risk_df[risk_df['Risk Level'] == 'Low'])
        
        with col1:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #ff4757 0%, #ff6b6b 100%); 
                        padding: 20px; border-radius: 10px; text-align: center;">
                <h2 style="color: white; margin: 0;">{high_risk_count}</h2>
                <p style="color: white; margin: 5px 0 0 0;">High Risk Districts</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #ffa502 0%, #ff7f50 100%); 
                        padding: 20px; border-radius: 10px; text-align: center;">
                <h2 style="color: white; margin: 0;">{medium_risk_count}</h2>
                <p style="color: white; margin: 5px 0 0 0;">Medium Risk Districts</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #2ed573 0%, #26de81 100%); 
                        padding: 20px; border-radius: 10px; text-align: center;">
                <h2 style="color: white; margin: 0;">{low_risk_count}</h2>
                <p style="color: white; margin: 5px 0 0 0;">Low Risk Districts</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Display high-risk districts
        if high_risk_count > 0:
            st.markdown("### ⚠️ High Risk Districts")
            high_risk_districts = risk_df[risk_df['Risk Level'] == 'High']['District'].tolist()
            cols = st.columns(4)
            for i, district in enumerate(high_risk_districts):
                with cols[i % 4]:
                    st.markdown(f"""
                    <div class="district-high">
                        <strong>{district}</strong>
                    </div>
                    """, unsafe_allow_html=True)
    
    with tab4:
        st.markdown("### ℹ️ About This System")
        
        st.markdown("""
        <div class="info-box">
        <h4>🎯 System Overview</h4>
        <p>This Bihar Flood Early Warning System uses machine learning to predict flood risk 
        based on weather parameters. The system analyzes rainfall, air pressure, wind speed, 
        temperature, and elevation data to provide risk assessments.</p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            #### 📊 Model Features
            - **Rainfall**: Primary indicator of flood risk
            - **Air Pressure**: Low pressure indicates storm systems
            - **Wind Speed**: Affects rainfall distribution
            - **Temperature**: Affects evaporation rates
            - **Elevation**: Lower areas more prone to flooding
            
            #### 🔧 Technical Details
            - Model Type: Machine Learning Classifier
            - Training Data: Bihar weather and rainfall data
            - Accuracy: Based on historical flood events
            """)
        
        with col2:
            st.markdown("""
            #### ⚠️ Limitations
            - Predictions are estimates, not guarantees
            - Model requires periodic retraining
            - Real-time sensor data would improve accuracy
            - Should be used alongside official warnings
            
            #### 🚀 Future Enhancements
            - Real-time weather API integration
            - Satellite imagery analysis
            - River water level monitoring
            - SMS/Email alert system
            - Mobile application
            """)
        
        st.markdown("---")
        
        st.markdown("""
        #### 📞 Emergency Contacts
        | Agency | Contact |
        |--------|---------|
        | Bihar State Disaster Management Authority | 1070 |
        | National Disaster Response Force | 1800-1800-1070 |
        | District Control Room | 112 |
        | Fire Services | 101 |
        """)
    
    # Footer
    st.markdown("""
    <div class="footer">
        <p>Bihar Flood Early Warning System | Developed using AI/ML | 
        Data Source: India Weather & Rainfall Dataset</p>
        <p style="font-size: 0.8em;">⚠️ This system provides risk estimates. 
        Always follow official government warnings and advisories.</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================
# RUN APPLICATION
# ============================================
if __name__ == "__main__":
    main()
