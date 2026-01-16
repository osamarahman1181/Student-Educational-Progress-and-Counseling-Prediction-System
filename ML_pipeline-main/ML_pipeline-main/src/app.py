"""
Streamlit UI for Student Risk Prediction System MVP.
Provides an intuitive interface for academic advisors and administrators.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Import our application modules
from .main import StudentRiskPredictionApp
from .config import app_config


def setup_page():
    """Configure Streamlit page settings."""
    st.set_page_config(
        page_title="Student Risk Prediction System",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Custom CSS for better styling
    st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 0.25rem solid #1f77b4;
    }
    .prediction-result {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        color: #333333 !important;
        font-weight: 500;
    }
    .high-risk {
        background-color: #ffe6e6;
        border-left: 0.25rem solid #dc3545;
        color: #721c24 !important;
    }
    .medium-risk {
        background-color: #fff3cd;
        border-left: 0.25rem solid #ffc107;
        color: #856404 !important;
    }
    .low-risk {
        background-color: #d1ecf1;
        border-left: 0.25rem solid #17a2b8;
        color: #0c5460 !important;
    }
    </style>
    """, unsafe_allow_html=True)


def load_model_and_app():
    """Load the trained model and application instance."""
    try:
        app = StudentRiskPredictionApp()

        # Check if model exists
        model_path = Path(f"{app_config.model.model_dir}/student_risk_model.pkl")
        if not model_path.exists():
            st.error("❌ No trained model found. Please run the training pipeline first.")
            st.info("Run: `python src/main.py` to train the models.")
            return None, None

        return app, "Model loaded successfully"
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        return None, None


def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if 'batch_processing' not in st.session_state:
        st.session_state.batch_processing = False
    if 'batch_results' not in st.session_state:
        st.session_state.batch_results = None
    if 'uploaded_file_key' not in st.session_state:
        st.session_state.uploaded_file_key = 0
    if 'session_id' not in st.session_state:
        st.session_state.session_id = hash(str(pd.Timestamp.now().timestamp()) + str(id(st)))
    if 'batch_df' not in st.session_state:
        st.session_state.batch_df = None


def cleanup_session_data():
    """Clean up session data to prevent memory issues and session conflicts."""
    try:
        # Clear batch processing data
        st.session_state.batch_processing = False
        st.session_state.batch_results = None
        st.session_state.batch_df = None

        # Increment file uploader key to force refresh
        st.session_state.uploaded_file_key += 1

        # Clear any cached data
        if hasattr(st, 'cache_data'):
            st.cache_data.clear()

    except Exception as e:
        st.warning(f"Warning during session cleanup: {str(e)}")


@st.cache_data(ttl=300)  # Cache for 5 minutes
def cached_predict_student_risk(_app, student_data):
    """Cached prediction to reduce redundant computations."""
    return _app.predict_student_risk(student_data)


def main():
    """Main Streamlit application."""
    try:
        setup_page()

        # Initialize session state
        initialize_session_state()

        # Load model and app
        app, status = load_model_and_app()
        if app is None:
            return

        # Sidebar navigation
        st.sidebar.title("🎓 Student Risk Prediction System")
        st.sidebar.markdown("---")

        page = st.sidebar.radio(
            "Navigation",
            ["🏠 Dashboard", "🔮 Single Prediction", "📊 Batch Analysis", "📈 Model Performance", "ℹ️ About"]
        )

        # Main content with error handling
        try:
            if page == "🏠 Dashboard":
                show_dashboard(app)
            elif page == "🔮 Single Prediction":
                show_single_prediction(app)
            elif page == "📊 Batch Analysis":
                show_batch_analysis(app)
            elif page == "📈 Model Performance":
                show_model_performance(app)
            elif page == "ℹ️ About":
                show_about()
        except Exception as page_error:
            st.error(f"❌ Error loading page '{page}': {str(page_error)}")
            st.info("Please try refreshing the page or contact support if the issue persists.")

            # Provide recovery options
            if st.button("🔄 Reset Session"):
                cleanup_session_data()
                st.rerun()

        # Footer
        st.sidebar.markdown("---")
        st.sidebar.markdown("**Status:** " + status)
        st.sidebar.markdown(f"**Version:** {datetime.now().strftime('%Y-%m-%d')}")

        # Session info for debugging (only in development)
        if st.sidebar.checkbox("Show Session Info", value=False):
            st.sidebar.markdown("**Session ID:** " + str(st.session_state.session_id)[:8] + "...")
            st.sidebar.markdown(f"**Processing:** {st.session_state.batch_processing}")

    except Exception as e:
        st.error(f"❌ Critical application error: {str(e)}")
        st.info("The application encountered a critical error. Please restart the container or contact support.")

        # Emergency cleanup
        try:
            cleanup_session_data()
        except:
            pass


def show_dashboard(app):
    """Dashboard page with overview and key metrics."""
    st.markdown('<h1 class="main-header">Student Risk Prediction Dashboard</h1>', unsafe_allow_html=True)

    # Key metrics row
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Total Students", "1,000", "+12%")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.metric("At-Risk Students", "320", "+8%")

    with col3:
        st.metric("Model Accuracy", "87.3%", "+2.1%")

    with col4:
        st.metric("Predictions Today", "45", "+15%")

    # Charts row
    st.markdown("### Risk Distribution Overview")
    col1, col2 = st.columns(2)

    with col1:
        # Risk distribution pie chart
        risk_data = pd.DataFrame({
            'Risk Level': ['Low Risk', 'Medium Risk', 'High Risk'],
            'Count': [450, 380, 170],
            'Percentage': [45, 38, 17]
        })

        fig = px.pie(risk_data, values='Count', names='Risk Level',
                    title='Student Risk Distribution',
                    color_discrete_sequence=['#17a2b8', '#ffc107', '#dc3545'])
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Performance trends
        trend_data = pd.DataFrame({
            'Month': ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun'],
            'Accuracy': [82.1, 83.5, 85.2, 86.1, 87.3, 87.3],
            'Precision': [78.4, 79.8, 81.3, 82.7, 84.1, 84.5]
        })

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=trend_data['Month'], y=trend_data['Accuracy'],
                                mode='lines+markers', name='Accuracy'))
        fig.add_trace(go.Scatter(x=trend_data['Month'], y=trend_data['Precision'],
                                mode='lines+markers', name='Precision'))
        fig.update_layout(title='Model Performance Trends',
                         xaxis_title='Month', yaxis_title='Percentage')
        st.plotly_chart(fig, use_container_width=True)

    # Recent predictions table
    st.markdown("### Recent Predictions")
    recent_predictions = pd.DataFrame({
        'Student ID': ['IU-1056', 'IU-1043', 'IU-1078', 'IU-1021', 'IU-1099'],
        'Predicted Risk': ['Low', 'Medium', 'High', 'Low', 'Medium'],
        'Confidence': ['92%', '78%', '89%', '94%', '76%'],
        'Timestamp': ['2024-01-15 14:30', '2024-01-15 13:45', '2024-01-15 12:20',
                     '2024-01-15 11:15', '2024-01-15 10:30']
    })

    st.dataframe(recent_predictions, use_container_width=True)


def show_single_prediction(app):
    """Single student prediction page."""
    st.markdown('<h1 class="main-header">Single Student Risk Assessment</h1>', unsafe_allow_html=True)

    st.markdown("""
    Enter student information below to predict their academic risk level.
    The system will analyze attendance, grades, and other factors to provide
    personalized recommendations.
    """)

    # Input form
    with st.form("student_prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Student Information")
            student_id = st.text_input("Student ID", placeholder="IU-1001")
            program = st.selectbox("Program", app_config.data.programs)
            semester = st.slider("Current Semester", 1, 8, 3)

            st.subheader("Academic Performance")
            attendance = st.slider("Attendance Percentage", 0, 100, 85)
            gpa = st.slider("Previous GPA", 1.0, 4.0, 3.2, 0.1)

        with col2:
            st.subheader("Assessment Scores")
            quiz1 = st.slider("Quiz 1 Score", 0, 10, 8)
            quiz2 = st.slider("Quiz 2 Score", 0, 10, 7)
            quiz3 = st.slider("Quiz 3 Score", 0, 10, 9)

            assignment1 = st.slider("Assignment 1 Score", 0, 15, 12)
            assignment2 = st.slider("Assignment 2 Score", 0, 15, 14)

            midterm = st.slider("Midterm Score", 0, 40, 32)

        submitted = st.form_submit_button("🔮 Predict Risk Level", type="primary", use_container_width=True)

    if submitted:
        # Prepare student data
        student_data = {
            'student_id': student_id if student_id else f"IU-{np.random.randint(1000, 9999)}",
            'program': program,
            'semester': semester,
            'attendance_percentage': attendance,
            'quiz_1': quiz1,
            'quiz_2': quiz2,
            'quiz_3': quiz3,
            'assignment_1': assignment1,
            'assignment_2': assignment2,
            'midterm_marks': midterm,
            'previous_gpa': gpa
        }

        try:
            with st.spinner("Analyzing student data..."):
                prediction_result = app.predict_student_risk(student_data)

            # Display results
            st.success("✅ Prediction completed successfully!")

            # Risk level display
            risk_class = {
                'High Risk': 'high-risk',
                'Medium-High Risk': 'medium-risk',
                'Medium Risk': 'medium-risk',
                'Low-Medium Risk': 'low-risk',
                'Low Risk': 'low-risk'
            }.get(prediction_result['risk_level'], 'medium-risk')

            st.markdown(f"""
            <div class="prediction-result {risk_class}">
                <h3>🎯 Prediction Result</h3>
                <h4>Student ID: {prediction_result['student_id']}</h4>
                <h4>Predicted Outcome: {prediction_result['prediction']}</h4>
                <h4>Risk Level: {prediction_result['risk_level']}</h4>
            </div>
            """, unsafe_allow_html=True)

            # Probability distribution
            st.subheader("📊 Probability Distribution")
            prob_df = pd.DataFrame({
                'Outcome': list(prediction_result['probabilities'].keys()),
                'Probability': [f"{p:.1%}" for p in prediction_result['probabilities'].values()]
            })
            st.dataframe(prob_df, use_container_width=True)

            # Recommendations
            st.subheader("💡 Recommendations")
            for i, rec in enumerate(prediction_result['recommendations'], 1):
                st.markdown(f"{i}. {rec}")

            # Generate and offer download of detailed report
            if st.button("📄 Generate Detailed Report"):
                from .utils.reporting import ReportGenerator
                reporter = ReportGenerator()
                report_path = reporter.generate_prediction_report(prediction_result)

                with open(report_path, 'r') as f:
                    report_content = f.read()

                st.download_button(
                    label="📥 Download Report",
                    data=report_content,
                    file_name=f"student_risk_report_{prediction_result['student_id']}.md",
                    mime="text/markdown"
                )

        except Exception as e:
            st.error(f"❌ Prediction failed: {str(e)}")


def show_batch_analysis(app):
    """Batch analysis page for multiple students."""
    st.markdown('<h1 class="main-header">Batch Student Risk Analysis</h1>', unsafe_allow_html=True)

    st.markdown("""
    Upload a CSV file with student data to analyze multiple students at once.
    The file should contain columns for student information and academic performance.
    """)

    # Check if batch processing is already in progress
    if st.session_state.batch_processing:
        st.warning("⚠️ Batch processing is currently in progress. Please wait...")
        return

    # File upload with unique key to prevent session conflicts
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type="csv",
        key=f"batch_file_uploader_{st.session_state.uploaded_file_key}"
    )

    if uploaded_file is not None:
        try:
            # Read the file
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ File uploaded successfully! {len(df)} students found.")

            # Store dataframe in session state to avoid re-reading
            st.session_state.batch_df = df

            # Display preview
            st.subheader("Data Preview")
            st.dataframe(df.head(), use_container_width=True)

            # Required columns check (some have defaults)
            required_cols = ['student_id', 'attendance_percentage', 'quiz_1', 'quiz_2', 'quiz_3',
                           'assignment_1', 'assignment_2', 'midterm_marks', 'previous_gpa']

            # Optional columns with defaults
            optional_cols = ['program', 'semester']

            missing_required = [col for col in required_cols if col not in df.columns]
            if missing_required:
                st.error(f"❌ Missing required columns: {', '.join(missing_required)}")
                return

            # Add defaults for optional columns
            if 'program' not in df.columns:
                df['program'] = 'BS-AI'
                st.info("ℹ️ Using default program 'BS-AI' for all students")

            if 'semester' not in df.columns:
                df['semester'] = 3
                st.info("ℹ️ Using default semester '3' for all students")

            # Analysis button
            if st.button("🔍 Analyze All Students", type="primary", use_container_width=True, disabled=st.session_state.batch_processing):
                # Set processing flag
                st.session_state.batch_processing = True

                try:
                    with st.spinner("Analyzing student data..."):
                        results = []
                        progress_bar = st.progress(0)
                        status_text = st.empty()

                        for i, (_, student) in enumerate(df.iterrows()):
                            try:
                                status_text.text(f"Processing student {i+1}/{len(df)}...")

                                student_dict = student.to_dict()

                                # Ensure numeric columns are properly typed
                                numeric_cols = ['attendance_percentage', 'quiz_1', 'quiz_2', 'quiz_3',
                                              'assignment_1', 'assignment_2', 'midterm_marks', 'previous_gpa', 'semester']

                                for col in numeric_cols:
                                    if col in student_dict:
                                        try:
                                            student_dict[col] = float(student_dict[col]) if '.' in str(student_dict[col]) else int(student_dict[col])
                                        except (ValueError, TypeError):
                                            # Use reasonable defaults
                                            defaults = {
                                                'attendance_percentage': 75.0,
                                                'quiz_1': 7, 'quiz_2': 7, 'quiz_3': 7,
                                                'assignment_1': 10, 'assignment_2': 10,
                                                'midterm_marks': 25,
                                                'previous_gpa': 2.5,
                                                'semester': 3
                                            }
                                            student_dict[col] = defaults.get(col, 0)

                                prediction = cached_predict_student_risk(app, student_dict)
                                results.append({
                                    'student_id': prediction['student_id'],
                                    'prediction': prediction['prediction'],
                                    'risk_level': prediction['risk_level'],
                                    'pass_probability': prediction['probabilities'].get('Pass', 0),
                                    'fail_probability': prediction['probabilities'].get('Fail', 0),
                                    'probation_probability': prediction['probabilities'].get('Probation', 0)
                                })

                            except Exception as e:
                                st.error(f"Error processing row {i+1}: {str(e)}")
                                results.append({
                                    'student_id': student_dict.get('student_id', f'Unknown_{i}'),
                                    'prediction': 'Error',
                                    'risk_level': 'Unknown',
                                    'pass_probability': 0,
                                    'fail_probability': 0,
                                    'probation_probability': 0
                                })

                            progress_bar.progress((i + 1) / len(df))

                        # Clear status text
                        status_text.empty()

                        results_df = pd.DataFrame(results)
                        st.session_state.batch_results = results_df

                        # Display results
                        st.success("✅ Batch analysis completed!")

                        # Summary statistics
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Total Students", len(results_df))
                        with col2:
                            high_risk_count = len(results_df[results_df['risk_level'].str.contains('High', na=False)])
                            st.metric("High Risk Students", high_risk_count)
                        with col3:
                            pass_predictions = results_df[results_df['prediction'] == 'Pass']
                            pass_rate = len(pass_predictions) / len(results_df) * 100 if len(results_df) > 0 else 0
                            st.metric("Predicted Pass Rate", ".1f")

                        # Results table
                        st.subheader("Analysis Results")
                        st.dataframe(results_df, use_container_width=True)

                        # Risk distribution chart
                        risk_counts = results_df['risk_level'].value_counts()
                        fig = px.bar(risk_counts, title='Risk Level Distribution',
                                   labels={'index': 'Risk Level', 'value': 'Count'})
                        st.plotly_chart(fig, use_container_width=True)

                        # Download results
                        csv = results_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Results CSV",
                            data=csv,
                            file_name=f"batch_risk_analysis_results_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv",
                            key=f"download_button_{st.session_state.session_id}"
                        )

                except Exception as e:
                    st.error(f"❌ Batch analysis failed: {str(e)}")
                finally:
                    # Reset processing flag
                    st.session_state.batch_processing = False

            # Clear results button
            if st.session_state.batch_results is not None and not st.session_state.batch_processing:
                if st.button("🗑️ Clear Results"):
                    st.session_state.batch_results = None
                    st.session_state.batch_df = None
                    st.session_state.uploaded_file_key += 1  # Force file uploader refresh
                    st.rerun()

        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
            # Reset processing flag on error
            st.session_state.batch_processing = False


def show_model_performance(app):
    """Model performance and evaluation page."""
    st.markdown('<h1 class="main-header">Model Performance Analysis</h1>', unsafe_allow_html=True)

    st.markdown("""
    Detailed analysis of the trained model's performance, including accuracy metrics,
    confusion matrices, and cross-validation results.
    """)

    try:
        # Load evaluation results
        import glob
        eval_files = glob.glob(f"{app_config.model.model_dir}/*evaluation.pkl")

        if not eval_files:
            st.warning("⚠️ No evaluation results found. Please run the training pipeline first.")
            return

        # Load the most recent evaluation
        latest_eval_file = max(eval_files, key=lambda x: Path(x).stat().st_mtime)

        with open(latest_eval_file, 'rb') as f:
            eval_data = joblib.load(f)

        st.subheader("📊 Performance Metrics")

        # Metrics display
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Test Accuracy", ".1%")
        with col2:
            st.metric("Test F1-Score", ".1%")
        with col3:
            st.metric("CV Mean F1", ".1%")
        with col4:
            st.metric("Overfitting Gap", ".1%")

        # Confusion Matrix
        st.subheader("🔍 Confusion Matrix")
        cm = eval_data['confusion_matrix']

        # Display as heatmap
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=['Fail', 'Pass', 'Probation'],
            y=['Fail', 'Pass', 'Probation'],
            colorscale='Blues',
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 16},
            hoverongaps=False
        ))

        fig.update_layout(
            title="Confusion Matrix",
            xaxis_title="Predicted Label",
            yaxis_title="True Label"
        )

        st.plotly_chart(fig, use_container_width=True)

        # Classification Report
        st.subheader("📋 Classification Report")
        report_text = eval_data['classification_report']
        st.code(report_text, language="text")

        # Feature Importance (if available)
        st.subheader("🎯 Feature Importance")
        st.info("Feature importance analysis would be displayed here for tree-based models.")

    except Exception as e:
        st.error(f"❌ Error loading performance data: {str(e)}")


def show_about():
    """About page with system information."""
    st.markdown('<h1 class="main-header">About the System</h1>', unsafe_allow_html=True)

    st.markdown("""
    ## 🎓 Student Risk Prediction System

    This system uses machine learning to predict student academic performance and identify
    at-risk students early, enabling timely interventions by academic advisors and administrators.

    ### Key Features

    - **🔮 Risk Prediction**: Predict student outcomes (Pass/Probation/Fail)
    - **📊 Batch Analysis**: Analyze multiple students simultaneously
    - **📈 Performance Monitoring**: Track model accuracy and reliability
    - **💡 Personalized Recommendations**: Actionable insights for each student
    - **📱 User-Friendly Interface**: Intuitive Streamlit-based dashboard

    ### Technology Stack

    - **Machine Learning**: Scikit-learn, XGBoost
    - **Data Processing**: Pandas, NumPy
    - **Visualization**: Plotly, Streamlit
    - **Architecture**: SOLID principles, modular design

    ### Academic Standards Compliance

    - Follows university research project guidelines
    - Implements proper documentation and reporting
    - Ensures data privacy and security
    - Provides comprehensive model evaluation

    ### Contact Information

    For technical support or questions about the system, please contact the development team.
    """)

    # System info
    st.subheader("🖥️ System Information")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Version:** MVP 1.0")
        st.markdown("**Last Updated:** January 2025")

    with col2:
        st.markdown("**Python Version:** 3.10+")
        st.markdown("**Framework:** Streamlit")


if __name__ == "__main__":
    main()

