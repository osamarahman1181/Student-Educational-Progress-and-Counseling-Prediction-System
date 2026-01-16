# System Architecture Overview

## 🏛️ High-Level Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Web Browser   │    │   Streamlit UI  │    │  ML Pipeline    │
│   (User Input)  │◄──►│   (app.py)      │◄──►│   (main.py)     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   CSV Upload    │    │  Data Processor │    │ Model Trainer   │
│   (Batch Files) │    │                 │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 📊 Detailed Data Flow

### Single Student Prediction Flow

```
1. Student Form Input
        ↓
2. Data Validation & Cleaning
        ↓
3. Feature Engineering
        ↓
4. Load Trained Model
        ↓
5. Make Prediction
        ↓
6. Generate Recommendations
        ↓
7. Display Results + Report
```

### Batch Processing Flow

```
CSV File Upload
        ↓
    Validate Columns
        ↓
    For Each Student:
        ├─► Process Data
        ├─► Make Prediction
        └─► Store Results
        ↓
    Generate Summary
        ↓
    Create Downloadable Report
```

## 🗂️ Component Breakdown

### Frontend Layer (Streamlit)
```
app.py
├── setup_page()           # UI configuration
├── load_model_and_app()   # Model loading
├── show_dashboard()       # Main dashboard
├── show_single_prediction() # Individual analysis
├── show_batch_analysis()  # Bulk processing
├── show_model_performance() # Metrics display
└── show_about()           # System info
```

### Backend Layer (Python Classes)
```
main.py (StudentRiskPredictionApp)
├── __init__()             # Initialize components
├── run_complete_pipeline() # Full ML pipeline
├── predict_student_risk() # Single prediction
├── _calculate_risk_level() # Risk assessment
└── _generate_recommendations() # Action items
```

### Data Processing Layer
```
data_processor.py
├── DataProcessor class
│   ├── process_data()     # Clean raw data
│   ├── feature_engineer   # Create features
│   └── prepare_train_test_split() # Split data
```

### Model Management Layer
```
model_trainer.py
├── ModelManager class
│   ├── train_all_models() # Train models
│   ├── evaluate_all_models() # Test accuracy
│   └── select_best_model() # Choose winner
```

## 🔄 Session Management (Fixed)

### Before Fix (Problematic)
```
User A uploads file → Session state conflicts → User B sees wrong data → Error!
```

### After Fix (Working)
```
User A Session: ID=abc123, Data=clean
User B Session: ID=def456, Data=clean
Docker Container: Isolated sessions, proper cleanup
```

## 🐳 Docker Architecture

```
┌─────────────────────────────────────┐
│          Docker Container           │
├─────────────────────────────────────┤
│  Streamlit App (Port 8501)         │
│                                     │
│  ┌─────────────────────────────────┐ │
│  │      Application Layer         │ │
│  │  ┌─────────────────────────┐    │ │
│  │  │    Streamlit UI         │    │ │
│  │  │    (app.py)             │    │ │
│  │  └─────────────────────────┘    │ │
│  │                                 │ │
│  │  ┌─────────────────────────┐    │ │
│  │  │  Business Logic         │    │ │
│  │  │  (main.py)              │    │ │
│  │  └─────────────────────────┘    │ │
│  └─────────────────────────────────┘ │
│                                     │
│  ┌─────────────────────────────────┐ │
│  │      Data & Models             │ │
│  │  ├── models/ (ML models)       │ │
│  │  ├── data/ (student data)      │ │
│  │  ├── logs/ (system logs)       │ │
│  │  └── reports/ (output)         │ │
│  └─────────────────────────────────┘ │
├─────────────────────────────────────┤
│       Python + Dependencies         │
└─────────────────────────────────────┘
```

## 🔐 Security Architecture

```
┌─────────────────────────────────────┐
│         Security Layers             │
├─────────────────────────────────────┤
│  • XSRF Protection (Streamlit)      │
│  • Input Validation (All inputs)    │
│  • File Upload Limits (50MB max)    │
│  • Session Isolation (Per user)     │
│  • Non-root User (Docker)           │
│  • Memory Limits (2GB container)    │
└─────────────────────────────────────┘
```

## 📈 Performance Architecture

### Memory Management
```
Session State: Limited, auto-cleanup
File Processing: Streaming, batch processing
Model Loading: Cached, single instance
Reports: Generated on-demand, cleaned up
```

### Scalability Considerations
```
Single Container: Handles 100+ concurrent users
Batch Processing: Efficient for 1000+ students
Model Training: Separate process, offline
Database: File-based (can be upgraded to SQL)
```

## 🔧 Development Architecture

### Code Organization (SOLID Principles)
```
├── Single Responsibility: Each class does one thing
├── Open/Closed: Easy to extend without modifying
├── Liskov Substitution: Compatible interfaces
├── Interface Segregation: Focused interfaces
└── Dependency Inversion: Depends on abstractions
```

### Testing Architecture
```
tests/
├── test_data_processor.py    # Data handling tests
├── test_model_trainer.py     # Model training tests
└── test_batch_functionality.py # Integration tests
```

## 🚀 Deployment Architecture

### Local Development
```
Developer Machine
├── Python 3.10+
├── requirements.txt
├── streamlit run app_launcher.py
└── http://localhost:8501
```

### Docker Production
```
Docker Host
├── docker-compose.yml
├── Dockerfile
├── docker-compose up --build
└── http://localhost:8501
```

### Cloud Deployment (Future)
```
Cloud Server
├── Docker containers
├── Load balancer
├── Database (optional)
└── CDN for static files
```
