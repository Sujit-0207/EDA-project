# Intelligent Data Analysis & Health Dashboard

A comprehensive Streamlit application for Exploratory Data Analysis (EDA), automated reporting, and interactive health data visualization. This tool integrates Google's Gemini AI for extraction of insights and provides utilities for merging and cleaning multiple datasets.

## 🚀 Features

### 1. **Data Profiling & Analysis**
- **Upload & Preview**: Instantly load CSV files to view raw data, missing values, and data types.
- **Statistical Summary**: Auto-generated descriptive statistics for all columns.
- **Interactive Visualizations**:
  - Histograms and Boxplots for numerical distribution analysis.
  - Correlation heatmaps.

### 2. **AI-Powered Data Assistant**
- **Natural Language Querying**: Chat with your data using the integrated **Google Gemini AI**.
- **Context-Aware Answers**: The AI understands your dataset's structure (columns, stats) to provide accurate answers.

### 3. **County Health Rankings Dashboard**
- **Dynamic Filtering**: Filter health data by State.
- **Advanced Plotting**: Interactive Plotly charts including:
  - Bar charts for averages and top rankings.
  - Box plots and histograms for distribution.
  - Scatter plots with bubble size and hover effects.
  - Correlation matrices.

### 4. **Unified Data Management**
- **Bulk Merging**: Select multiple CSV files from the `data/` directory to merge them into a single dataset.
- **Data Cleaning Tools**:
  - Fill missing numeric values (Mean).
  - Fill missing categorical values ('Unknown').
  - Remove duplicates.
- **Quality Report**: Visual reports on data sources and missing values.
- **Export**: Save the cleaned, unified dataset efficiently.

### 5. **Feature Engineering**
- Apply transformations like **Log Transform** and **Normalization** to numeric columns.
- Visualize the effects of transformations instantly.

### 🛠️ Steps

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd EDA-project
   ```

2. **Create a virtual environment (Optional but Recommended)**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Mac/Linux
   source venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure Environment Variables**
   Create a `.env` file in the root directory and add your Google Gemini API key:
   ```txt
   GEMINI_API_KEY=your_api_key_here
   ```

5. **Run the Application**
   ```bash
   streamlit run app.py
   ```

## 📂 Project Structure

```
EDA-project/
├── data/                   # Directory to store CSV files for dashboard and unification
├── app.py                  # Main Streamlit application
├── requirements.txt        # Project dependencies
├── .env                    # Environment variables (API Keys)
└── README.md               # Project documentation
```

## 🤝 Contributing
Contributions are welcome! Please fork the repository and open a Pull Request.

## 📄 License
This project is licensed under the MIT License.
